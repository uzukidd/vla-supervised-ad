"""Preview, export, and package Occ3D pseudo-label datasets."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import shutil
from time import perf_counter

import numpy as np
from PIL import Image

from shared.python.runtime import ROOT, ensure_environment, save_json
from tasks.flat_ground.python.geometry import pose_matrix
from tasks.flat_ground.python.project_semantics import CameraFrames
from tasks.nuscenes_sam3.python.bev_dataset import _rigid
from tasks.nuscenes_sam3.python.object_pointclouds import (
    ObjectPointClouds, _DYNAMIC_NAMES, _box_local_points, _support_names,
)
from tasks.nuscenes_sam3.python.object_tracking import SceneTracker
from tasks.nuscenes_sam3.python.occ3d_voxels import ego_roof_bounds
from tasks.nuscenes_sam3.python.occ3d_modules import MODULE_DEFAULTS, add_module_args, farthest_point_indices, module_config
from tasks.nuscenes_sam3.python.occ3d_grid import LOWER, UPPER, RESOLUTION, VLA_GRID_FRAME, add_grid_args, grid_config


CLASSES = ('others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
           'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
           'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation', 'free')
OCC3D_COLORS = (
    '#a9adc4', '#f6b95b', '#f4d76b', '#ec9e67', '#69b7ff', '#d89563',
    '#c6a0ef', '#f382a5', '#f9ee95', '#8d91f1', '#55cde4', '#8e749f',
    '#827c9b', '#ce9bb5', '#8c9b58', '#9ca89d', '#55bc85', '#1a514a',
)
SHAPE = tuple(grid_config()['shape'])
STATIC_IDS = (1, 8, 11, 12, 13, 14, 15, 16)
CLASS_ALIASES = {'road': 'driveable_surface', 'drivable_surface': 'driveable_surface',
                 'crosswalk': 'driveable_surface', 'person': 'pedestrian', 'building': 'manmade'}
UNMAPPED = 255
SCENE_FUSION = 'scene_points_current_dynamic_tracked_templates_joint_voxel_vote'
SCENE_FUSION_CURRENT_DYNAMIC = 'scene_points_current_dynamic_joint_voxel_vote'
DYNAMIC_IDS = tuple(cid for cid, name in enumerate(CLASSES) if name in _DYNAMIC_NAMES)
PREVIEW_FORMAT = 'occ3d-preview-v1'


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _contained(root, path):
    path = (root / path).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Expected a file within {root}: {path}')
    return path


def _component(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ValueError(f'Invalid sample or scene identifier: {value!r}')
    return value


def _sources(source, scenes, version):
    base = source if source.is_dir() else source.parent
    if source.is_file():
        paths = [source]
    elif (source / 'manifest.json').is_file():
        paths = [source / 'manifest.json']
    else:
        paths = sorted(source.glob('*/manifest.json'))
    available = {}
    for path in paths:
        path = _contained(base, path)
        manifest = _json(path)
        scene = _component(manifest['scene'])
        if scene in available:
            raise ValueError(f'Duplicate source scene {scene}')
        available[scene] = (path, manifest)
    requested = sorted(available) if scenes is None else list(scenes)
    if not requested or len(set(requested)) != len(requested) or set(requested) - available.keys():
        raise ValueError(f'Choose nonempty, unique saved scenes under {source}')
    selected = [available[scene] for scene in requested]
    generation_root = base.parent if base.name == 'scenes' else base
    for path, manifest in selected:
        config = path.parent.parent / 'run_config.json'
        recorded = [manifest.get('version'), manifest.get('metadata', {}).get('version')]
        if config.is_relative_to(generation_root) and config.is_file():
            recorded.append(_json(_contained(generation_root, config)).get('version'))
        if any(value is not None and value != version for value in recorded):
            raise ValueError(f'Source dataset version differs for {manifest["scene"]}')
    return selected


def _new_output(path):
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'Choose a new output directory: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def _apply(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def _taxonomy(manifest, overrides):
    names = {int(row['id']): row['name'].strip().lower() for row in manifest['classes']}
    if (len(names) != len(manifest['classes']) or 0 not in names or
            any(cid < 0 or cid > 254 for cid in names)):
        raise ValueError('Invalid saved semantic taxonomy')
    lookup = np.full(256, UNMAPPED, np.uint8)
    for cid, name in names.items():
        target = overrides.get(name, CLASS_ALIASES.get(name, name))
        if cid and target in CLASSES[:-1]:
            lookup[cid] = CLASSES.index(target)
    return names, lookup


def _splits(dataset, selected, split_source):
    if dataset.version == 'v1.0-mini':
        train = {row['scene_name'] for row in dataset.frames('mini_train')}
        val = {row['scene_name'] for row in dataset.frames('mini_val')}
    else:
        if split_source is None:
            snapshot = ROOT / 'outputs/bevfusion_split_audit/official_verified/official_splits_source.py.txt'
            if snapshot.is_file():
                split_source = snapshot
            else:
                try:
                    from nuscenes.utils import splits
                except ImportError as error:
                    raise ValueError('Trainval requires the nuScenes devkit or --split-source pointing to the official splits.py snapshot') from error
                train, val = set(splits.train), set(splits.val)
        if split_source is not None:
            lists = {}
            for node in ast.parse(Path(split_source).read_text(encoding='utf-8')).body:
                if not isinstance(node, ast.Assign) or not isinstance(node.value, (ast.List, ast.Tuple)):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in ('train_detect', 'train_track', 'val'):
                        values = ast.literal_eval(node.value)
                        if any(not isinstance(value, str) or not re.fullmatch(r'scene-\d{4}', value) for value in values):
                            raise ValueError('Invalid scene name in split source')
                        lists[target.id] = set(values)
            if lists.keys() != {'train_detect', 'train_track', 'val'}:
                raise ValueError('Split source must define train_detect, train_track and val')
            train, val = lists['train_detect'] | lists['train_track'], lists['val']
    selected = set(selected)
    if train & val or selected - (train | val):
        raise ValueError(f'Invalid split membership for requested scenes: {sorted(selected - (train | val))}')
    return {'train_split': sorted(selected & train), 'val_split': sorted(selected & val)}


def _labels_for_box(labels, box, names, lookup):
    mapped = lookup[labels].copy()
    category = box.get('detector_class_name')
    if category in CLASSES[1:11]:
        subtype = CLASSES.index(category)
        broad_ids = [cid for cid, name in names.items() if name in ('vehicle', 'bike') and lookup[cid] == UNMAPPED]
        mapped[np.isin(labels, broad_ids)] = subtype
    return mapped


def _load_frame(directory, row, dataset, scene, scene_to_global, names, lookup, plane_ids, filterer, tracker, index,
                *, video_sample=None, video_classes=None, video_dir=None, video_palette=None, source_root=None, road_classes=None):
    token = _component(row['sample_token'])
    sample = dataset.tables['sample'][token]
    if dataset.tables['scene'][sample['scene_token']]['name'] != scene:
        raise ValueError(f'Sample {token} belongs to a different scene')
    scan = dataset.tables['sample_data'][row['lidar_token']]
    calibration = dataset.tables['calibrated_sensor'][scan['calibrated_sensor_token']]
    if (scan['sample_token'] != token or not scan['is_key_frame'] or
            dataset.tables['sensor'][calibration['sensor_token']]['channel'] != 'LIDAR_TOP' or
            int(scan['timestamp']) != int(row['lidar_timestamp'])):
        raise ValueError(f'LiDAR identity mismatch for {token}')
    ego = dataset.tables['ego_pose'][scan['ego_pose_token']]
    ego_to_global = pose_matrix(ego)
    lidar_to_ego = pose_matrix(calibration)
    ego_to_scene = np.linalg.inv(scene_to_global) @ ego_to_global
    with np.load(_contained(directory, f'{token}.npz'), allow_pickle=False) as archive:
        lidar_xyz, direct, filtered = (archive[key] for key in ('xyz_lidar', 'labels', 'filtered_labels'))
        recorded_lidar_to_global = archive['lidar_to_global']
    if not np.allclose(recorded_lidar_to_global, ego_to_global @ lidar_to_ego, rtol=0, atol=1e-5):
        raise ValueError(f'LiDAR calibration differs from the saved scene for {token}')
    if (lidar_xyz.ndim != 2 or lidar_xyz.shape[1] != 3 or not np.isfinite(lidar_xyz).all()
            or direct.shape != (len(lidar_xyz),) or filtered.shape != direct.shape
            or direct.dtype != np.uint8 or filtered.dtype != np.uint8 or not np.isin(direct, list(names)).all()):
        raise ValueError(f'Invalid saved points or semantic labels for {token}')
    roof_lower, roof_upper = ego_roof_bounds(lidar_to_ego[:3, 3])
    ego_xyz = _apply(lidar_xyz, lidar_to_ego)
    roof_returns = ((ego_xyz >= roof_lower) & (ego_xyz < roof_upper)).all(axis=1)
    keep = ~roof_returns
    lidar_to_scene = ego_to_scene @ lidar_to_ego
    xyz = _apply(lidar_xyz[keep], lidar_to_scene).astype(np.float32)
    direct, filtered = direct[keep], filtered[keep]
    # Keep direct SAM3 labels that survived cleaning. Adjacent-image fills in the
    # source run are excluded from the box majority and from the KNN donor set.
    direct = np.where(direct == filtered, direct, 0).astype(np.uint8)
    candidates = []
    if isinstance(tracker, SceneTracker):
        if not row.get('bounding_box_file'):
            raise ValueError(f'{token} has no detector boxes; use --disable-bevfusion to preview without them')
        box_report = _json(_contained(directory, row['bounding_box_file']))
        if box_report.get('metadata', {}).get('source') != 'bevfusion_detection':
            raise ValueError(f'{token} requires saved BEVFusion detector boxes')
        candidates = box_report['boxes']
    groups = []
    if video_classes:
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import attach_video_tracks, merge_views, project_instances
        def original_mask(camera):
            raw = dataset.channels[token][camera.name]
            return _load_camera_mask(source_root, Path(row['source_dir']) / 'cameras', camera.name,
                                     token, raw['token'], (camera.width, camera.height))

        observations = project_instances(video_sample, ego_xyz[keep], None, direct, video_dir, video_classes,
                                         side_projection=False, min_depth=1., semantic_names=names,
                                         original_mask=original_mask)
        groups = merge_views(observations, xyz)
    tracked = _track_frame_points(xyz, direct, candidates, names, lookup,
                                  filterer, tracker, int(scan['timestamp']), index, video_groups=groups)
    if video_classes:
        attach_video_tracks(tracked, observations, groups, video_classes, video_dir, video_sample, keep=keep)
        tracked.update(video_sample=video_sample, video_dir=video_dir, video_palette=video_palette, lidar_keep=keep)
    if road_classes:
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import project_instances
        tracked['road_views'] = project_instances(video_sample, ego_xyz[keep], None, direct, video_dir, road_classes,
                                                  side_projection=False, min_depth=1.)
    return {'token': token, 'timestamp_us': int(scan['timestamp']), 'sample': sample,
            'lidar_to_ego': lidar_to_ego, 'ego_to_global': ego_to_global,
            'scene_to_ego': np.linalg.inv(ego_to_scene), 'lidar': scan, 'ego': ego,
            'lidar_scans_scene': [(len(xyz), lidar_to_scene[:3, 3])],
            'source_dir': row.get('source_dir'), 'xyz': xyz, 'surface_ids': plane_ids,
            'ego_roof_returns_removed': int(roof_returns.sum()), **tracked}


def _track_frame_points(xyz, direct, candidates, names, lookup, filterer, tracker, timestamp, index, *, video_groups=()):
    candidates = [box for box in candidates if _support_names(box) is not None]
    for group in video_groups:
        rows = group['rows']
        direct[rows[direct[rows] == 0]] = group['cid']
    boxes, samples, stats = filterer.filter(candidates, xyz, direct)
    extra = []
    if video_groups:
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import associate_boxes
        extra = associate_boxes(video_groups, boxes, xyz)
    if tracker is not None:
        tracker.update([*boxes, *extra], timestamp, index)
    owner = np.zeros(len(xyz), dtype=np.int32)
    mutable_zone = np.zeros(len(xyz), dtype=bool)
    for box in candidates:
        crop = _box_local_points(xyz, box)
        if crop is not None:
            mutable_zone[crop[0]] = True
    mapped = lookup[direct].copy()
    local_points = {}
    for box, local, _ in sorted(samples, key=lambda item: (-item[0]['score'], item[0]['track_id'])):
        indices = np.asarray(box['point_indices'], dtype=np.int64)
        take = owner[indices] == 0
        indices = indices[take]
        track_id = box['track_id']
        owner[indices] = track_id
        mapped[indices] = _labels_for_box(direct[indices], box, names, lookup)
        local_points[track_id] = (local[take], mapped[indices].copy())
    # No reliable rigid pose for a LiDAR-only cluster: keep its measured geometry
    # and owner for sampling, but do not add it to the rigid object templates.
    for group in video_groups:
        if group['box'].get('source') == 'sam3_lidar':
            rows = group['rows']
            owner[rows[owner[rows] == 0]] = group['box']['track_id']
    source_dynamic = [cid for cid, name in names.items() if name in _DYNAMIC_NAMES]
    return {'labels': mapped, 'unlabeled': direct == 0, 'source_labels': direct,
            'source_dynamic': np.isin(direct, source_dynamic),
            'owner': owner, 'mutable_zone': mutable_zone, 'local': local_points,
            'boxes': boxes, 'box_filter': stats}


def _knn(query, donor_xyz, donor_labels, *, radius=.6, k=5, min_neighbors=3):
    """Label from frozen, radius-limited donors using a strict majority."""
    labels = np.full(len(query), UNMAPPED, np.uint8)
    if len(donor_xyz) < min_neighbors or len(query) == 0:
        return labels
    cells = np.floor(donor_xyz / radius).astype(np.int64)
    order = np.lexsort(cells.T[::-1])
    sorted_cells = cells[order]
    cuts = np.r_[0, np.flatnonzero(np.any(np.diff(sorted_cells, axis=0), axis=1)) + 1, len(order)]
    buckets = {tuple(sorted_cells[start]): order[start:end] for start, end in zip(cuts[:-1], cuts[1:])}
    offsets = tuple(product((-1, 0, 1), repeat=3))
    for index, (point, cell) in enumerate(zip(query, np.floor(query / radius).astype(np.int64))):
        nearby = [buckets[key] for offset in offsets if (key := tuple(cell + offset)) in buckets]
        if not nearby:
            continue
        ids = np.concatenate(nearby)
        dist = np.sum((donor_xyz[ids] - point) ** 2, axis=1)
        candidates = np.flatnonzero(dist <= radius**2)
        if len(candidates) < min_neighbors:
            continue
        selected = candidates[np.lexsort((ids[candidates], dist[candidates]))[:k]]
        counts = np.bincount(donor_labels[ids[selected]], minlength=17)
        winner = int(counts.argmax())
        if counts[winner] * 2 > len(selected):
            labels[index] = winner
    return labels


def _templates(records):
    tracks = {}
    for record in records:
        for track_id, (xyz, labels) in record['local'].items():
            if len(xyz):
                points, categories = tracks.setdefault(track_id, ([], []))
                points.append(xyz)
                categories.append(labels)
    return {track_id: (np.concatenate(xyz), np.concatenate(labels))
            for track_id, (xyz, labels) in tracks.items()}


def _fill_scene_labels(records, static_scope, knn_options):
    static_points, static_classes = [], []
    for record in records:
        static = (record['owner'] == 0) & np.isin(record['labels'], STATIC_IDS)
        surface_points = np.isin(record['source_labels'], record['surface_ids'])
        static &= surface_points if static_scope == 'surfaces' else (~record['mutable_zone'] | surface_points)
        static_points.append(record['xyz'][static])
        static_classes.append(record['labels'][static])
    static_xyz = np.concatenate(static_points)
    static_labels = np.concatenate(static_classes)
    templates = _templates(records)
    for record in records:
        labels, xyz, owner = (record[key] for key in ('labels', 'xyz', 'owner'))
        queries = np.flatnonzero(record['unlabeled'] & ~record['mutable_zone'])
        votes = _knn(xyz[queries], static_xyz, static_labels, **knn_options)
        accepted = votes != UNMAPPED
        labels[queries[accepted]] = votes[accepted]
        for box in sorted(record['boxes'], key=lambda item: (-item['score'], item['track_id'])):
            track_id = box['track_id']
            if track_id not in templates:
                continue
            crop = _box_local_points(xyz, box)
            if crop is None:
                continue
            indices, local, _ = crop
            keep = record['unlabeled'][indices] & (labels[indices] == UNMAPPED) & (owner[indices] == 0)
            donor_xyz, donor_labels = templates[track_id]
            defined = donor_labels != UNMAPPED
            votes = _knn(local[keep], donor_xyz[defined], donor_labels[defined], **knn_options)
            accepted = votes != UNMAPPED
            indices = indices[keep][accepted]
            labels[indices] = votes[accepted]
            owner[indices] = track_id
            if len(indices):
                prior_xyz, prior_labels = record['local'][track_id]
                record['local'][track_id] = (
                    np.concatenate((prior_xyz, local[keep][accepted])),
                    np.concatenate((prior_labels, votes[accepted])),
                )


def _dynamic_mask(record):
    # Retain unlabelled returns inside candidate boxes, but not known static surfaces.
    labels = record['labels']
    return (record['source_dynamic'] | np.isin(labels, DYNAMIC_IDS) | (record['owner'] != 0)
            | (record['mutable_zone'] & ~np.isin(labels, STATIC_IDS)))


def _dynamic_voxel_indices(record, rows, size):
    """Keep a real return nearest each ego-voxel center, separately by track and class."""
    if not len(rows):
        return rows
    scaled = _apply(record['xyz'][rows], record['scene_to_ego']) / size
    cells = np.floor(scaled).astype(np.int64)
    dist = np.square(scaled - cells - .5).sum(axis=1)
    # Broad source classes such as vehicle and bike may both map to UNMAPPED.
    keys = np.column_stack((cells, record['owner'][rows], record['labels'][rows], record['source_labels'][rows]))
    order = np.lexsort((dist, *keys.T))
    ordered = keys[order]
    first = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
    return rows[order[first]]


def _sample_frame(record, count, mode='global', dynamic_voxel_size=.05):
    """Sample by original index to keep labels, LiDAR origins and tracked points aligned."""
    xyz = record['xyz']
    if mode == 'global':
        if len(xyz) <= count:
            return
        indices = farthest_point_indices(xyz, count)
    else:
        dynamic = _dynamic_mask(record)
        static_rows = np.flatnonzero(~dynamic)
        if len(static_rows) > count:
            static_rows = static_rows[farthest_point_indices(xyz[static_rows], count)]
        dynamic_rows = np.flatnonzero(dynamic)
        # This mask indexes the original ego-frame returns, not the sampled cloud.
        record['pre_sample_dynamic'] = dynamic
        if mode == 'voxel':
            dynamic_rows = _dynamic_voxel_indices(record, dynamic_rows, dynamic_voxel_size)
        if len(static_rows) + len(dynamic_rows) == len(xyz):
            return
        indices = np.concatenate((static_rows, dynamic_rows))
    for key in ('xyz', 'labels', 'unlabeled', 'source_labels', 'source_dynamic', 'owner', 'mutable_zone'):
        record[key] = record[key][indices]
    record['sample_indices'] = indices
    local = {}
    for box in record['boxes']:
        track_id = box['track_id']
        owned = record['owner'] == track_id
        pose = np.asarray(box['object_cloud_pose'])
        points = (record['xyz'][owned] - pose[:3, 3]) @ pose[:3, :3]
        local[track_id] = (points.astype(np.float32), record['labels'][owned])
    record['local'] = local


def _fuse_scene_points(records, static_scope, knn, modules=None):
    """Pool the scene background and build separate box-local object templates."""
    modules = module_config(modules or {})
    input_points = sum(len(record['xyz']) for record in records)
    started = perf_counter()
    if modules['fps']:
        for record in records:
            _sample_frame(record, modules['fps_points'], modules['dynamic_sampling'], modules['dynamic_voxel_size'])
    fps_seconds = perf_counter() - started if modules['fps'] else 0.
    sampled_points = sum(len(record['xyz']) for record in records)

    started = perf_counter()
    if knn:
        _fill_scene_labels(records, static_scope, {
            'k': modules['knn_k'], 'radius': modules['knn_radius'],
            'min_neighbors': modules['knn_min_neighbors'],
        })
    knn_seconds = perf_counter() - started if knn else 0.

    started = perf_counter()
    scene_points, scene_labels = [], []
    for record in records:
        labels = record['labels']
        dynamic = _dynamic_mask(record)
        record['dynamic'] = dynamic
        scene_points.append(record['xyz'][~dynamic])
        scene_labels.append(labels[~dynamic])
    scene_cloud = (np.concatenate(scene_points), np.concatenate(scene_labels))
    # KNN transfers labels onto measured points independently of geometry restoration.
    templates = _templates(records) if modules['dynamic_densification'] else {}
    timers = {'fps_seconds': fps_seconds, 'input_points': input_points, 'sampled_points': sampled_points,
              'knn_seconds': knn_seconds, 'aggregation_seconds': perf_counter() - started}
    return scene_cloud, templates, timers


def _vote_returns(record, full_xyz, legacy):
    """Even legacy free voting must not erase pre-sampling dynamic evidence in split modes."""
    if not legacy:
        return full_xyz
    dynamic = record.get('pre_sample_dynamic')
    return full_xyz[dynamic] if dynamic is not None else None


def _source_cells(xyz, source, mapped, grid, priority_ids):
    """Return a single source label and its supported Occ3D subtype per measured cell."""
    from tasks.nuscenes_sam3.python.occ3d_voxels import _voxel_cells
    rows = np.flatnonzero(source)
    cells, inside = _voxel_cells(xyz[rows], np.asarray(grid['lower']), np.asarray(grid['upper']),
                                 grid['resolution'], grid['shape'])
    rows = rows[inside]
    # Vote by source class first. Do not allow static samples to outvote foreground.
    keys, counts = np.unique(cells * 256 + source[rows], return_counts=True)
    flat, cid = np.divmod(keys, 256)
    priority = np.isin(cid, priority_ids)
    order = np.lexsort((cid, -counts, ~priority, flat))
    _, first = np.unique(flat[order], return_index=True)
    winners = order[first]
    indices, labels = flat[winners], cid[winners].astype(np.uint8)
    subtype = np.zeros(len(indices), np.uint8)
    pos = np.searchsorted(indices, cells)
    valid = (source[rows] == labels[pos]) & (mapped[rows] > 0) & (mapped[rows] < 17)
    if valid.any():
        votes, n = np.unique(pos[valid] * 17 + mapped[rows[valid]], return_counts=True)
        order = np.lexsort((votes % 17, -n, votes // 17))
        slots, first = np.unique(votes[order] // 17, return_index=True)
        subtype[slots] = votes[order[first]] % 17
    return indices, labels, subtype, priority[winners]


def _capture_source(record, xyz, names, grid):
    if record.get('video_palette') is None:
        return
    source = record['source_labels']
    record['point_semantics'] = source.copy()
    dynamic = [cid for cid, name in names.items() if name in _DYNAMIC_NAMES]
    record['source_cells'] = _source_cells(xyz, source, record['labels'], grid, dynamic)


def _source_preview(record, viewer, folder, names, lookup, picture):
    """Keep native point IDs separate from fixed Occ3D class numbers, including after FPS."""
    if 'point_semantics' not in record:
        return {}
    source = record['point_semantics']
    if 'lidar_keep' in record:
        raw = np.zeros(len(record['lidar_keep']), np.uint8)
        raw[record['lidar_keep']] = source
        source = raw
    cells, ids, subtype, _ = record['source_cells']
    palette = record['video_palette']
    taxonomy = {str(cid): {'name': name, 'color': '#%02x%02x%02x' % tuple(palette[cid])}
                for cid, name in names.items() if cid}
    if viewer.setdefault('source_classes', taxonomy) != taxonomy:
        raise ValueError('Selected scenes must use the same semantic classes and colors')
    # Only add a viewer class when the native category has no Occ3D equivalent.
    native = (lookup[ids] == UNMAPPED) & (subtype == 0)
    sparse = np.empty(int(native.sum()), dtype=[('index', '<u4'), ('label', 'u1')])
    sparse['index'], sparse['label'] = cells[native], ids[native]
    picture['source_cells'] = base64.b64encode(sparse.tobytes()).decode('ascii')
    viewer.setdefault('native_ids', [])
    viewer['native_ids'] = sorted(set(viewer['native_ids']) | set(np.unique(ids[native]).tolist()))
    path = folder / 'sam3_semantics.npz'
    np.savez_compressed(path, point_class_ids=source, flat_indices=cells.astype('<u4'), source_class_ids=ids,
                        class_names=np.asarray([names.get(i, '') for i in range(max(names) + 1)]))
    return {'sam3_semantics': path.relative_to(folder.parent.parent).as_posix(), 'sam3_sha256': _digest(path)}


def _voxelize_frame(scene_cloud, record, templates, lower, upper, resolution, *, voted_free=None):
    """Vote jointly over frame inputs, protecting dynamic geometry from temporal free votes."""
    from tasks.nuscenes_sam3.python.occ3d_voxels import _voxel_cells, voxelize

    points, labels = [scene_cloud[0]], [scene_cloud[1]]
    restored = []
    for box in record['boxes']:
        track_id = box['track_id']
        if track_id in templates:
            local_xyz, classes = templates[track_id]
            points.append(_apply(local_xyz, np.asarray(box['object_cloud_pose'])))
            labels.append(classes)
            restored.append(track_id)
    keep = record['dynamic'] & ~np.isin(record['owner'], restored)
    points.append(record['xyz'][keep])
    labels.append(record['labels'][keep])
    xyz_ego = _apply(np.concatenate(points), record['scene_to_ego'])
    semantics, occupied = voxelize([(xyz_ego, np.concatenate(labels))], lower, upper, resolution)
    if 'source_cells' in record:
        indices, ids, subtype, foreground = record['source_cells']
        # A measured foreground cell has priority over cross-frame KNN. An unresolved
        # broad category remains occupied as others, never as the background.
        protect = foreground & occupied.ravel()[indices]
        semantics.ravel()[indices[protect]] = subtype[protect]
    if voted_free is not None:
        voted_free = np.array(voted_free, dtype=bool, copy=True, order='C')
        if voted_free.shape != occupied.shape:
            raise ValueError('Voted free mask must match the output grid')
        # Use point provenance, not the winning class: mixed or unlabelled
        # dynamic voxels also need protection. Do not protect entire boxes.
        dynamic_xyz = np.asarray(xyz_ego[len(scene_cloud[0]):], dtype=np.float64)
        dynamic_cells, _ = _voxel_cells(dynamic_xyz, lower, upper, resolution, occupied.shape)
        voted_free.ravel()[dynamic_cells] = False
        if 'source_cells' in record:
            voted_free.ravel()[indices[protect]] = False
    return semantics, occupied, voted_free


def _motion_fields(record):
    return {'motion_states': record['motion_states']} if 'motion_states' in record else {}


def _viewer_frame_objects(record):
    transform = record['scene_to_ego']
    return {
        **_motion_fields(record),
        'scene_to_ego': transform[:3].tolist(),
        'boxes': [
            {'track_id': box['track_id'],
             **({key: box[key] for key in ('class_name', 'center_scene', 'size_lwh_m', 'box_yaw_rad', 'point_coverage')}
                if box.get('source') == 'sam3_lidar' and 'point_coverage' in box else {}),
             'corners_ego': _apply(np.asarray(box['corners_scene']), transform).tolist()}
            for box in [*record['boxes'], *record.get('observed_clusters', ())]
        ],
    }


def _load_camera_mask(source_root, saved, channel, token, camera_token, image_size):
    source_info = _json(_contained(source_root, saved / f'{channel}_source.json'))
    if source_info.get('sample_token') != token or source_info.get('camera_token') != camera_token:
        raise ValueError(f'SAM3 mask identity mismatch for {camera_token}')
    with Image.open(_contained(source_root, saved / f'{channel}_class_ids.png')) as image:
        mask = np.asarray(image)
        if mask.shape != image_size[::-1] or mask.dtype != np.uint8:
            raise ValueError(f'Invalid SAM3 mask shape or type for {camera_token}')
    return mask


def _camera_overlay(thumb, mask, lookup, names, record, camera):
    """Color the SAM3 mask for display only; use supported boxes to refine broad IDs."""
    import cv2

    from tasks.nuscenes_sam3.python.scene_export import project_camera_boxes

    width, height = thumb.size
    source_height, source_width = mask.shape
    source = np.asarray(Image.fromarray(mask).resize(thumb.size, Image.Resampling.NEAREST))
    if record.get('video_palette') is not None:
        # A source class such as vehicle has a display color even without a specific Occ3D subtype.
        from shared.python.sam3 import overlay
        return overlay(thumb, source, record['video_palette'], .5)
    mapped = lookup[source].copy()
    broad = {cid for cid, name in names.items() if name in ('vehicle', 'bike') and lookup[cid] == UNMAPPED}
    candidates = [box for box in record['boxes'] if box['class_id'] in broad and
                  box.get('detector_class_name') in CLASSES[1:11]]
    if candidates:
        scene_to_global = record['ego_to_global'] @ record['scene_to_ego']
        scene_to_camera = np.linalg.inv(camera['camera_to_global']) @ scene_to_global
        scaled = {**camera, 'intrinsic': np.diag([width / source_width, height / source_height, 1.]) @ camera['intrinsic']}
        projected = project_camera_boxes(candidates, scene_to_global, scaled, thumb.size)
        projected.sort(key=lambda entry: (_apply(np.asarray(entry[0]['center_scene']), scene_to_camera)[2],
                                          -entry[0]['score'], entry[0]['track_id']))
        coverage = np.zeros((height, width), np.uint8)
        for box, edges in projected:
            hull = cv2.convexHull(np.rint(np.concatenate(edges)).astype(np.int32))
            if len(hull) < 3:
                continue
            coverage.fill(0)
            cv2.fillConvexPoly(coverage, hull, 1)
            supported = (coverage != 0) & (source == box['class_id']) & (mapped == UNMAPPED)
            mapped[supported] = CLASSES.index(box['detector_class_name'])
    pixels = np.array(thumb)
    active = mapped < len(CLASSES) - 1
    palette = np.asarray([list(bytes.fromhex(color[1:])) for color in OCC3D_COLORS], dtype=np.uint16)
    pixels[active] = (pixels[active].astype(np.uint16) + palette[mapped[active]]) // 2
    return Image.fromarray(pixels)


def _write_camera_points(out, path, xyz_ego, classes, camera_to_ego, intrinsic, image_size, preview_size, *, min_depth=1., source_palette=None):
    """Project current-frame semantic LiDAR points into a transparent preview layer."""
    from tasks.nuscenes_sam3.python.scene_export import project_camera_points

    classes = np.asarray(classes)
    if classes.shape != (len(xyz_ego),) or not np.issubdtype(classes.dtype, np.integer):
        raise ValueError('Projected LiDAR classes must align with XYZ points')
    scale = np.diag([preview_size[0] / image_size[0], preview_size[1] / image_size[1], 1.])
    camera = {'camera_to_global': camera_to_ego, 'intrinsic': scale @ intrinsic}
    indices, pixels, _ = project_camera_points(xyz_ego, camera, preview_size, min_depth=min_depth)
    # Color the nearest return per pixel; unmapped returns use the others color.
    labels = classes[indices]
    ids = np.where((labels >= 0) & (labels < len(CLASSES) - 1), labels, 0)
    palette = np.asarray([list(bytes.fromhex(color[1:])) for color in OCC3D_COLORS], dtype=np.uint8)
    if source_palette is not None:
        palette = source_palette
        ids = labels
    layer = np.zeros((preview_size[1], preview_size[0], 4), dtype=np.uint8)
    layer[pixels[:, 1], pixels[:, 0], :3] = palette[ids]
    layer[pixels[:, 1], pixels[:, 0], 3] = 230
    points_path = path.with_name(f'{path.stem}_lidar.png')
    Image.fromarray(layer).save(out / points_path)
    return points_path.as_posix()


def _cameras(dataset, record, source_root, lookup, out, *, names, refine, xyz_ego, point_labels):
    token = record['token']
    world_to_ego = np.linalg.inv(record['ego_to_global'])
    inputs, views, annotations = [], [], {}
    for output in dataset.cameras(token):
        channel, camera_token = output['camera'], output['camera_token']
        raw = dataset.channels[token][channel]
        image_path = _contained(dataset.root, raw['filename'])
        with Image.open(image_path) as image:
            width, height = image.size
            thumbnail = image.convert('RGB')
            thumbnail.thumbnail((800, 450))
        path = Path('preview_images') / _component(camera_token)
        path = path.with_suffix('.jpg')
        thumbnail.save(out / path, quality=85)
        camera_to_ego = world_to_ego @ output['camera_to_global']
        inputs.append({'intrinsic': output['intrinsic'], 'width': width, 'height': height,
                       'camera_to_ego': camera_to_ego})
        calibration = dataset.tables['calibrated_sensor'][raw['calibrated_sensor_token']]
        view = {'channel': channel, 'src': path.as_posix(),
                'points_src': _write_camera_points(out, path, xyz_ego, point_labels, camera_to_ego,
                                                  output['intrinsic'], (width, height), thumbnail.size,
                                                   source_palette=record.get('video_palette'))}
        saved = Path(record['source_dir']) / 'cameras' if record['source_dir'] else None
        if refine or (saved is not None and (source_root / saved / f'{channel}_class_ids.png').is_file()):
            if saved is None:
                raise ValueError(f'Image refinement requires saved SAM3 masks for {token}')
            if record.get('video_palette') is not None:
                from tasks.nuscenes_sam3.python.occ3d_sam3_video import load_fused_mask
                sample = record['video_sample']
                camera = next(cam for cam in sample.cameras if cam.name == channel)
                mask = load_fused_mask(record['video_dir'], sample, camera)
            else:
                mask = _load_camera_mask(source_root, saved, channel, token, camera_token, (width, height))
            if refine:
                inputs[-1]['mask'] = lookup[mask]
            overlay_path = path.with_name(f'{path.stem}_occ3d_overlay.jpg')
            _camera_overlay(thumbnail, mask, lookup, names, record, output).save(out / overlay_path, quality=90)
            view['overlay_src'] = overlay_path.as_posix()
        if record.get('video_classes'):
            from tasks.nuscenes_sam3.python.occ3d_sam3_video import track_overlay
            sample = record['video_sample']
            camera = next(cam for cam in sample.cameras if cam.name == channel)
            linked = {(o['camera'], o['class_id'], o['local_id']): o['global_id'] for o in record['sam3_instances']}
            track_path = path.with_name(f'{path.stem}_tracks.jpg')
            track_overlay(thumbnail, record['video_dir'], sample, camera, record['video_classes'], linked).save(
                out / track_path, quality=92)
            view['tracks_src'] = track_path.as_posix()
        views.append(view)
        annotations[camera_token] = {
            'channel': channel, 'img_path': (Path('imgs') / channel / image_path.name).as_posix(),
            'source_path': raw['filename'], 'timestamp_us': int(output['timestamp']),
            'intrinsic': output['intrinsic'].tolist(),
            'extrinsic': {key: calibration[key] for key in ('translation', 'rotation')},
            'ego_pose': {key: output['ego_pose'][key] for key in ('translation', 'rotation')},
        }
    return inputs, views, annotations


def _nu_vote_observations(records):
    for record in records:
        pose = np.linalg.inv(record['scene_to_ego'])
        origin = _apply(record['lidar_to_ego'][:3, 3], pose)
        yield [(origin, record['xyz'])]


def _preview_lidar_xyz(dataset, scan, *, filter_roof=False):
    path = _contained(dataset, scan['path'])
    transform = np.asarray(scan['lidar_to_ego'])
    if 'layout' in scan:
        from types import SimpleNamespace
        from tasks.nuscenes_sam3.python.occ3d_vla_data import _pointcloud

        xyz = _pointcloud(SimpleNamespace(path=path, layout=scan['layout']))[:, :3]
    else:
        xyz = np.fromfile(path, dtype='<f4').reshape(-1, 5)[:, :3]
    points = _apply(xyz, transform)
    if filter_roof:
        lower, upper = ego_roof_bounds(transform[:3, 3])
        points = points[~((points >= lower) & (points < upper)).all(axis=1)]
    return points


def _write_lidar_layer(folder, xyz_ego, classes):
    """Persist aligned current-frame XYZ and Occ3D labels for display only."""
    points = np.asarray(xyz_ego)
    classes = np.asarray(classes, dtype=np.uint8)
    if points.shape != (classes.size, 3) or classes.ndim != 1:
        raise ValueError('LiDAR preview classes must align with XYZ points')
    valid = np.flatnonzero(np.isfinite(points).all(axis=1))
    count = min(len(valid), 120_000)
    if count < len(valid):
        valid = valid[np.arange(count, dtype=np.int64) * len(valid) // count]
    xyz = base64.b64encode(np.asarray(points[valid], dtype='<f4', order='C').tobytes()).decode('ascii')
    labels = base64.b64encode(classes[valid].tobytes()).decode('ascii')
    path = folder / 'lidar_preview.js'
    path.write_text(f'window.__occ3dLidar("{xyz}","{labels}");\n', encoding='ascii')
    return path


def _current_frame_preview(xyz_ego, classes, origin, cameras, grid, *, exclude_ego_roof=False):
    """Pack directly observed voxels without temporal filling or ray-carved free space."""
    from tasks.nuscenes_sam3.python.occ3d_voxels import visibility, voxelize

    lower, upper, resolution = (grid[key] for key in ('lower', 'upper', 'resolution'))
    semantics, occupied = voxelize([(xyz_ego, classes)], lower, upper, resolution)
    volume = visibility(semantics, occupied, xyz_ego, origin, cameras, lower, resolution,
                        occlusion=False, exclude_ego_roof=exclude_ego_roof)
    indices = np.flatnonzero(volume['mask_lidar'])
    # A little-endian flat XYZ index, plus five class bits and one camera bit.
    sparse = np.empty(len(indices), dtype=[('index', '<u4'), ('label', 'u1')])
    sparse['index'] = indices
    sparse['label'] = volume['semantics'].ravel()[indices] | (volume['mask_camera'].ravel()[indices].astype(np.uint8) << 5)
    return base64.b64encode(sparse.tobytes()).decode('ascii')


def _packed(labels):
    return {key: base64.b64encode(np.asarray(array, dtype=np.uint8).tobytes(order='C')).decode('ascii')
            for key, array in labels.items()}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _label_stats(labels):
    semantics = labels['semantics']
    lidar, camera = (labels[key].astype(bool) for key in ('mask_lidar', 'mask_camera'))
    valid = lidar | camera
    counts = np.bincount(semantics[valid], minlength=len(CLASSES))
    occupied = labels['occupied_mask'].astype(bool)
    return {'occupied': int(counts[:-1].sum()), 'free': int(counts[-1]),
            'unknown': int((occupied & ~valid).sum()), 'blank': int((~occupied & ~valid).sum()),
            'lidar_visible': int(lidar.sum()), 'camera_visible': int(camera.sum()), 'class_counts': counts.tolist()}


def preview(input_dir, output_dir, dataset_dir, version='v1.0-mini', scenes=None, *,
            static_scope='all_static', occlusion=True, knn=False, refine=False,
            split_source=None, class_map=None,
            grid_lower=LOWER, grid_upper=UPPER, voxel_size=RESOLUTION, target_tokens=None,
            fps=False, fps_points=MODULE_DEFAULTS['fps_points'], knn_k=MODULE_DEFAULTS['knn_k'],
            dynamic_sampling=MODULE_DEFAULTS['dynamic_sampling'], dynamic_voxel_size=MODULE_DEFAULTS['dynamic_voxel_size'],
            knn_radius=MODULE_DEFAULTS['knn_radius'], knn_min_neighbors=MODULE_DEFAULTS['knn_min_neighbors'],
            occupancy_vote=False, occupancy_vote_percent=MODULE_DEFAULTS['occupancy_vote_percent'],
            disable_bevfusion=False, motion_smoothing=False, dynamic_densification=MODULE_DEFAULTS['dynamic_densification'],
            legacy_occupancy_vote=False, video_classes=None, video_dir=None, video_categories=None,
            sam3_track_profiles=None, road_classes=None):
    """Fuse saved scene observations and optionally emit a subset of the keyframes."""
    from tasks.nuscenes_sam3.python.occ3d_voxels import visibility

    start = perf_counter()
    if static_scope not in ('all_static', 'surfaces') or (refine and not occlusion):
        raise ValueError('Use a valid static scope and enable occlusion when refining')
    if motion_smoothing and disable_bevfusion and not video_classes:
        raise ValueError('KF/EKF + RTS 需要开启 BEVFusion 或 SAM 3 跟踪')
    modules = module_config(dict(motion_smoothing=motion_smoothing, fps=fps, fps_points=fps_points, knn_k=knn_k,
                                 dynamic_sampling=dynamic_sampling, dynamic_voxel_size=dynamic_voxel_size,
                                 knn_radius=knn_radius, knn_min_neighbors=knn_min_neighbors,
                                 occupancy_vote=occupancy_vote, occupancy_vote_percent=occupancy_vote_percent,
                                 disable_bevfusion=disable_bevfusion, dynamic_densification=dynamic_densification,
                                 legacy_occupancy_vote=legacy_occupancy_vote))
    grid = grid_config(grid_lower, grid_upper, voxel_size)
    lower, upper, resolution = (grid[key] for key in ('lower', 'upper', 'resolution'))
    source = Path(input_dir).resolve(strict=True)
    selected = _sources(source, scenes, version)
    dataset = CameraFrames(Path(dataset_dir).resolve(strict=True), version=version)
    selected_names = [manifest['scene'] for _, manifest in selected]
    output_tokens = None
    if target_tokens is not None:
        output_tokens = set(target_tokens)
        expected_by_scene = {name: set() for name in selected_names}
        for row in dataset.frames('all', selected_names):
            expected_by_scene[row['scene_name']].add(row['sample_token'])
        for _, source_manifest in selected:
            scene = source_manifest['scene']
            saved_tokens = [row['sample_token'] for row in source_manifest['frames']]
            expected = expected_by_scene[scene]
            if len(saved_tokens) != len(expected) or set(saved_tokens) != expected:
                raise ValueError(f'Full-scene fusion requires all keyframes of {scene}')
            if output_tokens.isdisjoint(expected):
                raise ValueError(f'No output keyframes selected for {scene}')
        if not output_tokens or not output_tokens <= set().union(*expected_by_scene.values()):
            raise ValueError('Output keyframes must belong to the selected scenes')
    splits = _splits(dataset, selected_names, split_source)
    overrides = class_map or {}
    if not isinstance(overrides, dict) or any(not isinstance(key, str) or target not in CLASSES[:-1]
                                              for key, target in overrides.items()):
        raise ValueError('Class map must map saved names to Occ3D occupied class names')
    out = _new_output(output_dir)
    (out / 'frames').mkdir()
    (out / 'preview_images').mkdir()
    scene_root = selected[0][0].parent.parent
    source_root = scene_root.parent if scene_root.name == 'scenes' else scene_root
    manifest = {'format': PREVIEW_FORMAT, 'status': 'running', 'version': version,
                'dataset_root': str(dataset.root), 'source_directory': str(source), 'grid': grid,
                'classes': list(CLASSES), 'frames': [], **splits,
                'options': {'static_scope': static_scope, 'occlusion': occlusion, 'knn': knn,
                            'refine': refine, 'class_map': overrides, **modules},
                'ego_roof_filter': {'reference': 'LIDAR_TOP mount in ego coordinates',
                                    'voxel_exclusion': 'roof envelope and current sensor origin cells'},
                'label_type': 'pseudo_labels', 'scene_reports': {},
                'scene_fusion': SCENE_FUSION if modules['dynamic_densification'] else SCENE_FUSION_CURRENT_DYNAMIC}
    video_samples = {}
    selected_classes = {**(video_classes or {}), **(road_classes or {})}
    if selected_classes:
        from tasks.nuscenes_sam3.python.occ3d_sam3_video import NuVideoScene, run_video, selected_tracking_categories
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import Sam3IdTracker
        from tasks.nuscenes_sam3.python.occ3d_kinematics import tracking_profiles
        if video_classes:
            sam3_track_profiles = tracking_profiles(video_classes, sam3_track_profiles or {})

        if not video_categories:
            raise ValueError('SAM 3 视频推理需要已选语义类别的提示词')
        video_categories = selected_tracking_categories(video_categories, selected_classes)
        video_dir = Path(video_dir) if video_dir is not None else out / 'sam3_video'
        video_dir.mkdir(parents=True, exist_ok=False)
        video_scenes = []
        for _, saved in selected:
            names, _ = _taxonomy(saved, overrides)
            if any(names.get(cid) != name for cid, name in selected_classes.items()):
                raise ValueError(f'SAM 3 tracking classes differ from saved labels for {saved["scene"]}')
            video_scene = NuVideoScene(dataset, saved)
            video_scenes.append(video_scene)
            video_samples.update((sample.token, sample) for sample in video_scene.samples)
        if video_classes:
            manifest['options'].update(sam3_tracking=True, sam3_track_classes=list(video_classes.values()),
                                       sam3_prompt_source='selected_semantic_categories', sam3_track_profiles=sam3_track_profiles)
        if road_classes:
            manifest['options'].update(road_instances=True, road_classes=list(road_classes.values()))
        count = sum(len(c.prompts) for c in video_categories)
        print(f'OCC3D_STAGE sam3_tracking {len(video_samples)} frames, {count} selected-class prompts', flush=True)
        run_video(video_scenes, selected_classes, video_dir, categories=video_categories,
                  instance_only=selected_classes.keys() - (video_classes or {}).keys())
    save_json(out / 'manifest.json', manifest)
    viewer = {'grid': grid, 'classes': list(CLASSES), 'colors': list(OCC3D_COLORS), 'frames': [], 'tracks_by_scene': {}}
    seen = set()
    for path, source_manifest in selected:
        base = source if source.is_dir() else source.parent
        path = _contained(base, path)
        scene = _component(source_manifest['scene'])
        directory = path.parent
        names, lookup = _taxonomy(source_manifest, overrides)
        metadata = source_manifest['metadata']
        scene_to_global = _rigid(metadata['scene_to_global'], 'scene_to_global')
        if knn and static_scope == 'surfaces' and 'plane_class_ids' not in metadata:
            raise ValueError(f'Surface-only KNN donors require saved plane_class_ids in {scene}')
        plane_ids = metadata.get('plane_class_ids', [])
        if not isinstance(plane_ids, list) or any(cid not in names or cid == 0 for cid in plane_ids):
            raise ValueError(f'Invalid surface IDs in {scene}')
        rows = sorted(source_manifest['frames'], key=lambda row: int(row['lidar_timestamp']))
        if not rows:
            raise ValueError(f'No frames in {scene}')
        begin = perf_counter()
        video_palette = None
        if video_classes:
            from tasks.nuscenes_sam3.python.semantic_schema import palette_for
            video_palette = palette_for(names)
            for row in source_manifest['classes']:
                if 'color_rgb' in row:
                    video_palette[int(row['id'])] = row['color_rgb']
        tracker = None if disable_bevfusion else SceneTracker(sam3_track_profiles)
        if disable_bevfusion and video_classes:
            tracker = Sam3IdTracker(sam3_track_profiles)
        filterer = ObjectPointClouds(names)
        records = [_load_frame(directory, row, dataset, scene, scene_to_global, names, lookup, plane_ids, filterer,
                               tracker, index, video_sample=video_samples.get(row['sample_token']),
                               video_classes=video_classes, video_dir=video_dir, video_palette=video_palette,
                               source_root=source_root, road_classes=road_classes)
                   for index, row in enumerate(rows)]
        tracks = tracker.tracks() if tracker is not None else []
        if motion_smoothing:
            from tasks.nuscenes_sam3.python.occ3d_motion import smooth_tracks
            smooth_tracks(records, tracks, sam3_track_profiles)
        roads = None
        if road_classes:
            from tasks.nuscenes_sam3.python.occ3d_roads import RoadLayer
            roads = RoadLayer(records, road_classes, lookup)
        load_seconds = perf_counter() - begin
        output_records = records if output_tokens is None else [
            record for record in records if record['token'] in output_tokens
        ]
        # Keep the frame's observations before FPS and cross-frame KNN modify them.
        current_points = {record['token']: (record['xyz'], record['labels'].copy()) for record in output_records}
        for record in output_records:
            if video_classes:
                _capture_source(record, _apply(record['xyz'], record['scene_to_ego']), names, grid)
        voted = None
        vote_started = perf_counter()
        if modules['occupancy_vote']:
            from tasks.nuscenes_sam3.python.occ3d_voting import scene_free_votes

            print(f'OCC3D_STAGE occupancy_vote {len(records)} frames in {scene}', flush=True)
            voted = scene_free_votes(_nu_vote_observations(records),
                                     [r['scene_to_ego'] for r in output_records], len(records), grid,
                                     modules['occupancy_vote_percent'])
        vote_seconds = perf_counter() - vote_started if modules['occupancy_vote'] else 0.
        scene_cloud, templates, timers = _fuse_scene_points(records, static_scope, knn, modules)
        timers['occupancy_vote_seconds'] = vote_seconds
        report = {'frames': len(output_records), 'fusion_frames': len(records),
                  'fused_points': len(scene_cloud[0]), 'object_templates': len(templates),
                  'source_complete_scene': bool(metadata.get('complete_scene')), 'read_and_tracking_seconds': load_seconds,
                  'source_class_mapping': {name: CLASSES[lookup[cid]] if lookup[cid] != UNMAPPED else None
                                           for cid, name in names.items()}, **timers}
        manifest['scene_reports'][scene] = report
        viewer['tracks_by_scene'][scene] = tracks
        for record in output_records:
            frame_started = perf_counter()
            token = record['token']
            if token in seen:
                raise ValueError(f'Duplicate sample token {token}')
            seen.add(token)
            frame_folder = out / 'frames' / token
            frame_folder.mkdir()
            transform = record['scene_to_ego']
            raw = _apply(record['xyz'], transform)
            direct_points, direct_labels = current_points.pop(token)
            direct_xyz = _apply(direct_points, transform)
            display_labels = record.get('point_semantics', direct_labels)
            lidar_preview = _write_lidar_layer(frame_folder, direct_xyz, display_labels)
            cameras, views, camera_metadata = _cameras(dataset, record, source_root, lookup, out,
                                                        names=names, refine=refine, xyz_ego=direct_xyz,
                                                        point_labels=display_labels)
            voted_free = None if voted is None else voted.in_frame(grid, transform)
            semantics, occupied, voted_free = _voxelize_frame(
                scene_cloud, record, templates, lower, upper, resolution, voted_free=voted_free)
            origin = record['lidar_to_ego'][:3, 3]
            options = (semantics, occupied, raw, origin, cameras, lower, resolution)
            vote_options = {'voted_free': voted_free,
                            'full_frame_returns': _vote_returns(record, direct_xyz, legacy_occupancy_vote)}
            labels = visibility(*options, occlusion=occlusion, refine=refine,
                                include_occupied_mask=True, exclude_ego_roof=True, **vote_options)
            archive = frame_folder / 'labels.npz'
            np.savez_compressed(archive, **{key: labels[key] for key in ('semantics', 'mask_lidar', 'mask_camera')})
            picture = {**_packed(labels), 'current': _current_frame_preview(
                direct_xyz, direct_labels, origin, cameras, grid, exclude_ego_roof=True)}
            if refine:
                picture['before'] = _packed(visibility(*options, occlusion=occlusion,
                                                       include_occupied_mask=True, exclude_ego_roof=True, **vote_options))
            source_fields = _source_preview(record, viewer, frame_folder, names, lookup, picture)
            if roads is not None:
                source_fields.update(roads.write_frame(record, grid, labels, picture, frame_folder))
            payload = frame_folder / 'preview.js'
            index = len(viewer['frames'])
            payload.write_text(f'window.__occ3dFrame({index},' + json.dumps(picture, separators=(',', ':')) + ');\n', encoding='utf-8')
            timestamp = record['timestamp_us']
            viewer['frames'].append({'scene': scene, 'token': token, 'timestamp_us': timestamp,
                                     'data_src': payload.relative_to(out).as_posix(), 'cameras': views,
                                     'lidar_src': lidar_preview.relative_to(out).as_posix(),
                                     **_viewer_frame_objects(record)})
            manifest['frames'].append({
                'scene': scene, 'token': token, 'timestamp_us': timestamp,
                'npz': archive.relative_to(out).as_posix(), 'sha256': _digest(archive),
                'ego_pose': {key: record['ego'][key] for key in ('translation', 'rotation')},
                'lidar': {'token': record['lidar']['token'], 'path': record['lidar']['filename'],
                          'lidar_to_ego': record['lidar_to_ego'].tolist()},
                **_motion_fields(record), **source_fields,
                **({'sam3_instances': record['sam3_instances']} if 'sam3_instances' in record else {}),
                'camera_sensor': camera_metadata, 'statistics': _label_stats(labels),
                'ego_roof_returns_removed': record['ego_roof_returns_removed'],
                'box_filter': record['box_filter'], 'elapsed_seconds': round(perf_counter() - frame_started, 3),
            })
            print(f'OCC3D_FRAME {scene} {token}', flush=True)
    from tasks.nuscenes_sam3.python.occ3d_preview_html import render_viewer

    (out / 'index.html').write_text(render_viewer(viewer), encoding='utf-8')
    manifest.update(status='completed', elapsed_seconds=round(perf_counter() - start, 3))
    save_json(out / 'manifest.json', manifest)
    return manifest


def _validate_label_archive(path, shape=SHAPE):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'semantics', 'mask_lidar', 'mask_camera'}:
            raise ValueError(f'Invalid Occ3D label archive keys: {path}')
        semantics = data['semantics']
        if semantics.dtype != np.uint8 or semantics.shape != shape or np.any(semantics > 17):
            raise ValueError(f'Invalid Occ3D semantics array: {path}')
        for key in ('mask_lidar', 'mask_camera'):
            mask = data[key]
            if mask.shape != shape or mask.dtype not in (np.dtype(bool), np.dtype(np.uint8)) or np.any(mask > 1):
                raise ValueError(f'Invalid Occ3D {key}: {path}')


def _link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve(strict=True) != source:
            raise ValueError(f'Conflicting media paths for {target}')
    else:
        target.symlink_to(os.path.relpath(source, target.parent))


def export(input_dir, output_dir):
    start = perf_counter()
    source = Path(input_dir).resolve(strict=True)
    manifest = _json(_contained(source, 'manifest.json'))
    if (manifest.get('format') != PREVIEW_FORMAT or manifest.get('status') != 'completed'
            or not manifest.get('frames')):
        raise ValueError('Select a completed Occ3D preview')
    dataset_id = manifest.get('dataset_id', 'nuscenes')
    if dataset_id not in ('nuscenes', 'vla'):
        raise ValueError(f'Unknown Occ3D data source {dataset_id!r}')
    saved_grid = manifest['grid']
    grid = grid_config(saved_grid['lower'], saved_grid['upper'], saved_grid['resolution'])
    valid_frames = (grid['frame'], VLA_GRID_FRAME) if dataset_id == 'vla' else (grid['frame'],)
    if (any(saved_grid.get(key) != grid[key] for key in ('shape', 'axis_order'))
            or saved_grid.get('frame') not in valid_frames):
        raise ValueError('Preview grid metadata does not match its geometry')
    standard_grid = grid == grid_config()
    if dataset_id == 'vla':
        grid['frame'] = VLA_GRID_FRAME
    shape = tuple(grid['shape'])
    dataset = Path(manifest['dataset_root']).resolve(strict=True)
    out = _new_output(output_dir)
    annotations = {key: manifest[key] for key in ('train_split', 'val_split')}
    scenes = annotations['scene_infos'] = {}
    seen = set()
    for frame in manifest['frames']:
        token, scene = _component(frame['token']), _component(frame['scene'])
        if token in seen:
            raise ValueError(f'Duplicate preview sample {token}')
        seen.add(token)
        source_npz = _contained(source, frame['npz'])
        label_path = Path('gts') / scene / token / 'labels.npz'
        target = out / label_path
        target.parent.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source_npz, target)
        if _digest(target) != frame['sha256']:
            raise ValueError(f'Preview label bytes changed for {token}')
        _validate_label_archive(target, shape)
        camera_sensor = {}
        for camera_token, camera in frame['camera_sensor'].items():
            image_path = _contained(dataset, camera['source_path'])
            image_name = image_path.name
            if dataset_id == 'vla':
                image_name = f'{scene}__{image_name}'
            media_path = Path('imgs') / _component(camera['channel']) / image_name
            _link(image_path, out / media_path)
            camera_sensor[_component(camera_token)] = {key: value for key, value in camera.items() if key != 'source_path'}
            camera_sensor[camera_token]['img_path'] = media_path.as_posix()
        if dataset_id == 'vla':
            lidars = frame['lidar_sensors']
            if not isinstance(lidars, list) or not lidars:
                raise ValueError(f'Missing VLA LiDAR scans for {token}')
            sensors = []
            for lidar in lidars:
                lidar_source = _contained(dataset, lidar['path'])
                lidar_path = Path('lidar') / _component(lidar['channel']) / (
                    _component(lidar['token']) + lidar_source.suffix)
                _link(lidar_source, out / lidar_path)
                sensors.append({**lidar, 'path': lidar_path.as_posix()})
            lidar_metadata = {'lidar_sensors': sensors, 'timestamp_ns': frame['timestamp_ns']}
        else:
            lidar = dict(frame['lidar'])
            lidar_source = _contained(dataset, lidar['path'])
            lidar_path = Path('lidar') / (_component(lidar['token']) + '.bin')
            _link(lidar_source, out / lidar_path)
            lidar['path'] = lidar_path.as_posix()
            lidar_metadata = {'lidar_sensor': lidar}
        if 'sam3_instances' in frame:
            lidar_metadata['sam3_instances'] = frame['sam3_instances']
        if 'sam3_semantics' in frame:
            native_path = _contained(source, frame['sam3_semantics'])
            native_target = target.with_name('sam3_semantics.npz')
            shutil.copyfile(native_path, native_target)
            if _digest(native_target) != frame['sam3_sha256']:
                raise ValueError(f'SAM 3 point semantics changed for {token}')
            lidar_metadata['sam3_semantics'] = native_target.relative_to(out).as_posix()
        if 'road_instances' in frame:
            road_path = _contained(source, frame['road_instances'])
            road_target = target.with_name('road_instances.npz')
            shutil.copyfile(road_path, road_target)
            if _digest(road_target) != frame['road_sha256']:
                raise ValueError(f'Road instances changed for {token}')
            lidar_metadata.update(road_instances=road_target.relative_to(out).as_posix(), roads=frame['roads'])
        scene_info = scenes.setdefault(scene, {})
        previous = next(reversed(scene_info), '')
        scene_info[token] = {'timestamp': str(frame['timestamp_us']), 'camera_sensor': camera_sensor,
                             'ego_pose': frame['ego_pose'], 'gt_path': label_path.as_posix(),
                             'prev': previous, 'next': '', **lidar_metadata, **_motion_fields(frame)}
        if previous:
            scene_info[previous]['next'] = token
        print(f'OCC3D_FRAME {scene} {token}', flush=True)
    if dataset_id == 'vla':
        annotations['dataset_id'] = dataset_id
        annotations['coordinate_frame'] = 'scene_first_sample_ego'
        annotations['split_policy'] = manifest.get('split_policy')
    save_json(out / 'annotations.json', annotations)
    report = {'format': 'occ3d-vla-pseudo-v1' if dataset_id == 'vla' else 'occ3d-nuscenes-pseudo-v1',
              'dataset_id': dataset_id, 'source_preview': str(source), 'frame_count': len(seen),
              'scene_count': len(scenes), 'grid': grid, 'classes': manifest['classes'],
              'grid_profile': ('occ3d-vla-standard' if dataset_id == 'vla' else 'occ3d-nuscenes-standard')
                              if standard_grid else 'custom',
              'elapsed_seconds': round(perf_counter() - start, 3), 'options': manifest['options'],
              'scene_fusion': manifest.get('scene_fusion'),
              'label_source': 'byte-identical_preview_archives', 'sensor_media': 'relative_symbolic_links'}
    save_json(out / 'report.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    build = stages.add_parser('preview')
    save = stages.add_parser('export')
    package = stages.add_parser('package')
    for stage in (build, save, package):
        stage.add_argument('--input-dir', type=Path, required=True)
        stage.add_argument('--output-dir', type=Path, required=True)
    package.add_argument('--media-root', type=Path,
                         help='Require dereferenced sensor links to resolve under this dataset root')
    build.add_argument('--dataset-dir', type=Path, default=ROOT / 'datasets/nuscenes')
    build.add_argument('--version', choices=('v1.0-mini', 'v1.0-trainval'), default='v1.0-mini')
    build.add_argument('--scenes', nargs='+')
    build.add_argument('--static-scope', choices=('all_static', 'surfaces'), default='all_static',
                       help='Select static KNN donors. Scene fusion uses all point observations.')
    build.add_argument('--no-occlusion', action='store_true')
    build.add_argument('--knn', action='store_true')
    build.add_argument('--refine', action='store_true')
    build.add_argument('--split-source', type=Path)
    build.add_argument('--class-map', type=Path)
    add_grid_args(build)
    add_module_args(build)
    args = parser.parse_args(argv)
    ensure_environment()
    if args.stage == 'preview':
        preview(args.input_dir, args.output_dir, args.dataset_dir, args.version, args.scenes,
                static_scope=args.static_scope, occlusion=not args.no_occlusion, knn=args.knn,
                refine=args.refine, split_source=args.split_source,
                class_map=_json(args.class_map) if args.class_map else None,
                grid_lower=args.grid_lower, grid_upper=args.grid_upper, voxel_size=args.voxel_size,
                **module_config(vars(args)))
    else:
        if args.stage == 'export':
            export(args.input_dir, args.output_dir)
        else:
            from tasks.nuscenes_sam3.python.occ3d_package import package_export

            package_export(args.input_dir, args.output_dir, media_root=args.media_root)
    print(f'OCC3D_DONE {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
