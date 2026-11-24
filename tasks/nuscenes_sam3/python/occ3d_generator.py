"""Preview and export Occ3D-nuScenes pseudo-labels from saved scene generations."""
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
from tasks.nuscenes_sam3.python.object_pointclouds import ObjectPointClouds, _box_local_points, _support_names
from tasks.nuscenes_sam3.python.object_tracking import SceneTracker
from tasks.nuscenes_sam3.python.occ3d_voxels import ego_roof_bounds
from tasks.nuscenes_sam3.python.occ3d_grid import LOWER, UPPER, RESOLUTION, add_grid_args, grid_config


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


def _join(parts, dtype, shape):
    return np.concatenate(parts) if parts else np.empty(shape, dtype=dtype)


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


def _load_frame(directory, row, dataset, scene, scene_to_global, names, lookup, plane_ids, filterer, tracker, index):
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
    xyz = _apply(lidar_xyz[keep], ego_to_scene @ lidar_to_ego).astype(np.float32)
    direct, filtered = direct[keep], filtered[keep]
    # Keep direct SAM3 labels that survived cleaning. Adjacent-image fills in the
    # source run are excluded from the box majority and from the KNN donor set.
    direct = np.where(direct == filtered, direct, 0).astype(np.uint8)
    box_report = _json(_contained(directory, row['bounding_box_file']))
    if box_report.get('metadata', {}).get('source') != 'bevfusion_detection':
        raise ValueError(f'{token} requires saved BEVFusion detector boxes')
    candidates = [box for box in box_report['boxes'] if _support_names(box) is not None]
    boxes, samples, stats = filterer.filter(candidates, xyz, direct)
    tracker.update(boxes, int(scan['timestamp']), index)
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
    return {'token': token, 'timestamp_us': int(scan['timestamp']), 'sample': sample,
            'lidar_to_ego': lidar_to_ego, 'ego_to_global': ego_to_global,
            'scene_to_ego': np.linalg.inv(ego_to_scene), 'lidar': scan, 'ego': ego,
            'source_dir': row.get('source_dir'), 'xyz': xyz, 'labels': mapped,
            'unlabeled': direct == 0, 'source_labels': direct, 'surface_ids': plane_ids,
            'owner': owner, 'mutable_zone': mutable_zone, 'local': local_points, 'boxes': boxes,
            'box_filter': stats, 'ego_roof_returns_removed': int(roof_returns.sum())}


def _knn(query, donor_xyz, donor_labels, *, radius=.6, k=5):
    """Label from frozen, radius-limited donors with a minimum of three votes."""
    labels = np.full(len(query), UNMAPPED, np.uint8)
    if len(donor_xyz) < 3 or len(query) == 0:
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
        if len(candidates) < 3:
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


def _aggregate(records, static_scope, knn):
    timers = {'knn_seconds': 0., 'aggregation_seconds': 0.}
    start = perf_counter()
    for record in records:
        record['static'] = (record['owner'] == 0) & np.isin(record['labels'], STATIC_IDS)
        surface_points = np.isin(record['source_labels'], record['surface_ids'])
        record['static'] &= surface_points if static_scope == 'surfaces' else (~record['mutable_zone'] | surface_points)
    static_xyz = np.concatenate([record['xyz'][record['static']] for record in records])
    static_labels = np.concatenate([record['labels'][record['static']] for record in records])
    templates = _templates(records)
    timers['aggregation_seconds'] += perf_counter() - start
    if knn:
        start = perf_counter()
        for record in records:
            labels, xyz, owner = record['labels'], record['xyz'], record['owner']
            queries = np.flatnonzero(record['unlabeled'] & ~record['mutable_zone'])
            votes = _knn(xyz[queries], static_xyz, static_labels)
            assigned = queries[votes != UNMAPPED]
            labels[assigned] = votes[votes != UNMAPPED]
            record['static'][assigned] = True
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
                votes = _knn(local[keep], donor_xyz[defined], donor_labels[defined])
                accepted = votes != UNMAPPED
                indices = indices[keep][accepted]
                if len(indices):
                    labels[indices] = votes[accepted]
                    owner[indices] = track_id
                    prior_xyz, prior_labels = record['local'][track_id]
                    record['local'][track_id] = (np.concatenate((prior_xyz, local[keep][accepted])),
                                                  np.concatenate((prior_labels, votes[accepted])))
        timers['knn_seconds'] = perf_counter() - start
        start = perf_counter()
        static_xyz = np.concatenate([record['xyz'][record['static']] for record in records])
        static_labels = np.concatenate([record['labels'][record['static']] for record in records])
        templates = _templates(records)
        timers['aggregation_seconds'] += perf_counter() - start
    return (static_xyz, static_labels), templates, timers


def _assembly(record, static, templates):
    xyz, labels, owner = (record[key] for key in ('xyz', 'labels', 'owner'))
    restored_xyz, restored_labels, replaced = [], [], []
    for box in record['boxes']:
        track_id = box['track_id']
        if track_id in templates:
            local, semantic = templates[track_id]
            restored_xyz.append(_apply(local, np.asarray(box['object_cloud_pose'])))
            restored_labels.append(semantic)
            replaced.append(track_id)
    keep = ~record['static'] & ~np.isin(owner, replaced)
    return (static, (xyz[keep], labels[keep]),
            (_join(restored_xyz, np.float32, (0, 3)), _join(restored_labels, np.uint8, (0,))))


def _viewer_frame_objects(record):
    transform = record['scene_to_ego']
    return {
        'scene_to_ego': transform[:3].tolist(),
        'boxes': [
            {'track_id': box['track_id'],
             'corners_ego': _apply(np.asarray(box['corners_scene']), transform).tolist()}
            for box in record['boxes']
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


def _cameras(dataset, record, source_root, lookup, out, *, names, refine):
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
        inputs.append({'intrinsic': output['intrinsic'], 'width': width, 'height': height,
                       'camera_to_ego': world_to_ego @ output['camera_to_global']})
        calibration = dataset.tables['calibrated_sensor'][raw['calibrated_sensor_token']]
        view = {'channel': channel, 'src': path.as_posix()}
        saved = Path(record['source_dir']) / 'cameras' if record['source_dir'] else None
        if refine or (saved is not None and (source_root / saved / f'{channel}_class_ids.png').is_file()):
            if saved is None:
                raise ValueError(f'Image refinement requires saved SAM3 masks for {token}')
            mask = _load_camera_mask(source_root, saved, channel, token, camera_token, (width, height))
            if refine:
                inputs[-1]['mask'] = lookup[mask]
            overlay_path = path.with_name(f'{path.stem}_occ3d_overlay.jpg')
            _camera_overlay(thumbnail, mask, lookup, names, record, output).save(out / overlay_path, quality=90)
            view['overlay_src'] = overlay_path.as_posix()
        views.append(view)
        annotations[camera_token] = {
            'channel': channel, 'img_path': (Path('imgs') / channel / image_path.name).as_posix(),
            'source_path': raw['filename'], 'timestamp_us': int(output['timestamp']),
            'intrinsic': output['intrinsic'].tolist(),
            'extrinsic': {key: calibration[key] for key in ('translation', 'rotation')},
            'ego_pose': {key: output['ego_pose'][key] for key in ('translation', 'rotation')},
        }
    return inputs, views, annotations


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
            grid_lower=LOWER, grid_upper=UPPER, voxel_size=RESOLUTION, target_tokens=None):
    """Fuse saved scene observations and optionally emit a subset of the keyframes."""
    from tasks.nuscenes_sam3.python.occ3d_voxels import visibility, voxelize

    start = perf_counter()
    if static_scope not in ('all_static', 'surfaces') or (refine and not occlusion):
        raise ValueError('Use a valid static scope and enable occlusion when refining')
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
                            'refine': refine, 'class_map': overrides},
                'ego_roof_filter': {'reference': 'LIDAR_TOP mount in ego coordinates',
                                    'voxel_exclusion': 'roof envelope and current sensor origin cells'},
                'label_type': 'pseudo_labels', 'scene_reports': {}}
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
        if static_scope == 'surfaces' and 'plane_class_ids' not in metadata:
            raise ValueError(f'Surface-only aggregation requires saved plane_class_ids in {scene}')
        plane_ids = metadata.get('plane_class_ids', [])
        if not isinstance(plane_ids, list) or any(cid not in names or cid == 0 for cid in plane_ids):
            raise ValueError(f'Invalid surface IDs in {scene}')
        rows = sorted(source_manifest['frames'], key=lambda row: int(row['lidar_timestamp']))
        if not rows:
            raise ValueError(f'No frames in {scene}')
        begin = perf_counter()
        tracker, filterer = SceneTracker(), ObjectPointClouds(names)
        records = [_load_frame(directory, row, dataset, scene, scene_to_global, names, lookup, plane_ids, filterer, tracker, index)
                   for index, row in enumerate(rows)]
        load_seconds = perf_counter() - begin
        static, templates, timers = _aggregate(records, static_scope, knn)
        output_records = records if output_tokens is None else [
            record for record in records if record['token'] in output_tokens
        ]
        report = {'frames': len(output_records), 'fusion_frames': len(records),
                  'static_points': len(static[0]), 'object_templates': len(templates),
                  'source_complete_scene': bool(metadata.get('complete_scene')), 'read_and_tracking_seconds': load_seconds,
                  'source_class_mapping': {name: CLASSES[lookup[cid]] if lookup[cid] != UNMAPPED else None
                                           for cid, name in names.items()}, **timers}
        manifest['scene_reports'][scene] = report
        viewer['tracks_by_scene'][scene] = tracker.tracks()
        for record in output_records:
            frame_started = perf_counter()
            token = record['token']
            if token in seen:
                raise ValueError(f'Duplicate sample token {token}')
            seen.add(token)
            frame_folder = out / 'frames' / token
            frame_folder.mkdir()
            cameras, views, camera_metadata = _cameras(dataset, record, source_root, lookup, out, names=names, refine=refine)
            transform = record['scene_to_ego']
            cloud = [(_apply(points, transform), labels) for points, labels in _assembly(record, static, templates)]
            semantics, occupied = voxelize(cloud, lower, upper, resolution)
            raw = _apply(record['xyz'], transform)
            origin = record['lidar_to_ego'][:3, 3]
            options = (semantics, occupied, raw, origin, cameras, lower, resolution)
            labels = visibility(*options, occlusion=occlusion, refine=refine,
                                include_occupied_mask=True, exclude_ego_roof=True)
            archive = frame_folder / 'labels.npz'
            np.savez_compressed(archive, **{key: labels[key] for key in ('semantics', 'mask_lidar', 'mask_camera')})
            picture = _packed(labels)
            if refine:
                picture['before'] = _packed(visibility(*options, occlusion=occlusion,
                                                       include_occupied_mask=True, exclude_ego_roof=True))
            payload = frame_folder / 'preview.js'
            index = len(viewer['frames'])
            payload.write_text(f'window.__occ3dFrame({index},' + json.dumps(picture, separators=(',', ':')) + ');\n', encoding='utf-8')
            timestamp = record['timestamp_us']
            viewer['frames'].append({'scene': scene, 'token': token, 'timestamp_us': timestamp,
                                     'data_src': payload.relative_to(out).as_posix(), 'cameras': views,
                                     **_viewer_frame_objects(record)})
            manifest['frames'].append({
                'scene': scene, 'token': token, 'timestamp_us': timestamp,
                'npz': archive.relative_to(out).as_posix(), 'sha256': _digest(archive),
                'ego_pose': {key: record['ego'][key] for key in ('translation', 'rotation')},
                'lidar': {'token': record['lidar']['token'], 'path': record['lidar']['filename'],
                          'lidar_to_ego': record['lidar_to_ego'].tolist()},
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
    saved_grid = manifest['grid']
    grid = grid_config(saved_grid['lower'], saved_grid['upper'], saved_grid['resolution'])
    if any(saved_grid.get(key) != grid[key] for key in ('shape', 'axis_order', 'frame')):
        raise ValueError('Preview grid metadata does not match its geometry')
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
            media_path = Path('imgs') / _component(camera['channel']) / image_path.name
            _link(image_path, out / media_path)
            camera_sensor[_component(camera_token)] = {key: value for key, value in camera.items() if key != 'source_path'}
            camera_sensor[camera_token]['img_path'] = media_path.as_posix()
        lidar = dict(frame['lidar'])
        lidar_source = _contained(dataset, lidar['path'])
        lidar_path = Path('lidar') / (_component(lidar['token']) + '.bin')
        _link(lidar_source, out / lidar_path)
        lidar['path'] = lidar_path.as_posix()
        scene_info = scenes.setdefault(scene, {})
        previous = next(reversed(scene_info), '')
        scene_info[token] = {'timestamp': str(frame['timestamp_us']), 'camera_sensor': camera_sensor,
                             'ego_pose': frame['ego_pose'], 'lidar_sensor': lidar, 'gt_path': label_path.as_posix(),
                             'prev': previous, 'next': ''}
        if previous:
            scene_info[previous]['next'] = token
        print(f'OCC3D_FRAME {scene} {token}', flush=True)
    save_json(out / 'annotations.json', annotations)
    report = {'format': 'occ3d-nuscenes-pseudo-v1', 'source_preview': str(source), 'frame_count': len(seen),
              'scene_count': len(scenes), 'grid': grid, 'classes': manifest['classes'],
              'grid_profile': 'occ3d-nuscenes-standard' if grid == grid_config() else 'custom',
              'elapsed_seconds': round(perf_counter() - start, 3), 'options': manifest['options'],
              'label_source': 'byte-identical_preview_archives', 'sensor_media': 'relative_symbolic_links'}
    save_json(out / 'report.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    build = stages.add_parser('preview')
    save = stages.add_parser('export')
    for stage in (build, save):
        stage.add_argument('--input-dir', type=Path, required=True)
        stage.add_argument('--output-dir', type=Path, required=True)
    build.add_argument('--dataset-dir', type=Path, default=ROOT / 'datasets/nuscenes')
    build.add_argument('--version', choices=('v1.0-mini', 'v1.0-trainval'), default='v1.0-mini')
    build.add_argument('--scenes', nargs='+')
    build.add_argument('--static-scope', choices=('all_static', 'surfaces'), default='all_static')
    build.add_argument('--no-occlusion', action='store_true')
    build.add_argument('--knn', action='store_true')
    build.add_argument('--refine', action='store_true')
    build.add_argument('--split-source', type=Path)
    build.add_argument('--class-map', type=Path)
    add_grid_args(build)
    args = parser.parse_args(argv)
    ensure_environment()
    if args.stage == 'preview':
        preview(args.input_dir, args.output_dir, args.dataset_dir, args.version, args.scenes,
                static_scope=args.static_scope, occlusion=not args.no_occlusion, knn=args.knn,
                refine=args.refine, split_source=args.split_source,
                class_map=_json(args.class_map) if args.class_map else None,
                 grid_lower=args.grid_lower, grid_upper=args.grid_upper, voxel_size=args.voxel_size)
    else:
        export(args.input_dir, args.output_dir)
    print(f'OCC3D_DONE {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
