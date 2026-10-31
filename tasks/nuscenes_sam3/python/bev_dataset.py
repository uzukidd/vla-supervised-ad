#!/usr/bin/env python
"""Export scene-fused surface BEV labels in current-frame ego-yaw grids.

中文说明：将全场景染色点云铺平标签导出到当前帧 BEV；媒体使用相对符号链接。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from shared.python.runtime import ROOT, ensure_environment, save_json
from tasks.flat_ground.python.geometry import bev_ground_grid, ego_yaw_frame, pose_matrix
from tasks.flat_ground.python.project_semantics import CameraFrames


SUPPORT_NOTE = ("Nearest source-cell support repeated at target cell centres; not conserved point counts. "
                "最近源单元格支持数按目标中心重复采样；不守恒，不可作为点数求和。")


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _name(value, kind):
    if not isinstance(value, str) or not value or value in ('.', '..') or any(c in value for c in '/\\'):
        raise ValueError(f'Invalid {kind}: {value!r}')
    return value


def _rigid(value, name):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), rtol=0, atol=1e-7)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, rtol=0, atol=1e-7)):
        raise ValueError(f'{name} must be a finite rigid 4x4 transform')
    return matrix


def _sources(input_dir, scenes, version):
    if input_dir.is_file():
        paths = [input_dir]
    elif (input_dir / 'manifest.json').is_file():
        paths = [input_dir / 'manifest.json']
    else:
        paths = sorted(input_dir.glob('*/manifest.json'))
    if not paths:
        raise FileNotFoundError(f'No scene manifests under {input_dir}')
    available = {}
    for path in paths:
        manifest = _json(path)
        name = _name(manifest['scene'], 'scene name')
        if name in available:
            raise ValueError(f'Duplicate source scene {name}')
        available[name] = (path, manifest)
    if scenes is not None:
        if isinstance(scenes, (str, bytes)):
            raise ValueError('scenes must be a nonempty sequence of scene names')
        scenes = list(scenes)
        if not scenes or len(set(scenes)) != len(scenes):
            raise ValueError('scenes must be nonempty and unique')
        missing = set(scenes) - available.keys()
        if missing:
            raise ValueError(f'Requested scenes missing from source: {sorted(missing)}')
    selected = [available[name] for name in sorted(available if scenes is None else scenes)]
    for path, manifest in selected:
        declared = [manifest.get('version'), manifest.get('metadata', {}).get('version')]
        for directory in (path.parent, path.parent.parent):
            config = directory / 'run_config.json'
            if config.is_file():
                declared.append(_json(config).get('version'))
        if any(value is not None and value != version for value in declared):
            raise ValueError(f'Source version mismatch for {manifest["scene"]}: expected {version}')
    return selected


def _surface_schema(path, manifest, flat):
    ids = flat.get('metadata', {}).get('surface_class_ids')
    if ids is None:
        ids = manifest.get('metadata', {}).get('plane_class_ids', manifest.get('plane_class_ids'))
    if (not isinstance(ids, list) or not ids or any(type(cid) is not int or not 1 <= cid <= 254 for cid in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Saved surface_class_ids must be nonempty unique class IDs in 1..254')
    rows = manifest.get('classes')
    if rows is None:
        for directory in (path.parent, path.parent.parent):
            candidate = directory / 'classes.json'
            if candidate.is_file():
                rows = _json(candidate)
                break
    if not isinstance(rows, list) or any(not isinstance(row, dict) or type(row.get('id')) is not int for row in rows):
        raise ValueError('Source classes must be saved class rows')
    by_id = {row['id']: row for row in rows}
    if len(by_id) != len(rows) or set([0, *ids]) - by_id.keys():
        raise ValueError('Source taxonomy must contain unknown 0 and all surface IDs')
    result = []
    for cid in [0, *sorted(ids)]:
        row = dict(by_id[cid])
        if not isinstance(row.get('name'), str) or not row['name']:
            raise ValueError('Source class names must be nonempty')
        color = row.get('color_rgb', row.get('color', [170, 177, 188] if cid == 0 else [80, 160, 100]))
        if not isinstance(color, list) or len(color) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in color):
            raise ValueError('Source class colors must be RGB byte lists')
        row['color_rgb'] = color
        result.append(row)
    return sorted(ids), result


def _flat_arrays(archive, prefix='fused'):
    keys, classes, counts = (archive[f'{prefix}_{suffix}'] for suffix in ('indices', 'class_ids', 'point_counts'))
    return _sparse_arrays(keys, classes, counts, prefix)


def _sparse_arrays(keys, classes, counts, prefix):
    if keys.ndim != 2 or keys.shape[1] != 2 or keys.dtype.kind not in 'iu':
        raise ValueError(f'{prefix}: integer source indices must have shape (N, 2)')
    if keys.dtype.kind == 'u' and np.any(keys > np.iinfo(np.int64).max):
        raise ValueError('Source indices exceed int64')
    if (classes.shape != (len(keys),) or classes.dtype.kind not in 'iu'
            or np.any(classes < 0) or np.any(classes > 254)):
        raise ValueError(f'{prefix}: class IDs must be aligned integers in 0..254')
    if counts.shape != (len(keys),) or counts.dtype.kind not in 'iu' or np.any(counts < 0):
        raise ValueError(f'{prefix}: support counts must be aligned nonnegative integers')
    keys = keys.astype(np.int64)
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError(f'{prefix}: duplicate source cells')
    return keys, classes.astype(np.uint8), counts.astype(np.uint64)


def _aligned_arrays(archive):
    support_type = 'point_counts' if 'point_counts' in archive else 'observation_count'
    arrays = _sparse_arrays(archive['indices'], archive['class_ids'], archive[support_type], 'elevation_fill_aligned_fused')
    inferred = archive['inferred_mask']
    if inferred.shape != arrays[1].shape or inferred.dtype.kind != 'b':
        raise ValueError('Aligned source inferred_mask must be boolean and align with indices')
    resolution = np.asarray(archive['resolution'])
    origin = np.asarray(archive['origin'], dtype=np.float64)
    if resolution.shape != () or resolution.dtype.kind not in 'iuf':
        raise ValueError('Aligned source resolution must be a numeric scalar')
    return arrays, inferred, float(resolution), origin, support_type


def _resample(xy, grid_to_global, scene_to_global, origin, source_resolution, keys, classes, counts, surface_ids,
              source_inferred_mask=None):
    if source_inferred_mask is not None:
        source_inferred_mask = np.asarray(source_inferred_mask)
        if source_inferred_mask.shape != classes.shape or source_inferred_mask.dtype.kind != 'b':
            raise ValueError('Source inferred_mask must be boolean and align with classes')
    grid_to_scene = np.linalg.inv(scene_to_global) @ grid_to_global
    points = np.column_stack((xy.reshape(-1, 2), np.zeros(xy.shape[0] * xy.shape[1])))
    scene_xy = (points @ grid_to_scene[:3, :3].T + grid_to_scene[:3, 3])[:, :2]
    with np.errstate(over='ignore', invalid='ignore'):
        lookup = np.floor((scene_xy - origin) / source_resolution)
    if not np.isfinite(lookup).all() or np.any(lookup < -(2. ** 63)) or np.any(lookup >= 2. ** 63):
        raise ValueError('Target source indices exceed int64')
    lookup = lookup.astype(np.int64)
    # A structured-key binary search avoids a dense source grid and handles negative XY.
    pair_type = np.dtype([('x', '<i8'), ('y', '<i8')])
    source = np.ascontiguousarray(keys, dtype='<i8').view(pair_type).ravel()
    target = np.ascontiguousarray(lookup, dtype='<i8').view(pair_type).ravel()
    order = np.argsort(source)
    positions = np.searchsorted(source[order], target)
    labels = np.zeros(len(target), np.uint8)
    support = np.zeros(len(target), np.uint64)
    inferred = np.zeros(len(target), bool)
    if len(source):
        bounded = np.minimum(positions, len(source) - 1)
        matched = (positions < len(source)) & (source[order][bounded] == target)
        destination = np.flatnonzero(matched)
        source_index = order[bounded[matched]]
        eligible = np.isin(classes[source_index], surface_ids)
        if source_inferred_mask is None:
            eligible &= counts[source_index] > 0
        destination, source_index = destination[eligible], source_index[eligible]
        labels[destination] = classes[source_index]
        support[destination] = counts[source_index]
        if source_inferred_mask is not None:
            inferred[destination] = source_inferred_mask[source_index]
    labels, support = labels.reshape(xy.shape[:2]), support.reshape(xy.shape[:2])
    valid = labels > 0
    inferred = valid & inferred.reshape(xy.shape[:2])
    return {'labels': labels, 'valid_mask': valid, 'observed_mask': valid & ~inferred,
            'inferred_mask': inferred, 'support_count': support}


def _link(source, target, links, token):
    source = Path(source).resolve(strict=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    if token in links:
        previous_source, previous_target = links[token]
        if source != previous_source or target != previous_target:
            raise ValueError(f'Conflicting media token {token}')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(os.path.relpath(source, start=target.parent))
    links[token] = (source, target)


def _prepare(dataset, selected, version, label_source='occupancy_flat_fused'):
    lidars = {}
    for record in dataset.tables['sample_data'].values():
        if not record['is_key_frame']:
            continue
        cal = dataset.tables['calibrated_sensor'][record['calibrated_sensor_token']]
        sensor = dataset.tables['sensor'][cal['sensor_token']]
        if sensor['channel'] == 'LIDAR_TOP':
            if record['sample_token'] in lidars:
                raise ValueError('Duplicate LiDAR keyframe')
            lidars[record['sample_token']] = record
    prepared, taxonomy, seen = [], None, set()
    for path, manifest in selected:
        flat_path = path.parent / manifest.get('occupancy_flat', {}).get('metadata_file', 'occupancy_flat.json')
        npz_path = (path.parent / manifest.get('occupancy_flat', {}).get('npz', 'occupancy_flat.npz')
                    if label_source == 'occupancy_flat_fused'
                    else path.parent / 'bev_map' / 'elevation_fill_aligned_fused.npz')
        flat = _json(flat_path)
        source_resolution = flat['resolution']
        origin = np.asarray(flat['origin'], dtype=np.float64)
        if (isinstance(source_resolution, bool) or not np.isfinite(source_resolution) or source_resolution <= 0
                or origin.shape != (2,) or not np.isfinite(origin).all()):
            raise ValueError('Saved occupancy resolution/origin must be finite and valid')
        surface_ids, rows = _surface_schema(path, manifest, flat)
        if taxonomy is None:
            taxonomy = rows
        elif rows != taxonomy:
            raise ValueError('Selected scenes have different surface taxonomies')
        metadata = manifest.get('metadata', {})
        scene_to_global = _rigid(manifest.get('scene_to_global', metadata.get('scene_to_global')), 'scene_to_global')
        frames = manifest['frames']
        if not frames or len(flat['frames']) != len(frames):
            raise ValueError('Scene must have aligned nonempty manifest and occupancy frames')
        records = []
        with np.load(npz_path, allow_pickle=False) as archive:
            if label_source == 'occupancy_flat_fused':
                fused_arrays = _flat_arrays(archive)
                source_inferred_mask, support_type = None, 'point_counts'
            else:
                fused_arrays, source_inferred_mask, source_resolution, origin, support_type = _aligned_arrays(archive)
                if (not np.isfinite(source_resolution) or source_resolution <= 0
                        or origin.shape != (2,) or not np.isfinite(origin).all()):
                    raise ValueError('Saved aligned resolution/origin must be finite and valid')
                if not np.isin(fused_arrays[1], surface_ids).all():
                    raise ValueError('Aligned source class_ids must use saved surface IDs')
            for index, frame in enumerate(frames):
                token = _name(frame['sample_token'], 'sample token')
                if token in seen:
                    raise ValueError(f'Duplicate sample token {token}')
                seen.add(token)
                sample = dataset.tables['sample'][token]
                scene = dataset.tables['scene'][sample['scene_token']]
                if scene['name'] != manifest['scene']:
                    raise ValueError(f'Sample {token} does not belong to source scene')
                scan = lidars[token]
                if frame.get('lidar_token', scan['token']) != scan['token']:
                    raise ValueError(f'Saved LiDAR token mismatch for {token}')
                _name(scan['token'], 'LiDAR token')
                lidar_path = (dataset.root / scan['filename']).resolve(strict=True)
                if not lidar_path.is_file():
                    raise FileNotFoundError(lidar_path)
                ego = dataset.tables['ego_pose'][scan['ego_pose_token']]
                cal = dataset.tables['calibrated_sensor'][scan['calibrated_sensor_token']]
                cameras = dataset.cameras(token)
                for camera in cameras:
                    _name(camera['camera'], 'camera channel')
                    _name(camera['camera_token'], 'camera token')
                    _rigid(camera['camera_to_global'], 'camera_to_global')
                    intrinsic = np.asarray(camera['intrinsic'])
                    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all() or np.linalg.matrix_rank(intrinsic) != 3:
                        raise ValueError('Camera K must be finite and invertible')
                records.append({'sample': sample, 'scan': scan, 'ego': ego, 'lidar_path': lidar_path,
                                'lidar_to_global': pose_matrix(ego) @ pose_matrix(cal), 'cameras': cameras,
                                'source_index': index})
        scene_token = records[0]['sample']['scene_token']
        total = sum(sample['scene_token'] == scene_token for sample in dataset.tables['sample'].values())
        prepared.append({'name': manifest['scene'], 'manifest_path': path, 'metadata': metadata,
                         'flat_path': flat_path, 'npz_path': npz_path, 'flat': flat, 'surface_ids': surface_ids,
                         'scene_to_global': scene_to_global, 'records': records, 'dataset_frames': total,
                         'fused_arrays': fused_arrays, 'source_inferred_mask': source_inferred_mask,
                         'source_resolution': source_resolution, 'source_origin': origin, 'support_count_type': support_type,
                         'source_frame_tokens': [record['sample']['token'] for record in records],
                         'source_lidar_timestamps_us': [int(record['scan']['timestamp']) for record in records]})
    return prepared, taxonomy


def export_bev_dataset(input_dir, output_dir, dataset_dir, version='v1.0-mini', scenes=None,
                       resolution=.2, roi_size=100., label_source='occupancy_flat_fused') -> dict:
    """Export selected fused-scene surface cells in each frame grid, linking current media.

    中文：选择补全前或补全后的全场景铺平标签，媒体对应当前帧；保留原编号，失败保留文件，禁止覆盖。
    """
    if label_source not in ('occupancy_flat_fused', 'elevation_fill_flat_fused'):
        raise ValueError(f'Unknown label_source: {label_source!r}')
    input_dir, output, dataset_dir = (Path(value).resolve() for value in (input_dir, output_dir, dataset_dir))
    if scenes is not None and not isinstance(scenes, (str, bytes)):
        scenes = list(scenes)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'Output must be new or empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    state = {'status': 'running', 'input_dir': str(input_dir), 'output_dir': str(output),
             'dataset_dir': str(dataset_dir), 'version': version, 'resolution': resolution, 'roi_size': roi_size,
             'label_source': label_source,
             'requested_scenes': list(scenes) if scenes is not None and not isinstance(scenes, str) else scenes,
             'processed_frames': 0, 'scenes': [], 'created_at': datetime.now(timezone.utc).isoformat()}
    try:
        # Validate dimensions before persisting potentially nonfinite user values.
        xy, grid = bev_ground_grid(roi_size, resolution)
        state.update(resolution=grid['resolution'], roi_size=grid['roi_size'])
        save_json(output / 'export_config.json', state)
        selected = _sources(input_dir, scenes, version)
        dataset = CameraFrames(dataset_dir, version=version)
        prepared, classes = _prepare(dataset, selected, version, label_source)
        save_json(output / 'classes.json', classes)
        palette = np.zeros((256, 3), np.uint8)
        for row in classes:
            palette[row['id']] = row['color_rgb']
        semantics = {'source': 'occupancy_flat fused scene arrays only; colored point clouds flattened to XY',
                     'label_source': label_source, 'media_scope': 'current_frame', 'plane_z_global_m': 0.,
                     'method': 'colored_pointcloud_flattening', 'label_scope': 'all_exported_scene_frames',
                     'surface_class_ids': [row['id'] for row in classes if row['id']],
                     'original_class_ids_preserved': True, 'unknown_id': 0, 'fused_scene_labels_used': True,
                     'temporal_leakage': 'Scene-wide fused labels can include future frames relative to current-frame media',
                     'resampling': 'target cell centres; floor((source_scene_xy - origin) / source_resolution)',
                     'fill': 'none', 'support_count': SUPPORT_NOTE, 'support_count_type': 'point_counts',
                     'valid_mask': 'labels > 0', 'observed_mask': 'direct fused source-cell support; labels > 0',
                     'inferred_mask': 'always false'}
        if label_source == 'elevation_fill_flat_fused':
            support_types = sorted({source['support_count_type'] for source in prepared})
            semantics.update(
                source='bev_map/elevation_fill_aligned_fused.npz authoritative aligned sparse arrays only; flattened to global Z=0',
                method='elevation_fill_flattening', fill='saved aligned elevation fill; no additional export-time fill',
                support_count_type=support_types[0] if len(support_types) == 1 else support_types,
                support_count=SUPPORT_NOTE + ' Source point_counts when saved; otherwise observation_count counts frame label evidence, '
                    'including inferred votes, rather than LiDAR points or direct observations. Zero support does not invalidate saved labels. '
                    '有 point_counts 时使用源点支持数，否则 observation_count 表示含推断投票的帧标签证据数；非激光点数或直接观测数，零支持数不使已保存标签失效。',
                observed_mask='valid_mask & ~source inferred_mask; preserved original fused cells',
                inferred_mask='valid_mask & source inferred_mask')
        state.update(label_scope=semantics['label_scope'], label_method=semantics['method'],
                     media_scope=semantics['media_scope'], support_count_type=semantics['support_count_type'])
        links, samples = {}, []
        for source in prepared:
            scene_name = source['name']
            scene_samples = []
            for record in source['records']:
                sample, scan, ego = record['sample'], record['scan'], record['ego']
                token = sample['token']
                frame_dir = output / 'frames' / token
                bev_dir = frame_dir / 'bev'
                bev_dir.mkdir(parents=True)
                grid_to_global = ego_yaw_frame(ego, 0.)
                arrays = _resample(xy, grid_to_global, source['scene_to_global'], source['source_origin'],
                                   source['source_resolution'], *source['fused_arrays'], source['surface_ids'],
                                   source_inferred_mask=source['source_inferred_mask'])
                np.savez_compressed(bev_dir / 'labels.npz', **arrays)
                Image.fromarray(palette[arrays['labels']]).save(bev_dir / 'preview.png')
                lidar_target = output / 'media' / 'lidar' / f'{scan["token"]}.bin'
                _link(record['lidar_path'], lidar_target, links, scan['token'])
                cameras = []
                for camera in record['cameras']:
                    image_path = Path(camera['image_path'])
                    target = output / 'media' / 'cameras' / camera['camera'] / f'{camera["camera_token"]}{image_path.suffix}'
                    _link(image_path, target, links, camera['camera_token'])
                    row = {'channel': camera['camera'], 'sample_data_token': camera['camera_token'],
                           'timestamp_us': int(camera['timestamp']), 'K': np.asarray(camera['intrinsic']).tolist(),
                           'camera_to_global': np.asarray(camera['camera_to_global']).tolist(),
                           'ego_pose': camera['ego_pose'], 'path': target.relative_to(output).as_posix()}
                    raw = dataset.tables['sample_data'][camera['camera_token']]
                    if raw.get('width') and raw.get('height'):
                        row.update(width=int(raw['width']), height=int(raw['height']))
                    cameras.append(row)
                paths = {'labels': (bev_dir / 'labels.npz').relative_to(output).as_posix(),
                         'preview': (bev_dir / 'preview.png').relative_to(output).as_posix(),
                         'frame': (frame_dir / 'frame.json').relative_to(output).as_posix(),
                         'lidar': lidar_target.relative_to(output).as_posix()}
                frame = {'sample_token': token, 'scene': scene_name, 'lidar_sample_data_token': scan['token'],
                         'timestamp_us': int(scan['timestamp']), 'sample_timestamp_us': int(sample['timestamp']),
                         'shape': list(xy.shape[:2]), 'resolution_m': grid['resolution'], 'roi_size_m': grid['roi_size'],
                          'label_scope': semantics['label_scope'], 'label_method': semantics['method'],
                          'label_source': label_source, 'media_scope': semantics['media_scope'],
                          'source_file': str(source['npz_path']), 'support_count_type': source['support_count_type'],
                         'temporal_leakage': semantics['temporal_leakage'],
                         'bounds': {key: grid[key] for key in ('x_min', 'x_max', 'y_min', 'y_max')},
                         'coordinate_frame': 'LiDAR timestamp ego XY/yaw, horizontal global Z=0; metres',
                         'column_axis': '+x', 'row_axis': '-y', 'grid_to_global': grid_to_global.tolist(),
                         'grid_to_global_convention': 'metric ego-yaw xyz to global; cell x=x_min+(col+.5)*resolution, y=y_max-(row+.5)*resolution, z=0',
                         'ego_pose': ego, 'lidar_to_global': record['lidar_to_global'].tolist(),
                         'source_semantics': {**semantics, 'scene_manifest': str(source['manifest_path']),
                                              'source_file': str(source['npz_path']),
                                               **({'occupancy_npz': str(source['npz_path'])} if label_source == 'occupancy_flat_fused' else {}),
                                               'occupancy_metadata': str(source['flat_path']),
                                               'support_count_type': source['support_count_type'],
                                              'current_manifest_frame_index': record['source_index'],
                                              'source_frame_tokens': source['source_frame_tokens'],
                                              'source_lidar_timestamps_us': source['source_lidar_timestamps_us'],
                                              'contains_future_frames': any(timestamp > int(scan['timestamp']) for timestamp in source['source_lidar_timestamps_us']),
                                              'origin': source['source_origin'].tolist(),
                                              'resolution_m': source['source_resolution'],
                                              'metadata': source['flat'].get('metadata', {})},
                         'cameras': cameras, 'paths': paths}
                save_json(frame_dir / 'frame.json', frame)
                index_row = {'sample_token': token, 'scene': scene_name, 'timestamp_us': frame['timestamp_us'],
                             'lidar_sample_data_token': scan['token'], **paths,
                             'label_scope': semantics['label_scope'],
                             'label_source': label_source, 'media_scope': semantics['media_scope'],
                             'source_file': str(source['npz_path']), 'support_count_type': source['support_count_type'],
                             'label_method': semantics['method'],
                             'source_frame_tokens': source['source_frame_tokens'],
                             'source_lidar_timestamps_us': source['source_lidar_timestamps_us'],
                             'temporal_leakage': semantics['temporal_leakage'],
                             'contains_future_frames': frame['source_semantics']['contains_future_frames'],
                             'cameras': {camera['channel']: camera['path'] for camera in cameras}}
                samples.append(index_row)
                scene_samples.append(index_row)
                state['processed_frames'] += 1
                print(f'BEV_DATASET_FRAME {token}', flush=True)
            scene_summary = {'name': scene_name, 'frames': len(scene_samples), 'dataset_frames': source['dataset_frames'],
                             'complete_scene': len(scene_samples) == source['dataset_frames'],
                             'source_complete_scene': source['metadata'].get('complete_scene'),
                             'source_available_frames': source['metadata'].get('available_frames'),
                             'source_dataset_scene_frames': source['metadata'].get('dataset_scene_frames'),
                             'source_manifest': str(source['manifest_path']), 'source_metadata': source['metadata'],
                             'label_method': semantics['method'],
                             'label_scope': semantics['label_scope'],
                             'label_source': label_source, 'media_scope': semantics['media_scope'],
                             'source_file': str(source['npz_path']), 'support_count_type': source['support_count_type'],
                             'source_frame_tokens': source['source_frame_tokens'],
                             'source_lidar_timestamps_us': source['source_lidar_timestamps_us'],
                             'temporal_leakage': semantics['temporal_leakage'],
                             'scene_to_global': source['scene_to_global'].tolist(), 'samples': scene_samples}
            scene_dir = output / 'scenes' / scene_name
            scene_dir.mkdir(parents=True)
            save_json(scene_dir / 'scene.json', scene_summary)
            state['scenes'].append({key: scene_summary[key] for key in ('name', 'frames', 'dataset_frames', 'complete_scene', 'source_complete_scene')})
        index_dir = output / version
        index_dir.mkdir()
        (index_dir / 'samples.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in samples), encoding='utf-8')
        summary = {'format': 'nuscenes-surface-bev', 'format_version': 1, 'version': version,
                   'label_source': label_source, 'label_method': semantics['method'],
                   'label_scope': semantics['label_scope'], 'media_scope': semantics['media_scope'],
                   'frame_count': len(samples), 'scene_count': len(prepared), 'scenes': state['scenes'],
                   'sample_index': f'{version}/samples.jsonl', 'classes': 'classes.json', 'export_config': 'export_config.json',
                   'grid': grid, 'semantics': semantics, 'media': 'relative symbolic links to original dataset files',
                   'media_count': len(links), 'split_assignment': None}
        save_json(output / 'dataset.json', summary)
        report = json.dumps(summary, ensure_ascii=False, indent=2)
        (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>BEV dataset / BEV 数据集</title>'
            '<h1>Surface BEV dataset</h1><p><a href="#zh">中文版在下方 / Chinese below</a></p>'
            '<p>Selected scene-wide fused surface labels flattened to global Z=0; current-frame media via relative symlinks. '
            'Labels can contain future-frame evidence. No automatic split assignment.</p>'
            '<h2 id="zh">路面 BEV 数据集</h2><p>标签使用所选补全前或补全后的全场景融合路面，并铺平到全局 Z=0，可能包含未来帧证据；'
            '媒体仅使用当前帧，通过相对符号链接引用，不自动划分训练集。</p><pre>'
            + escape(report) + '</pre>', encoding='utf-8')
        state.update(status='completed', frame_count=len(samples), scene_count=len(prepared), media_count=len(links),
                     sample_index=summary['sample_index'])
        save_json(output / 'export_config.json', state)
    except BaseException as error:
        # Failed exports are intentionally retained for inspection; never remove originals.
        state.update(status='failed', error=f'{type(error).__name__}: {error}')
        for key in ('resolution', 'roi_size'):
            value = state[key]
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                state[key] = repr(value)
        save_json(output / 'export_config.json', state)
        raise
    return state


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input-dir', type=Path, required=True, help='Saved scene run root or a scene manifest / 场景导出根目录或单场景清单')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--dataset-dir', type=Path, default=ROOT / 'datasets/nuscenes')
    p.add_argument('--version', choices=('v1.0-mini', 'v1.0-trainval', 'v1.0-test'), default='v1.0-mini')
    p.add_argument('--scenes', nargs='+')
    p.add_argument('--resolution', type=float, default=.2)
    p.add_argument('--roi-size', type=float, default=100.)
    p.add_argument('--label-source', choices=('occupancy_flat_fused', 'elevation_fill_flat_fused'),
                   default='occupancy_flat_fused',
                   help='Scene-fused labels before or after densification / 选择补全前或补全后的全场景融合标签')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    ensure_environment()
    output = args.output_dir or ROOT / 'output/bev_dataset' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    summary = export_bev_dataset(args.input_dir, output, args.dataset_dir, args.version, args.scenes,
                                 args.resolution, args.roi_size, label_source=args.label_source)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
