"""Read-only surface supervision in BEVFusion's native [class, X, Y] grid.

Native X/Y centres increase from -49.75 to 49.75 metres (0.5 m cells).
Unknown cells must be masked in the loss; their four target channels are zero.
中文：只读四类监督；原生轴顺序为类别、递增X、递增Y，未知区域须屏蔽损失。
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

SURFACE_CLASSES = ('sidewalk', 'road', 'vegetation', 'crosswalk')


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _inside(root, relative):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes export_root: {relative}')
    return path


def _root_key(value):
    # Audit paths were written in WSL; permit their equivalent Windows mount.
    text = str(value).replace('\\', '/').rstrip('/')
    match = re.match(r'^([A-Za-z]):/(.*)$', text)
    if match:
        text = '/mnt/' + match[1].lower() + '/' + match[2]
    return text


def _taxonomy(root, dataset):
    entries = _json(_inside(root, dataset.get('classes', 'classes.json')))
    if not isinstance(entries, list):
        raise ValueError('classes.json must contain a list of ID/name records')
    names, ids = {}, set()
    for entry in entries:
        class_id, name = entry['id'], entry['name']
        if (type(class_id) is not int or not 0 <= class_id <= 255
                or not isinstance(name, str) or name in names or class_id in ids):
            raise ValueError('Invalid or duplicate taxonomy name/ID')
        names[name] = class_id
        ids.add(class_id)
    if not any(names.get(name) == 0 for name in ('unassigned', 'unknown')):
        raise ValueError('Taxonomy must declare unassigned/unknown at ID 0')
    if any(name not in names or names[name] == 0 for name in SURFACE_CLASSES):
        raise ValueError(f'Taxonomy must declare {SURFACE_CLASSES} with nonzero IDs')
    if len(entries) != 5:
        raise ValueError('Expected unknown and exactly four surface classes')
    return tuple(names[name] for name in SURFACE_CLASSES)


def _official_scenes(audit_path, audit):
    raw = (audit_path.parent / 'official_splits_source.py.txt').read_bytes()
    if hashlib.sha256(raw).hexdigest() != audit['source_sha256']:
        raise ValueError('Official split source SHA256 does not match audit')
    if audit.get('source_executed') is not False:
        raise ValueError('Expected an audit produced without executing split source')
    lists = {}
    wanted = {'train_detect', 'train_track', 'val', 'test', 'mini_train', 'mini_val'}
    # Deliberately never import, eval, or exec the downloaded Python.
    for node in ast.parse(raw.decode('utf-8')).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    if target.id in lists:
                        raise ValueError(f'Duplicate official assignment: {target.id}')
                    values = ast.literal_eval(node.value)
                    if (any(not isinstance(s, str) or not re.fullmatch(r'scene-\d{4}', s)
                            for s in values) or len(values) != len(set(values))):
                        raise ValueError('Invalid or duplicate official scenes')
                    lists[target.id] = values
    if not wanted.issubset(lists):
        raise ValueError('Official split source is missing scene lists')
    lists['train'] = sorted(set(lists['train_detect']) | set(lists['train_track']))
    for name, expected in (('train', 700), ('val', 150), ('test', 150),
                           ('mini_train', 8), ('mini_val', 2)):
        if len(lists[name]) != expected or audit['official_sizes'].get(name) != expected:
            raise ValueError(f'Official split size mismatch: {name}')
    sets = {name: set(lists[name]) for name in ('train', 'val', 'test')}
    if any(sets[a] & sets[b] for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))):
        raise ValueError('Official train/val/test scenes overlap')
    return sets


def load_split_rows(export_root, split_audit_path):
    """Return original index rows grouped by audited official train/val scenes.

    Requires the audit's sibling official_splits_source.py.txt and train/val
    token manifests. Checks root identity, source hash, scene/frame counts,
    complete unique sample tokens, and frame metadata identity. No downloads.
    中文：验证官方场景、根目录及完整互斥token清单，只读本地文件。
    """
    root = Path(export_root).resolve(strict=True)
    audit_path = Path(split_audit_path).resolve(strict=True)
    audit, dataset = _json(audit_path), _json(root / 'dataset.json')
    if _root_key(audit['export_root']) != _root_key(root):
        raise ValueError('Audit export_root does not match requested export_root')
    _taxonomy(root, dataset)
    official = _official_scenes(audit_path, audit)
    rows = [json.loads(line) for line in _inside(root, dataset['sample_index'])
            .read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows) != dataset['frame_count']:
        raise ValueError('Dataset frame_count does not match sample index')
    counts = Counter(row['scene'] for row in rows)
    declared = {scene['name']: scene['frames'] for scene in dataset['scenes']}
    if (len(declared) != len(dataset['scenes']) or dict(counts) != declared
            or len(counts) != dataset['scene_count']):
        raise ValueError('Dataset scene counts do not match sample index')
    groups = {name: [] for name in ('train', 'val', 'test', 'unlisted')}
    seen = set()
    for row in rows:
        token = row['sample_token']
        if not isinstance(token, str) or not token or token in seen:
            raise ValueError(f'Duplicate or invalid sample token: {token}')
        seen.add(token)
        frame = _json(_inside(root, row['frame']))
        if frame['sample_token'] != token or frame['scene'] != row['scene']:
            raise ValueError(f'Frame identity differs from index: {token}')
        _inside(root, row['labels'])
        split = next((name for name, scenes in official.items() if row['scene'] in scenes), 'unlisted')
        groups[split].append(row)
    for name, group in groups.items():
        scenes = {row['scene'] for row in group}
        expected = audit['export_split_counts'][name]
        if (len(expected['scenes']) != len(set(expected['scenes']))
                or scenes != set(expected['scenes']) or len(scenes) != expected['scene_count']
                or len(group) != expected['frame_count']):
            raise ValueError(f'Audit scene/frame membership mismatch: {name}')
    if groups['test'] or groups['unlisted']:
        raise ValueError('Export includes test or unlisted scenes; train/val would omit rows')
    token_sets = {}
    for name in ('train', 'val'):
        tokens = (audit_path.parent / f'{name}_sample_tokens.txt').read_text(encoding='utf-8').splitlines()
        if any(not token.strip() or token != token.strip() for token in tokens):
            raise ValueError(f'Invalid token manifest: {name}')
        token_sets[name] = set(tokens)
        if len(tokens) != len(token_sets[name]):
            raise ValueError(f'Duplicate token in manifest: {name}')
        if token_sets[name] != {row['sample_token'] for row in groups[name]}:
            raise ValueError(f'Incomplete or incorrect token manifest: {name}')
    if token_sets['train'] & token_sets['val']:
        raise ValueError('Train/val sample tokens overlap')
    return {name: groups[name] for name in ('train', 'val')}


def _transform(value, name):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])):
        raise ValueError(f'Invalid homogeneous transform: {name}')
    if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6) \
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6):
        raise ValueError(f'Expected rigid transform: {name}')
    return matrix


def load_native_target(export_root, row):
    """Inverse-sample source cells onto native LiDAR XY, at global Z=0.

    Returns target float32[4,200,200], valid bool[200,200], labels
    uint8[200,200] (0 unknown, 1..4 in SURFACE_CLASSES order), and geometry.
    Array row is increasing native X; column is increasing native Y.
    中文：完整刚体变换及全局Z=0平面求交，最近邻单元采样；无效即未知。
    """
    root = Path(export_root).resolve(strict=True)
    source_ids = _taxonomy(root, _json(root / 'dataset.json'))
    frame = _json(_inside(root, row['frame']))
    if frame['sample_token'] != row['sample_token'] or frame['scene'] != row['scene']:
        raise ValueError('Frame identity differs from index')
    with np.load(_inside(root, row['labels']), allow_pickle=False) as arrays:
        source = arrays['labels']
        source_valid = arrays['valid_mask']
    if (source.ndim != 2 or source.shape != source_valid.shape
            or list(source.shape) != frame['shape'] or source.dtype.kind not in 'iu'
            or source_valid.dtype != np.bool_):
        raise ValueError('Invalid source labels/valid_mask shape or dtype')
    if not np.isin(source, (0,) + source_ids).all():
        raise ValueError('Source labels contain IDs absent from classes.json')
    if frame['column_axis'] != '+x' or frame['row_axis'] != '-y':
        raise ValueError('Expected source columns +x and rows -y')
    resolution = float(frame['resolution_m'])
    bounds = frame['bounds']
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError('Invalid source resolution')
    extent = np.asarray([bounds[k] for k in ('x_min', 'x_max', 'y_min', 'y_max')], dtype=float)
    if (not np.isfinite(extent).all() or not np.allclose(
            [extent[1] - extent[0], extent[3] - extent[2]],
            [source.shape[1] * resolution, source.shape[0] * resolution])):
        raise ValueError('Source bounds/shape/resolution disagree')
    grid_to_global = _transform(frame['grid_to_global'], 'grid_to_global')
    lidar_to_global = _transform(frame['lidar_to_global'], 'lidar_to_global')
    if not np.allclose(grid_to_global[2], [0, 0, 1, 0], atol=1e-8):
        raise ValueError('Source grid must describe the horizontal global Z=0 plane')
    if abs(lidar_to_global[2, 2]) < 1e-8:
        raise ValueError('Native LiDAR z lines are parallel to global Z=0')
    centres = np.arange(200, dtype=np.float64) * 0.5 - 49.75
    x, y = np.meshgrid(centres, centres, indexing='ij')
    z = -(lidar_to_global[2, 0] * x + lidar_to_global[2, 1] * y
          + lidar_to_global[2, 3]) / lidar_to_global[2, 2]
    native = np.stack((x, y, z, np.ones_like(x)), axis=0).reshape(4, -1)
    local = (np.linalg.inv(grid_to_global) @ lidar_to_global @ native).reshape(4, 200, 200)
    # Cells are nearest to their centres; floor gives half-open pixel support.
    cols = np.floor((local[0] - extent[0]) / resolution).astype(np.int64)
    rows = np.floor((extent[3] - local[1]) / resolution).astype(np.int64)
    inside = (cols >= 0) & (cols < source.shape[1]) & (rows >= 0) & (rows < source.shape[0])
    labels = np.zeros((200, 200), dtype=np.uint8)
    sampled = np.zeros((200, 200), dtype=source.dtype)
    valid = np.zeros((200, 200), dtype=np.bool_)
    sampled[inside] = source[rows[inside], cols[inside]]
    valid[inside] = source_valid[rows[inside], cols[inside]] & (sampled[inside] != 0)
    for class_id, source_id in enumerate(source_ids, start=1):
        labels[valid & (sampled == source_id)] = class_id
    target = (labels[None] == np.arange(1, 5)[:, None, None]).astype(np.float32)
    return {'target': target, 'valid': valid, 'labels': labels,
            'geometry': {'axis_order': ['class', 'increasing_x', 'increasing_y'],
                         'bounds_m': [-50.0, 50.0, -50.0, 50.0], 'resolution_m': 0.5,
                         'global_plane_z': 0.0, 'source_class_ids': list(source_ids),
                         'grid_to_global': grid_to_global, 'lidar_to_global': lidar_to_global}}
