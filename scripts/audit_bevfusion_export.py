"""Read-only BEV export audit. Chinese usage: see the bilingual training plan.
Only reads exports/source metadata; writes a report only with --output.
"""
import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--runtime', action='store_true')
    args = parser.parse_args()
    root = args.export_root.resolve(strict=True)
    dataset = json.loads((root / 'dataset.json').read_text(encoding='utf-8'))
    classes = json.loads((root / dataset['classes']).read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (root / dataset['sample_index']).read_text(encoding='utf-8').splitlines() if line.strip()]
    ids = {int(item['id']) for item in classes}
    scene_frames = Counter()
    class_cells = Counter()
    shapes = Counter()
    source_resolutions = Counter()
    valid_ratios = []
    issues = []
    missing_media = []
    tokens = set()
    future_count = 0
    first_npz = None
    first_frame = None
    for row in rows:
        token = row['sample_token']
        if token in tokens:
            issues.append({'token': token, 'issue': 'duplicate sample token'})
        tokens.add(token)
        scene_frames[row['scene']] += 1
        frame = json.loads((root / row['frame']).read_text(encoding='utf-8'))
        future_count += bool(frame['source_semantics'].get('contains_future_frames'))
        source_resolutions[str(frame['source_semantics'].get('resolution_m'))] += 1
        with np.load(root / row['labels'], allow_pickle=False) as arrays:
            labels = arrays['labels']
            valid = arrays['valid_mask']
            if first_npz is None:
                first_npz = {key: {'shape': list(arrays[key].shape), 'dtype': str(arrays[key].dtype)} for key in arrays.files}
                relative = np.linalg.inv(np.array(frame['grid_to_global'])) @ np.array(frame['lidar_to_global'])
                first_frame = {'sample_token': token, 'column_axis': frame['column_axis'], 'row_axis': frame['row_axis'],
                               'lidar_to_grid': relative.tolist()}
            shapes[str(tuple(labels.shape))] += 1
            if labels.shape != valid.shape or list(labels.shape) != frame['shape']:
                issues.append({'token': token, 'issue': 'shape mismatch'})
            if not np.array_equal(valid, labels > 0):
                issues.append({'token': token, 'issue': 'valid mask differs from labels > 0'})
            values, counts = np.unique(labels, return_counts=True)
            class_cells.update({int(key): int(value) for key, value in zip(values, counts)})
            if not set(map(int, values)).issubset(ids):
                issues.append({'token': token, 'issue': 'unknown class IDs'})
            valid_ratios.append(float(valid.mean()))
        if len(frame['cameras']) != 6:
            issues.append({'token': token, 'issue': 'camera count is not six'})
        media = [row['lidar']] + [cam['path'] for cam in frame['cameras']]
        for relative_path in media:
            if not (root / relative_path).is_file():
                missing_media.append(relative_path)
    runtime = {'python': sys.version, 'executable': sys.executable}
    if args.runtime:
        for module in ['torch', 'mmcv', 'mmdet', 'torchpack', 'mpi4py', 'nuscenes', 'spconv']:
            runtime[module + '_installed'] = importlib.util.find_spec(module) is not None
        if runtime['torch_installed']:
            import torch
            runtime.update(torch_version=torch.__version__, cuda_build=torch.version.cuda,
                           cuda_available=torch.cuda.is_available())
            if torch.cuda.is_available():
                runtime.update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                               compiled_architectures=torch.cuda.get_arch_list())
                try:
                    x = torch.ones((8, 8), device='cuda')
                    runtime['cuda_tensor_test'] = float((x @ x).sum().item())
                except Exception as exc:
                    runtime['cuda_tensor_error'] = str(exc)
    official = {'status': 'nuscenes devkit not installed'}
    if importlib.util.find_spec('nuscenes'):
        try:
            from nuscenes.utils.splits import create_splits_scenes
            splits = create_splits_scenes()
            official = {name: sorted(set(scene_frames) & set(splits[name])) for name in ['train', 'val', 'test']}
            official['frame_counts'] = {name: sum(scene_frames[s] for s in official[name]) for name in ['train', 'val', 'test']}
        except Exception as exc:
            official = {'error': str(exc)}
    report = {'export_root': str(root), 'format': dataset['format'], 'version': dataset['version'],
              'declared_frames': dataset['frame_count'], 'audited_frames': len(rows), 'scenes': dict(sorted(scene_frames.items())),
              'classes': classes, 'grid': dataset['grid'], 'npz_schema_first_sample': first_npz,
              'class_cell_counts': dict(sorted(class_cells.items())),
              'valid_ratio': {'min': min(valid_ratios), 'mean': float(np.mean(valid_ratios)), 'max': max(valid_ratios)},
              'shapes': dict(shapes), 'source_resolution_frame_counts': dict(source_resolutions),
              'frames_with_future_label_evidence': future_count,
              'missing_media_count': len(missing_media), 'missing_media_examples': missing_media[:10],
              'label_issues': issues, 'first_frame_geometry': first_frame, 'official_scene_intersection': official,
              'runtime': runtime,
              'limitations': ['Masked semantic supervision only: unknown is not negative.',
                              'Runtime tensor test does not validate BEVFusion CUDA extensions.',
                              'No training or code changes are performed by this audit.']}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        if args.output.exists():
            raise FileExistsError('Report exists; choose a new --output path')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)
    return int(bool(issues or missing_media or len(rows) != dataset['frame_count']))


if __name__ == '__main__':
    raise SystemExit(main())
