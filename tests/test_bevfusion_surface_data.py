"""Meaningful geometry/split checks using unittest only. 中文：几何与划分测试。"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bevfusion_surface_data import SURFACE_CLASSES, load_native_target, load_split_rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def rigid(yaw=0, pitch=0, roll=0, translation=(0, 0, 0)):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    matrix = np.eye(4)
    matrix[:3, :3] = (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
                       @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
                       @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
    matrix[:3, 3] = translation
    return matrix


class SurfaceDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'export'
        self.root.mkdir()
        self.taxonomy = [{'id': 0, 'name': 'unassigned'}] + [
            {'id': i, 'name': name} for i, name in enumerate(SURFACE_CLASSES, 1)]
        write_json(self.root / 'classes.json', self.taxonomy)
        write_json(self.root / 'dataset.json', {'classes': 'classes.json'})

    def frame(self, source, valid=None, grid=None, lidar=None, token='a', scene='scene-0001'):
        path = self.root / 'frames' / token
        path.mkdir(parents=True, exist_ok=True)
        np.savez(path / 'labels.npz', labels=source, valid_mask=(source > 0 if valid is None else valid))
        h, w = source.shape
        frame = {'sample_token': token, 'scene': scene, 'shape': [h, w],
                 'resolution_m': .5, 'column_axis': '+x', 'row_axis': '-y',
                 'bounds': {'x_min': -w / 4, 'x_max': w / 4,
                            'y_min': -h / 4, 'y_max': h / 4},
                 'grid_to_global': (np.eye(4) if grid is None else grid).tolist(),
                 'lidar_to_global': (np.eye(4) if lidar is None else lidar).tolist()}
        write_json(path / 'frame.json', frame)
        return {'sample_token': token, 'scene': scene, 'frame': f'frames/{token}/frame.json',
                'labels': f'frames/{token}/labels.npz'}

    def test_identity_asymmetric_orientation_and_unknown(self):
        source = np.zeros((200, 200), dtype=np.uint8)
        source[17, 43] = 1
        source[88, 129] = 2
        source[143, 22] = 3
        source[176, 185] = 4
        valid = source > 0
        valid[88, 129] = False
        row = self.frame(source, valid)
        before = (self.root / row['labels']).read_bytes()
        result = load_native_target(self.root, row)
        expected = source[::-1, :].T.copy()
        expected[129, 111] = 0
        np.testing.assert_array_equal(result['labels'], expected)
        np.testing.assert_array_equal(result['valid'], expected > 0)
        self.assertEqual(result['labels'][43, 182], 1)
        self.assertEqual(result['labels'][22, 56], 3)
        self.assertEqual(result['labels'][185, 23], 4)
        self.assertEqual(result['target'].shape, (4, 200, 200))
        self.assertEqual(result['target'].dtype, np.float32)
        self.assertEqual(result['valid'].dtype, np.bool_)
        self.assertEqual(result['labels'].dtype, np.uint8)
        np.testing.assert_array_equal(result['target'].sum(0), result['valid'])
        self.assertEqual(before, (self.root / row['labels']).read_bytes())

    def test_matches_existing_native_to_export_resampler(self):
        import torch
        from infer_bevfusion_default import resample_to_export
        rr, cc = np.indices((200, 200))
        source = ((rr // 9 + 2 * (cc // 17)) % 4 + 1).astype(np.uint8)
        # A quarter turn and integer-cell translation align both cell grids.
        row = self.frame(source, lidar=rigid(yaw=np.pi / 2, translation=(1, -2, 1.8)))
        native = load_native_target(self.root, row)
        frame = json.loads((self.root / row['frame']).read_text(encoding='utf-8'))
        restored, inside = resample_to_export(torch.from_numpy(native['target'])[None], frame)
        expected = (source[None] == np.arange(1, 5)[:, None, None]).astype(np.float32)
        # The public display resampler is bilinear; aligned centres match up to float noise.
        np.testing.assert_allclose(restored[:, inside], expected[:, inside], atol=2e-5)
        self.assertGreater(inside.sum(), 35000)

    def test_full_yaw_translation_and_tilted_plane(self):
        rr, cc = np.indices((220, 240))
        source = ((rr // 7 + 2 * (cc // 11)) % 4 + 1).astype(np.uint8)
        source[(rr + cc) % 19 == 0] = 0
        mask = (rr % 13 != 0) & (source > 0)
        grid = rigid(yaw=.4, translation=(13, -8, 0))
        lidar = rigid(yaw=-.5, pitch=.32, roll=-.18, translation=(15, -4, 3))
        row = self.frame(source, mask, grid, lidar)
        result = load_native_target(self.root, row)
        # Independent construction: solve GLOBAL XY from inverse-LiDAR XY,
        # with global Z fixed at zero; do not reuse forward z-intersection.
        coords = np.arange(200) * .5 - 49.75
        native_x, native_y = np.meshgrid(coords, coords, indexing='ij')
        global_to_lidar = np.linalg.inv(lidar)
        xy = np.linalg.solve(global_to_lidar[:2, :2],
                             np.stack([native_x, native_y]).reshape(2, -1)
                             - global_to_lidar[:2, 3, None])
        global_points = np.vstack([xy, np.zeros((1, xy.shape[1])), np.ones((1, xy.shape[1]))])
        local = np.linalg.inv(grid) @ global_points
        c = np.floor((local[0] + 60) / .5).astype(int)
        r = np.floor((55 - local[1]) / .5).astype(int)
        inside = (c >= 0) & (c < 240) & (r >= 0) & (r < 220)
        expected = np.zeros(40000, dtype=np.uint8)
        indices = np.flatnonzero(inside)
        good = mask[r[inside], c[inside]] & (source[r[inside], c[inside]] > 0)
        expected[indices[good]] = source[r[inside][good], c[inside][good]]
        expected = expected.reshape(200, 200)
        np.testing.assert_array_equal(result['labels'], expected)
        np.testing.assert_array_equal(result['valid'], expected > 0)
        self.assertGreater(np.count_nonzero(expected), 1000)
        self.assertGreater(np.count_nonzero(~inside), 1000)
        # Confirm fixture would expose the common incorrect LiDAR z=0 shortcut.
        naive = np.linalg.inv(grid) @ lidar @ np.vstack([
            native_x.ravel(), native_y.ravel(), np.zeros(40000), np.ones(40000)])
        self.assertGreater(np.max(np.abs(naive[:2] - local[:2])), 1)

    def test_valid_zero_and_out_of_bounds_are_unknown(self):
        source = np.ones((4, 8), dtype=np.uint8)
        source[1, 2] = 0
        mask = np.ones_like(source, dtype=bool)
        mask[2, 5] = False
        row = self.frame(source, mask)
        result = load_native_target(self.root, row)
        self.assertEqual(result['valid'].sum(), 30)
        self.assertFalse(result['valid'][0, 0])
        self.assertTrue((result['labels'][~result['valid']] == 0).all())
        self.assertTrue((result['target'][:, ~result['valid']] == 0).all())
        far = self.frame(source, mask, lidar=rigid(translation=(1000, 0, 0)), token='far')
        self.assertFalse(load_native_target(self.root, far)['valid'].any())

    def test_taxonomy_is_read_and_remapped_by_name(self):
        self.taxonomy[1]['id'], self.taxonomy[4]['id'] = 17, 6
        write_json(self.root / 'classes.json', self.taxonomy)
        source = np.full((200, 200), 17, dtype=np.uint8)
        source[5, 7] = 6
        row = self.frame(source)
        result = load_native_target(self.root, row)
        self.assertEqual(result['labels'][7, 194], 4)
        self.assertEqual(result['labels'][0, 0], 1)
        self.taxonomy[1]['name'] = 'wrong_sidewalk'
        write_json(self.root / 'classes.json', self.taxonomy)
        with self.assertRaisesRegex(ValueError, 'Taxonomy'):
            load_native_target(self.root, row)

    def make_split(self):
        rows = [self.frame(np.ones((4, 4), dtype=np.uint8), token='a', scene='scene-0001'),
                self.frame(np.ones((4, 4), dtype=np.uint8), token='b', scene='scene-0701')]
        dataset = {'classes': 'classes.json', 'sample_index': 'samples.jsonl', 'frame_count': 2,
                   'scene_count': 2, 'scenes': [{'name': row['scene'], 'frames': 1} for row in rows]}
        write_json(self.root / 'dataset.json', dataset)
        (self.root / 'samples.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n', encoding='utf-8')
        scenes = [f'scene-{i:04d}' for i in range(1, 1001)]
        lists = {'train_detect': scenes[:350], 'train_track': scenes[350:700],
                 'val': scenes[700:850], 'test': scenes[850:],
                 'mini_train': scenes[:8], 'mini_val': scenes[700:702]}
        # Executing this file would fail; AST extraction must ignore this code.
        raw = ('raise RuntimeError("Downloaded Python must never execute")\n' +
               '\n'.join(f'{name} = {values!r}' for name, values in lists.items())).encode()
        audit_dir = Path(self.temp.name) / 'audit'
        audit_dir.mkdir()
        (audit_dir / 'official_splits_source.py.txt').write_bytes(raw)
        for name, token in [('train', 'a'), ('val', 'b')]:
            (audit_dir / f'{name}_sample_tokens.txt').write_text(token + '\n', encoding='utf-8')
        counts = {name: {'scenes': [], 'scene_count': 0, 'frame_count': 0}
                  for name in ('train', 'val', 'test', 'unlisted')}
        for name, row in zip(('train', 'val'), rows):
            counts[name] = {'scenes': [row['scene']], 'scene_count': 1, 'frame_count': 1}
        audit = {'export_root': str(self.root), 'source_sha256': hashlib.sha256(raw).hexdigest(),
                 'source_executed': False, 'official_sizes': {'train': 700, 'val': 150,
                 'test': 150, 'mini_train': 8, 'mini_val': 2}, 'export_split_counts': counts}
        audit_path = audit_dir / 'split_audit.json'
        write_json(audit_path, audit)
        return rows, audit, audit_path

    def test_split_complete_disjoint_and_source_not_executed(self):
        rows, audit, path = self.make_split()
        result = load_split_rows(self.root, path)
        self.assertEqual(result, {'train': [rows[0]], 'val': [rows[1]]})
        self.assertFalse({r['sample_token'] for r in result['train']} &
                         {r['sample_token'] for r in result['val']})
        for bad in ('a\n', 'b\nb\n', ''):
            with self.subTest(token_manifest=bad):
                (path.parent / 'val_sample_tokens.txt').write_text(bad, encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_split_rows(self.root, path)

    def test_split_rejects_wrong_root_scene_counts_and_hash(self):
        rows, audit, path = self.make_split()
        for field, value in [('export_root', str(self.root / 'other')),
                             ('source_sha256', '0' * 64)]:
            with self.subTest(field=field):
                bad = dict(audit, **{field: value})
                write_json(path, bad)
                with self.assertRaises(ValueError):
                    load_split_rows(self.root, path)
        write_json(path, audit)
        audit['export_split_counts']['val']['scenes'] = [rows[0]['scene']]
        write_json(path, audit)
        with self.assertRaisesRegex(ValueError, 'membership'):
            load_split_rows(self.root, path)

    def test_split_rejects_duplicate_index_and_frame_identity(self):
        rows, audit, path = self.make_split()
        altered = [rows[0], dict(rows[1], sample_token=rows[0]['sample_token'])]
        (self.root / 'samples.jsonl').write_text('\n'.join(map(json.dumps, altered)), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            load_split_rows(self.root, path)
        (self.root / 'samples.jsonl').write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
        frame_path = self.root / rows[1]['frame']
        frame = json.loads(frame_path.read_text(encoding='utf-8'))
        frame['scene'] = rows[0]['scene']
        write_json(frame_path, frame)
        with self.assertRaisesRegex(ValueError, 'identity'):
            load_split_rows(self.root, path)


if __name__ == '__main__':
    unittest.main()
