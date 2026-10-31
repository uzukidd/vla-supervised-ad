"""Synthetic saved-scene BEV export contracts / 合成场景 BEV 导出契约测试。"""
from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tasks.flat_ground.python.geometry import ego_yaw_frame, pose_matrix
from tasks.flat_ground.python.project_semantics import CAMERAS
from tasks.nuscenes_sam3.python.bev_dataset import export_bev_dataset, parser, main


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pose(token, translation, yaw=0.):
    return {'token': token, 'translation': translation,
            'rotation': [float(np.cos(yaw / 2)), 0., 0., float(np.sin(yaw / 2))]}


def synthetic(root, version='v1.0-mini'):
    """Use actual CameraFrames tables and files, with no inference mocks."""
    dataset, source = root / 'nuscenes', root / 'saved'
    tables = {name: [] for name in ('scene', 'sample', 'sample_data', 'sensor', 'calibrated_sensor', 'ego_pose')}
    tables['sensor'].append({'token': 'lidar-sensor', 'channel': 'LIDAR_TOP', 'modality': 'lidar'})
    lidar_cal = pose('lidar-cal', [0.2, 0.3, 1.2])
    lidar_cal['sensor_token'] = 'lidar-sensor'
    tables['calibrated_sensor'].append(lidar_cal)
    for index, channel in enumerate(CAMERAS):
        tables['sensor'].append({'token': channel, 'channel': channel, 'modality': 'camera'})
        cal = pose(f'cal-{channel}', [index + .25, .5, 1.5], index * .1)
        cal.update(sensor_token=channel, camera_intrinsic=[[20. + index, 0., 2.], [0., 30. + index, 1.], [0., 0., 1.]])
        tables['calibrated_sensor'].append(cal)
    classes = [{'id': 0, 'name': 'unassigned', 'color': [100, 100, 100]},
               {'id': 1, 'name': 'vehicle', 'color': [200, 0, 0]},
               {'id': 3, 'name': 'road', 'color': [0, 200, 0]},
               {'id': 7, 'name': 'sidewalk', 'color': [0, 0, 200]}]
    for scene_index, scene_name in enumerate(('scene-0001', 'scene-0002')):
        scene_token = f'scene-token-{scene_index}'
        tables['scene'].append({'token': scene_token, 'name': scene_name})
        frames, arrays = [], {}
        # Scene reference differs from every frame ego. Global Z=0 remains exact.
        scene_frame = ego_yaw_frame(pose('scene-origin', [10., 20., 9.], np.pi / 2), 0.)
        for frame_index in range(2):
            token = f'sample-{scene_index}-{frame_index}'
            timestamp = 1000 + scene_index * 100 + frame_index * 20
            sample = {'token': token, 'scene_token': scene_token, 'timestamp': timestamp}
            tables['sample'].append(sample)
            # Grid target is centred on this LiDAR pose, never camera pose or scene origin.
            ego = pose(f'ego-{token}', [10. + frame_index, 20., 4.], np.pi / 2 + frame_index * np.pi / 2)
            tables['ego_pose'].append(ego)
            lidar_token = f'lidar-{scene_index}-{frame_index}'
            filename = f'samples/LIDAR_TOP/{lidar_token}.bin'
            (dataset / filename).parent.mkdir(parents=True, exist_ok=True)
            (dataset / filename).write_bytes(b'original-lidar-' + lidar_token.encode())
            scan = {'token': lidar_token, 'sample_token': token, 'is_key_frame': True, 'timestamp': timestamp + 2,
                    'calibrated_sensor_token': 'lidar-cal', 'ego_pose_token': ego['token'], 'filename': filename}
            tables['sample_data'].append(scan)
            for index, channel in enumerate(CAMERAS):
                camera_token = f'camera-{scene_index}-{frame_index}-{index}'
                camera_ego = pose(f'ego-{camera_token}', [12. + index, 19., 5.], .1 * index)
                tables['ego_pose'].append(camera_ego)
                filename = f'samples/{channel}/{camera_token}.jpg'
                (dataset / filename).parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (4, 3), (index * 20, 60, 80)).save(dataset / filename)
                tables['sample_data'].append({'token': camera_token, 'sample_token': token, 'is_key_frame': True,
                    'timestamp': timestamp + 10 + index, 'calibrated_sensor_token': f'cal-{channel}',
                    'ego_pose_token': camera_ego['token'], 'filename': filename, 'width': 4, 'height': 3})
            frames.append({'sample_token': token, 'timestamp_us': timestamp, 'lidar_token': lidar_token})
            # Origin and source resolution are deliberately nondefault; keys include negatives.
            # At frame0 target centres (-.5,+.5), (+.5,+.5), (-.5,-.5), (+.5,-.5)
            # map to source keys (-2,0), (0,0), (-2,-2), (0,-2).
            arrays[f'frame_{frame_index}_indices'] = np.array([[-2, 0], [0, 0], [-2, -2]] if frame_index == 0 else [[0, -2]], np.int64)
            arrays[f'frame_{frame_index}_class_ids'] = np.array([3, 7, 1] if frame_index == 0 else [7], np.uint8)
            arrays[f'frame_{frame_index}_point_counts'] = np.array([5, 9, 11] if frame_index == 0 else [13], np.uint64)
        # Fused occupancy adds future frame coverage at (0,-2); non-surface class1
        # remains excluded even when it appears in this saved layer.
        arrays['fused_indices'] = np.array([[-2, 0], [0, 0], [-2, -2], [0, -2]], np.int64)
        arrays['fused_class_ids'] = np.array([3, 7, 1, 7], np.uint8)
        arrays['fused_point_counts'] = np.array([5, 9, 11, 13], np.uint64)
        scene_dir = source / scene_name
        scene_dir.mkdir(parents=True)
        np.savez_compressed(scene_dir / 'occupancy_flat.npz', **arrays)
        write_json(scene_dir / 'occupancy_flat.json', {'resolution': .5, 'origin': [.25, .25], 'plane_z_scene': 0.,
            'frames': [{'cell_count': 3, 'point_count': 25}, {'cell_count': 1, 'point_count': 13}],
            'fused': {'cell_count': 4, 'point_count': 38}, 'metadata': {'surface_class_ids': [3, 7], 'source': 'saved fixture'}})
        write_json(scene_dir / 'manifest.json', {'scene': scene_name, 'classes': classes,
            'metadata': {'scene_to_global': scene_frame.tolist(), 'complete_scene': False,
                         'available_frames': 2, 'dataset_scene_frames': 3}, 'frames': frames})
        # An unexported dataset frame makes completeness distinct from source metadata.
        if scene_index == 0:
            tables['sample'].append({'token': 'unexported-sample', 'scene_token': scene_token, 'timestamp': 2000})
    for name, rows in tables.items():
        # Reverse sample_data to ensure lookup uses tokens, not incidental table row order.
        write_json(dataset / version / f'{name}.json', list(reversed(rows)) if name == 'sample_data' else rows)
    write_json(source / 'run_config.json', {'version': version})
    return source, dataset, tables


class BevDatasetTests(unittest.TestCase):
    def test_selection_surface_ids_masks_symlinks_and_real_camera_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dataset, tables = synthetic(root)
            output = root / 'export'
            result = export_bev_dataset(source, output, dataset, scenes=['scene-0001'], resolution=1., roi_size=2.)
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['frame_count'], 2)
            self.assertEqual(result['scene_count'], 1)
            self.assertEqual([row['id'] for row in read_json(output / 'classes.json')], [0, 3, 7])
            self.assertFalse((output / 'scenes/scene-0002').exists())
            with np.load(source / 'scene-0001/occupancy_flat.npz') as source_cells:
                self.assertFalse(np.any(np.all(source_cells['frame_0_indices'] == [0, -2], axis=1)))
                self.assertTrue(np.any(np.all(source_cells['frame_1_indices'] == [0, -2], axis=1)))
            with np.load(output / 'frames/sample-0-0/bev/labels.npz', allow_pickle=False) as labels:
                np.testing.assert_array_equal(labels['labels'], [[3, 7], [0, 7]])
                np.testing.assert_array_equal(labels['support_count'], [[5, 9], [0, 13]])
                self.assertEqual(labels['labels'].dtype, np.uint8)
                for key in ('valid_mask', 'observed_mask'):
                    self.assertEqual(labels[key].dtype, np.bool_)
                    np.testing.assert_array_equal(labels[key], labels['labels'] > 0)
                self.assertEqual(labels['inferred_mask'].dtype, np.bool_)
                self.assertFalse(labels['inferred_mask'].any())
            frame = read_json(output / 'frames/sample-0-0/frame.json')
            self.assertEqual(frame['timestamp_us'], 1002)
            self.assertEqual(frame['sample_timestamp_us'], 1000)
            self.assertEqual(frame['shape'], [2, 2])
            self.assertEqual((frame['column_axis'], frame['row_axis']), ('+x', '-y'))
            self.assertEqual(frame['grid_to_global'][2][3], 0.)
            self.assertEqual(frame['ego_pose']['translation'][2], 4.)
            self.assertIn('not conserved', frame['source_semantics']['support_count'])
            self.assertTrue(frame['source_semantics']['fused_scene_labels_used'])
            self.assertEqual(frame['source_semantics']['label_scope'], 'all_exported_scene_frames')
            self.assertEqual(frame['source_semantics']['method'], 'colored_pointcloud_flattening')
            self.assertEqual(frame['source_semantics']['source_frame_tokens'], ['sample-0-0', 'sample-0-1'])
            self.assertEqual(frame['source_semantics']['source_lidar_timestamps_us'], [1002, 1022])
            self.assertTrue(frame['source_semantics']['contains_future_frames'])
            self.assertIn('future', frame['source_semantics']['temporal_leakage'])
            scans = {row['token']: row for row in tables['sample_data']}
            calibrations = {row['token']: row for row in tables['calibrated_sensor']}
            egos = {row['token']: row for row in tables['ego_pose']}
            scan = scans[frame['lidar_sample_data_token']]
            np.testing.assert_allclose(frame['lidar_to_global'], pose_matrix(egos[scan['ego_pose_token']]) @ pose_matrix(calibrations[scan['calibrated_sensor_token']]))
            self.assertEqual(len(frame['cameras']), 6)
            for camera in frame['cameras']:
                raw = scans[camera['sample_data_token']]
                cal, ego = calibrations[raw['calibrated_sensor_token']], egos[raw['ego_pose_token']]
                self.assertEqual(camera['K'], cal['camera_intrinsic'])
                np.testing.assert_allclose(camera['camera_to_global'], pose_matrix(ego) @ pose_matrix(cal))
                self.assertEqual(camera['timestamp_us'], raw['timestamp'])
                self.assertEqual((camera['width'], camera['height']), (4, 3))
                link = output / camera['path']
                self.assertTrue(link.is_symlink())
                self.assertFalse(os.path.isabs(os.readlink(link)))
                self.assertEqual(link.read_bytes(), (dataset / raw['filename']).read_bytes())
            lidar = output / frame['paths']['lidar']
            self.assertTrue(lidar.is_symlink())
            self.assertFalse(os.path.isabs(os.readlink(lidar)))
            self.assertEqual(lidar.read_bytes(), (dataset / scan['filename']).read_bytes())
            self.assertEqual(len(list((output / 'media').rglob('*.jpg'))), 12)
            self.assertTrue(all(path.is_symlink() for path in (output / 'media').rglob('*') if path.is_file()))
            self.assertEqual(result['media_count'], 14)
            scene = read_json(output / 'scenes/scene-0001/scene.json')
            self.assertEqual((scene['frames'], scene['dataset_frames'], scene['complete_scene']), (2, 3, False))
            self.assertEqual(scene['source_dataset_scene_frames'], 3)
            self.assertFalse(scene['source_complete_scene'])
            index = [json.loads(line) for line in (output / 'v1.0-mini/samples.jsonl').read_text().splitlines()]
            for item in index:
                self.assertEqual(item['label_scope'], 'all_exported_scene_frames')
                self.assertEqual(item['source_frame_tokens'], ['sample-0-0', 'sample-0-1'])
                self.assertIn('future', item['temporal_leakage'])
                self.assertEqual(item['contains_future_frames'], item['sample_token'] == 'sample-0-0')
                for key in ('labels', 'preview', 'frame', 'lidar'):
                    self.assertFalse(Path(item[key]).is_absolute())
                    self.assertTrue((output / item[key]).is_file())
            self.assertIsNone(read_json(output / 'dataset.json')['split_assignment'])
            self.assertIn('路面', (output / 'index.html').read_text())

    def test_translated_rotated_frame_uses_lidar_ego_and_scene_inverse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dataset, _ = synthetic(root)
            scene_dir = source / 'scene-0001'
            # Frame1 has yaw pi and XY offset +1 global x. Source cells below
            # deliberately differ from per-frame arrays, proving fused selection.
            with np.load(scene_dir / 'occupancy_flat.npz') as saved:
                arrays = {key: saved[key] for key in saved.files}
            arrays['fused_indices'] = np.array([[0, -2], [-2, -2], [0, -4], [-2, -4]], np.int64)
            arrays['fused_class_ids'] = np.array([7, 3, 3, 7], np.uint8)
            arrays['fused_point_counts'] = np.array([1, 2, 3, 4], np.uint64)
            np.savez_compressed(scene_dir / 'occupancy_flat.npz', **arrays)
            output = root / 'export'
            export_bev_dataset(scene_dir / 'manifest.json', output, dataset, resolution=1., roi_size=2.)
            # Independently derive target centre global/scene XY from yaw pi and
            # source scene yaw pi/2: (gx,gy) -> (gy-20,10-gx).
            # target rows: global (11.5,19.5),(10.5,19.5); (11.5,20.5),(10.5,20.5)
            # scene keys: (-2,-4),(-2,-2); (0,-4),(0,-2).
            with np.load(output / 'frames/sample-0-1/bev/labels.npz') as saved:
                np.testing.assert_array_equal(saved['labels'], [[7, 3], [3, 7]])
                np.testing.assert_array_equal(saved['support_count'], [[4, 2], [3, 1]])
            frame = read_json(output / 'frames/sample-0-1/frame.json')
            np.testing.assert_allclose(frame['grid_to_global'], ego_yaw_frame(pose('p', [11., 20., 4.], np.pi), 0.), atol=1e-12)

    def test_nearest_cell_support_repeats_without_fill(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dataset, _ = synthetic(root)
            output = root / 'export'
            export_bev_dataset(source, output, dataset, scenes=['scene-0001'], resolution=.25, roi_size=2.)
            with np.load(output / 'frames/sample-0-0/bev/labels.npz') as saved:
                self.assertEqual(saved['labels'].shape, (8, 8))
                self.assertEqual(int((saved['labels'] == 3).sum()), 4)
                self.assertEqual(int((saved['labels'] == 7).sum()), 8)
                self.assertEqual(int(saved['support_count'].sum()), 4 * (5 + 9 + 13))
                self.assertTrue(np.isin(saved['labels'], [0, 3, 7]).all())
                self.assertFalse(saved['inferred_mask'].any())

    def test_all_scenes_trainval_index_and_completeness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dataset, _ = synthetic(root, version='v1.0-trainval')
            output = root / 'export'
            result = export_bev_dataset(source, output, dataset, version='v1.0-trainval', resolution=1., roi_size=2.)
            self.assertEqual((result['scene_count'], result['frame_count']), (2, 4))
            self.assertTrue((output / 'v1.0-trainval/samples.jsonl').is_file())
            self.assertTrue(read_json(output / 'scenes/scene-0002/scene.json')['complete_scene'])
            self.assertFalse(read_json(output / 'scenes/scene-0002/scene.json')['source_complete_scene'])
            self.assertIsNone(read_json(output / 'dataset.json')['split_assignment'])
            self.assertFalse(any('split' in path.name for path in output.iterdir()))

    def test_missing_scene_and_version_fail_before_partial_frame_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dataset, _ = synthetic(root)
            for index, kwargs in enumerate(({'scenes': ['scene-0001', 'scene-9999']}, {'version': 'v1.0-trainval'},
                                             {'scenes': []}, {'scenes': ['scene-0001', 'scene-0001']})):
                output = root / f'failed-{index}'
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    export_bev_dataset(source, output, dataset, resolution=1., roi_size=2., **kwargs)
                state = read_json(output / 'export_config.json')
                self.assertEqual(state['status'], 'failed')
                self.assertEqual(state['processed_frames'], 0)
                self.assertFalse((output / 'frames').exists())
            self.assertEqual(read_json(source / 'run_config.json')['version'], 'v1.0-mini')

    def test_unselected_scene_media_not_required_and_selected_missing_media_fails_early(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dataset, _ = synthetic(root)
            # Deliberately missing media in another scene must not affect selection.
            write_json(dataset / 'v1.0-mini/sample_data.json', [
                {**row, 'filename': 'missing-camera.jpg'} if row['token'] == 'camera-1-0-0' else row
                for row in read_json(dataset / 'v1.0-mini/sample_data.json')])
            export_bev_dataset(source, root / 'selected', dataset, scenes=['scene-0001'], resolution=1., roi_size=2.)
            with self.assertRaises(FileNotFoundError):
                export_bev_dataset(source, root / 'failed', dataset, resolution=1., roi_size=2.)
            self.assertEqual(read_json(root / 'failed/export_config.json')['processed_frames'], 0)
            self.assertFalse((root / 'failed/frames').exists())

    def test_nonempty_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dataset, _ = synthetic(root)
            output = root / 'existing'
            output.mkdir()
            (output / 'export_config.json').write_bytes(b'original')
            with self.assertRaises(FileExistsError):
                export_bev_dataset(source, output, dataset)
            self.assertEqual((output / 'export_config.json').read_bytes(), b'original')
            self.assertEqual(list(output.iterdir()), [output / 'export_config.json'])

    def test_save_failure_records_failed_status_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dataset, _ = synthetic(root)
            original = (source / 'scene-0001/occupancy_flat.npz').read_bytes()
            output = root / 'failed'
            with patch('tasks.nuscenes_sam3.python.bev_dataset.np.savez_compressed', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    export_bev_dataset(source, output, dataset, resolution=1., roi_size=2.)
            self.assertEqual(read_json(output / 'export_config.json')['status'], 'failed')
            self.assertIn('disk full', read_json(output / 'export_config.json')['error'])
            self.assertEqual((source / 'scene-0001/occupancy_flat.npz').read_bytes(), original)
            self.assertTrue((output / 'classes.json').is_file())
            with self.assertRaises(FileExistsError):
                export_bev_dataset(source, output, dataset)

    def test_symlink_failure_is_strict_no_copy_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dataset, _ = synthetic(root)
            output = root / 'failed'
            with patch.object(Path, 'symlink_to', side_effect=OSError('symlinks unavailable')):
                with self.assertRaisesRegex(OSError, 'symlinks unavailable'):
                    export_bev_dataset(source, output, dataset, resolution=1., roi_size=2.)
            self.assertEqual(read_json(output / 'export_config.json')['status'], 'failed')
            self.assertFalse(list((output / 'media').rglob('*.bin')))

            link = root / 'links/media.bin'
            original = root / 'original.bin'
            original.write_bytes(b'once')
            from tasks.nuscenes_sam3.python.bev_dataset import _link
            linked = {}
            _link(original, link, linked, 'token')
            _link(original, link, linked, 'token')
            self.assertEqual(len(linked), 1)
            self.assertTrue(link.is_symlink())
            with self.assertRaisesRegex(ValueError, 'Conflicting media token'):
                _link(original, root / 'links/other.bin', linked, 'token')

    def test_invalid_grid_records_failure_and_cli_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, kwargs in enumerate(({'resolution': 0.}, {'resolution': float('nan')},
                                             {'roi_size': 3., 'resolution': 2.}, {'roi_size': True})):
                output = root / str(index)
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    export_bev_dataset(root / 'missing', output, root / 'missing', **kwargs)
                self.assertEqual(read_json(output / 'export_config.json')['status'], 'failed')
            defaults = parser().parse_args(['--input-dir', str(root)])
            self.assertEqual((defaults.version, defaults.resolution, defaults.roi_size), ('v1.0-mini', .2, 100.))
            module = 'tasks.nuscenes_sam3.python.bev_dataset'
            with patch(module + '.ensure_environment') as ensure, patch(module + '.export_bev_dataset', return_value={}) as export, \
                    patch('sys.argv', ['bev_dataset', '--input-dir', str(root)]), patch('builtins.print'):
                main()
            ensure.assert_called_once()
            self.assertEqual(export.call_args.args[1].parent.name, 'bev_dataset')
            self.assertEqual(export.call_args.args[1].parent.parent.name, 'output')


if __name__ == '__main__':
    unittest.main()
