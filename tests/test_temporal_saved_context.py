"""Saved temporal context integration tests; no SAM model or real dataset.
中文：只用临时文件、fake segmenter与CameraFrames patch验证时序集成。
"""
import copy
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
from PIL import Image

from tasks.nuscenes_sam3.python.temporal_context import generate_temporal_context
from tasks.nuscenes_sam3.python.temporal_saved import SavedTemporalRelabeler, save_temporal_result


NOW = 10_000_000
NAMES = {0: 'unassigned', 1: 'sidewalk', 2: 'road', 3: 'vehicle'}
CONFIG = {'enabled': True, 'pixel_radius': 0, 'max_time_gap': .75}
IDENTITY_POSE = {'rotation': [1., 0., 0., 0.], 'translation': [0., 0., 0.]}
POINTS = np.array([[.2, .2, 10.], [1.2, .2, 10.]], np.float32)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class Fixture:
    def __init__(self, root):
        self.root = root
        self.saved = root / 'saved'
        self.saved.mkdir()
        self.tables = {'sample': {}, 'scene': {'scene-a': {'token': 'scene-a', 'name': 'scene-a'}},
                       'sample_data': {}, 'sensor': {'lidar': {'channel': 'LIDAR_TOP'}},
                       'calibrated_sensor': {
                           'lidar': {**IDENTITY_POSE, 'sensor_token': 'lidar'},
                           'camera': {**IDENTITY_POSE, 'camera_intrinsic': [[20., 0., 32.], [0., 20., 24.], [0., 0., 1.]]}},
                       'ego_pose': {}}
        self.channels = {}
        self.lidars = {}
        self.sources = []
        self.add('past', NOW - 500_000, prev='', next='current')
        self.add('current', NOW, prev='past', next='future')
        self.add('future', NOW + 500_000, prev='current', next='')

    def add(self, token, timestamp, scene='scene-a', prev='', next=''):
        sample = {'token': token, 'timestamp': timestamp, 'scene_token': scene, 'prev': prev, 'next': next}
        self.tables['sample'][token] = sample
        self.tables['ego_pose'][token] = copy.deepcopy(IDENTITY_POSE)
        raw = np.column_stack((POINTS, np.full((2, 2), 77, dtype=np.float32)))
        raw.tofile(self.root / f'{token}.bin')
        scan = {'token': 'lidar-' + token, 'sample_token': token, 'filename': f'{token}.bin',
                'timestamp': timestamp, 'calibrated_sensor_token': 'lidar', 'ego_pose_token': token, 'is_key_frame': True}
        self.tables['sample_data'][scan['token']] = scan
        self.lidars[token] = scan
        image = self.root / f'{token}.png'
        Image.new('RGB', (64, 48), (len(self.tables['sample']), 12, 30)).save(image)
        camera = {'token': 'camera-' + token, 'sample_token': token, 'filename': image.name,
                  'timestamp': timestamp, 'calibrated_sensor_token': 'camera', 'ego_pose_token': token,
                  'is_key_frame': True}
        self.channels[token] = {'CAM_FRONT': camera}
        return sample

    def camera_rows(self, token):
        return [{'camera': name, 'camera_token': row['token'], 'sample_token': token,
                 'timestamp': row['timestamp'], 'image_path': self.root / row['filename'],
                 'camera_to_global': np.eye(4), 'ego_pose': self.tables['ego_pose'][row['ego_pose_token']],
                 'intrinsic': np.array(self.tables['calibrated_sensor']['camera']['camera_intrinsic'])}
                for name, row in self.channels[token].items()]

    def save(self, token, label=2, context=False):
        directory = self.saved / 'temporal_context' / token if context else self.saved / token
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / 'classes.json', [{'id': i, 'name': name} for i, name in NAMES.items()])
        mask = np.full((48, 64), label, np.uint8)
        for name, row in self.channels[token].items():
            path = directory / 'cameras' / f'{name}_class_ids.png'
            path.parent.mkdir(exist_ok=True)
            Image.fromarray(mask).save(path)
            write_json(directory / 'cameras' / f'{name}_source.json',
                       {'sample_token': token, 'camera_token': row['token']})
        # Deliberately wrong semantic point labels: wrapper must not propagate them.
        np.savez_compressed(directory / 'points.npz', xyz=POINTS, prediction=np.full(2, 3, np.uint8))
        if not context:
            self.sources.append({'sample': self.tables['sample'][token], 'path': directory,
                                 'scene': self.tables['scene'].get(self.tables['sample'][token]['scene_token'])})
        return directory

    @property
    def dataset(self):
        return SimpleNamespace(root=self.root, tables=self.tables, channels=self.channels, cameras=self.camera_rows)

    def relabeler(self, **config):
        return SavedTemporalRelabeler(self.dataset, self.lidars, self.sources, NAMES,
                                     {**CONFIG, **config}, self.saved)

    def fill(self, relabeler=None, sample='current', labels=None):
        if labels is None:
            labels = np.zeros(len(POINTS), np.uint8)
        item = self.tables['sample'][sample]
        return (relabeler or self.relabeler()).fill(item, POINTS, labels, np.eye(4), item['timestamp'])


class FakeSegmenter:
    def __init__(self):
        self.calls = []

    def predict(self, image, categories, instance_callback):
        self.calls.append({'pixel': image.getpixel((0, 0)), 'categories': categories,
                           'callback': instance_callback})
        return np.full((image.height, image.width), 2, np.uint8), []


class SavedTemporalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.fixture = Fixture(Path(self.temporary.name))

    def test_prev_next_one_sided_and_scene_boundaries(self):
        f = self.fixture
        f.save('past'); f.save('current'); f.save('future')
        for token, expected in [('past', [('current', 1)]),
                                ('current', [('past', -1), ('future', 1)]),
                                ('future', [('current', -1)])]:
            with self.subTest(token=token):
                result = f.fill(sample=token)
                self.assertEqual([(s['sample_token'], s['offset']) for s in result['sources']], expected)
                np.testing.assert_array_equal(result['prediction'], [2, 2])
                boundaries = [row for row in result['metadata']['skipped_neighbors'] if row['reason'] == 'scene_boundary']
                self.assertEqual(len(boundaries), int(token != 'current'))

    def test_self_reference_is_not_a_semantic_source(self):
        f = self.fixture
        f.save('current', 3)
        f.tables['sample']['current'].update(prev='current', next='current')
        result = f.fill()
        np.testing.assert_array_equal(result['prediction'], [0, 0])
        self.assertEqual(result['sources'], [])
        self.assertFalse(result['filled_mask'].any())

    def test_missing_neighbor_and_missing_mask_skip_without_source_votes(self):
        f = self.fixture
        future = f.save('future')
        (future / 'cameras/CAM_FRONT_class_ids.png').unlink()
        result = f.fill()
        np.testing.assert_array_equal(result['prediction'], [0, 0])
        self.assertEqual(result['sources'], [])
        self.assertIn('missing_saved_neighbor_masks', [r['reason'] for r in result['metadata']['skipped_neighbors']])
        neighbor, reason = f.relabeler()._neighbor('future')
        self.assertIsNone(reason)
        self.assertEqual(neighbor['cameras'], [])
        self.assertEqual(neighbor['skipped_cameras'][0]['reason'], 'missing_image_or_saved_mask')

    def test_cross_scene_and_over_gap_are_rejected_before_loading_masks(self):
        f = self.fixture
        f.tables['sample']['past']['scene_token'] = 'scene-other'
        f.tables['sample']['future']['timestamp'] = NOW + 750_001
        relabeler = f.relabeler()
        with patch.object(relabeler, '_neighbor', side_effect=AssertionError('invalid neighbor loaded')):
            result = f.fill(relabeler)
        self.assertEqual([r['reason'] for r in result['metadata']['skipped_neighbors']], ['not_same_scene', 'time_gap'])
        np.testing.assert_array_equal(result['prediction'], [0, 0])

    def test_gap_boundary_is_inclusive_but_camera_timestamp_also_checked(self):
        f = self.fixture
        f.tables['sample']['current']['prev'] = ''
        f.tables['sample']['future']['timestamp'] = NOW + 750_000
        f.lidars['future']['timestamp'] = NOW + 750_000
        f.channels['future']['CAM_FRONT']['timestamp'] = NOW + 750_000
        f.save('future')
        np.testing.assert_array_equal(f.fill()['prediction'], [2, 2])
        f.channels['future']['CAM_FRONT']['timestamp'] += 1
        np.testing.assert_array_equal(f.fill()['prediction'], [0, 0])

    def test_saved_masks_reject_uint16_unknown_ids_shape_identity_and_taxonomy(self):
        f = self.fixture
        directory = f.save('past')
        mask_path = directory / 'cameras/CAM_FRONT_class_ids.png'
        meta_path = directory / 'cameras/CAM_FRONT_source.json'
        cases = [('uint16', np.full((48, 64), 2, np.uint16)),
                 ('unknown_class', np.full((48, 64), 4, np.uint8)),
                 ('wrong_shape', np.full((47, 64), 2, np.uint8))]
        for name, mask in cases:
            with self.subTest(name=name):
                Image.fromarray(mask).save(mask_path)
                with self.assertRaisesRegex(ValueError, 'shape/type/taxonomy'):
                    f.fill()
        Image.fromarray(np.full((48, 64), 2, np.uint8)).save(mask_path)
        write_json(meta_path, {'sample_token': 'wrong', 'camera_token': 'camera-past'})
        with self.assertRaisesRegex(ValueError, 'identity'):
            f.fill()
        write_json(meta_path, {'sample_token': 'past', 'camera_token': 'wrong'})
        with self.assertRaisesRegex(ValueError, 'identity'):
            f.fill()
        write_json(meta_path, {'sample_token': 'past', 'camera_token': 'camera-past'})
        changed = dict(NAMES); changed[2] = 'another-road'
        write_json(directory / 'classes.json', [{'id': i, 'name': name} for i, name in changed.items()])
        with self.assertRaisesRegex(ValueError, 'taxonomy mismatch'):
            f.fill()

    def test_neighbors_supply_raw_depth_only_and_image_classes_must_all_agree(self):
        f = self.fixture
        f.save('past', 1); f.save('future', 2)
        relabeler = f.relabeler()
        neighbor, reason = relabeler._neighbor('past')
        self.assertIsNone(reason)
        self.assertNotIn('prediction', neighbor)
        self.assertNotIn('labels', neighbor)
        np.testing.assert_array_equal(neighbor['xyz_global'], POINTS)
        conflict = f.fill(relabeler)
        np.testing.assert_array_equal(conflict['prediction'], [0, 0])
        self.assertTrue(conflict['conflict_mask'].all())
        np.testing.assert_array_equal(conflict['vote_count'], [2, 2])
        # Both saved point archives say class 3; agreeing image masks say class 2.
        Image.fromarray(np.full((48, 64), 2, np.uint8)).save(f.saved / 'past/cameras/CAM_FRONT_class_ids.png')
        agreed = f.fill(f.relabeler(min_votes=2))
        np.testing.assert_array_equal(agreed['prediction'], [2, 2])
        self.assertEqual(agreed['prediction'].dtype, np.uint8)
        # Matching semantic masks do not rescue missing raw depth support.
        np.array([[50., 50., 10., 2., 2.]], np.float32).tofile(f.root / 'past.bin')
        np.array([[50., 50., 10., 2., 2.]], np.float32).tofile(f.root / 'future.bin')
        np.testing.assert_array_equal(f.fill()['prediction'], [0, 0])

    def test_save_roundtrip_preserves_original_points_labels_and_source_provenance(self):
        f = self.fixture
        f.save('past', 2); f.save('future', 2)
        original = np.array([0, 3], np.uint8)
        points_before, labels_before = POINTS.copy(), original.copy()
        result = f.fill(labels=original)
        np.testing.assert_array_equal(result['prediction'], [2, 3])
        np.testing.assert_array_equal(result['filled_mask'], [True, False])
        self.assertEqual(result['vote_count'][1], 0)
        result['xyz_lidar'] = POINTS.copy()
        destination = f.root / 'archive'
        save_temporal_result(destination, result, original)
        with np.load(destination / 'temporal_relabel.npz', allow_pickle=False) as archive:
            for key, value in result.items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(archive[key], value)
                    self.assertEqual(archive[key].dtype, value.dtype)
            np.testing.assert_array_equal(archive['original_prediction'], labels_before)
            np.testing.assert_array_equal(archive['xyz_lidar'], points_before)
            np.testing.assert_array_equal(archive['source_pixel'], [[32, 24], [-1, -1]])
        saved = json.loads((destination / 'temporal_relabel.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['sources'], result['sources'])
        self.assertEqual(saved['metadata'], result['metadata'])
        self.assertEqual(saved['sources'][0]['sample_token'], 'past')
        self.assertEqual(saved['sources'][0]['camera_token'], 'camera-past')
        self.assertEqual(saved['sources'][0]['offset'], -1)
        self.assertTrue(saved['metadata']['uses_future_frames'])
        np.testing.assert_array_equal(POINTS, points_before)
        np.testing.assert_array_equal(original, labels_before)


class TemporalContextTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.fixture = Fixture(Path(self.temporary.name))

    def generate(self, selected, completed=None, **config):
        f = self.fixture
        segmenter = FakeSegmenter()
        categories = [SimpleNamespace(id=2, name='road')]
        with patch('tasks.nuscenes_sam3.python.temporal_context.CameraFrames', return_value=f.dataset) as factory:
            report = generate_temporal_context(f.root, 'v1.0-mini', selected, completed or [],
                                               f.saved, segmenter, categories, NAMES, {**CONFIG, **config})
        return report, segmenter, factory

    def test_only_external_direct_neighbors_generated_selected_and_count_unchanged(self):
        f = self.fixture
        selected = ['current']
        completed = [{'sample_token': 'current', 'marker': 'target-frame'}]
        selected_before, completed_before = copy.deepcopy(selected), copy.deepcopy(completed)
        target = f.save('current')
        saved_before = {p.relative_to(target): p.read_bytes() for p in target.rglob('*') if p.is_file()}
        report, segmenter, factory = self.generate(selected, completed)
        factory.assert_called_once_with(f.root, 'v1.0-mini')
        self.assertEqual(report['generated_samples'], 2)
        self.assertEqual(report['generated_cameras'], 2)
        self.assertEqual([r['sample_token'] for r in report['neighbors']], ['past', 'future'])
        self.assertEqual(len(segmenter.calls), 2)
        self.assertEqual(selected, selected_before)
        self.assertEqual(completed, completed_before)
        for token in ('past', 'future'):
            self.assertFalse((f.saved / token).exists())
            source = f.saved / 'temporal_context' / token
            self.assertTrue((source / 'classes.json').is_file())
            with Image.open(source / 'cameras/CAM_FRONT_class_ids.png') as image:
                self.assertEqual(np.asarray(image).dtype, np.uint8)
                np.testing.assert_array_equal(np.asarray(image), 2)
            metadata = json.loads((source / 'cameras/CAM_FRONT_source.json').read_text())
            self.assertTrue(metadata['context_only'])
            self.assertEqual(metadata['sample_token'], token)
        self.assertEqual(saved_before, {p.relative_to(target): p.read_bytes() for p in target.rglob('*') if p.is_file()})
        # Context masks, not neighboring saved semantic point labels, supply evidence.
        result = f.fill()
        np.testing.assert_array_equal(result['prediction'], [2, 2])

    def test_multiple_selected_frames_do_not_resegment_each_other_or_add_recursive_context(self):
        f = self.fixture
        f.add('far-past', NOW - 1_000_000, next='past')
        f.tables['sample']['past']['prev'] = 'far-past'
        f.add('far-future', NOW + 1_000_000, prev='future')
        f.tables['sample']['future']['next'] = 'far-future'
        selected = ['past', 'current']
        report, segmenter, _ = self.generate(selected, [{'token': 'past'}, {'token': 'current'}])
        self.assertEqual([r['sample_token'] for r in report['neighbors']], ['far-past', 'future'])
        self.assertEqual(len(segmenter.calls), 2)
        self.assertFalse((f.saved / 'temporal_context/current').exists())
        self.assertFalse((f.saved / 'temporal_context/past').exists())
        self.assertFalse((f.saved / 'temporal_context/far-future').exists())
        # Selecting the entire chain means no context segmentation at all.
        all_tokens = ['far-past', 'past', 'current', 'future', 'far-future']
        report, segmenter, _ = self.generate(all_tokens)
        self.assertEqual(report['generated_samples'], 0)
        self.assertEqual(segmenter.calls, [])

    def test_supplied_camera_dataset_avoids_metadata_reload(self):
        f = self.fixture
        segmenter = FakeSegmenter()
        with patch('tasks.nuscenes_sam3.python.temporal_context.CameraFrames',
                   side_effect=AssertionError('supplied dataset was reloaded')):
            report = generate_temporal_context(f.root, 'v1.0-mini', ['current'], [], f.saved,
                                               segmenter, [], NAMES, CONFIG, dataset=f.dataset)
        self.assertEqual(report['generated_samples'], 2)
        self.assertEqual(len(segmenter.calls), 2)

    def test_supplied_nuscenes_dataset_reuses_records_and_excludes_lidar_channels(self):
        from tasks.flat_ground.python.project_semantics import CameraFrames
        from shared.python.nuscenes_data import NuScenesMini
        f = self.fixture
        dataset = NuScenesMini.__new__(NuScenesMini)
        dataset.root, dataset.version, dataset._tables = f.root, 'v1.0-trainval', f.tables
        dataset._keyframes = {token: {**channels, 'LIDAR_TOP': f.lidars[token]}
                              for token, channels in f.channels.items()}
        with patch.object(CameraFrames, '__init__', side_effect=AssertionError('metadata reloaded')):
            camera_dataset = CameraFrames.from_dataset(dataset)
            for name, table in camera_dataset.tables.items():
                self.assertIs(table, f.tables[name])
            self.assertIs(camera_dataset.channels['past']['CAM_FRONT'], f.channels['past']['CAM_FRONT'])
            self.assertNotIn('LIDAR_TOP', camera_dataset.channels['past'])
            report = generate_temporal_context(f.root, dataset.version, ['current'], [], f.saved,
                                               FakeSegmenter(), [], NAMES, CONFIG, dataset=dataset)
        self.assertEqual(report['generated_cameras'], 2)
        self.assertIn('LIDAR_TOP', dataset._keyframes['past'])

    def test_shared_neighbor_is_generated_once(self):
        f = self.fixture
        # The current frame is the shared external neighbor of past and future.
        report, segmenter, _ = self.generate(['past', 'future'])
        self.assertEqual([r['sample_token'] for r in report['neighbors']], ['current'])
        self.assertEqual(report['generated_samples'], 1)
        self.assertEqual(len(segmenter.calls), 1)

    def test_context_filters_scene_gap_missing_images_and_disabled_mode(self):
        f = self.fixture
        f.tables['sample']['past']['scene_token'] = 'other'
        f.tables['sample']['future']['timestamp'] = NOW + 750_001
        report, segmenter, _ = self.generate(['current'])
        self.assertEqual(report['generated_samples'], 0)
        self.assertFalse(segmenter.calls)
        f.tables['sample']['future']['timestamp'] = NOW + 750_000
        (f.root / 'future.png').unlink()
        report, segmenter, _ = self.generate(['current'])
        self.assertEqual(report['generated_samples'], 0)
        self.assertEqual(report['neighbors'][0]['skipped_cameras'], [{'camera': 'CAM_FRONT', 'reason': 'missing_image'}])
        self.assertFalse(segmenter.calls)
        with patch('tasks.nuscenes_sam3.python.temporal_context.CameraFrames', side_effect=AssertionError('disabled opened data')):
            disabled = generate_temporal_context(f.root, 'v1.0-mini', ['missing'], [], f.saved,
                                                  FakeSegmenter(), [], NAMES, {'enabled': False})
        self.assertEqual(disabled, {'enabled': False, 'generated_samples': 0})


class InferenceLifetimeTests(unittest.TestCase):
    def test_inference_resources_released_before_export_or_no_viewer_page(self):
        from tasks.nuscenes_sam3.python import scene_export, six_class, temporal_context
        collect_garbage = six_class.gc.collect
        for no_viewer, failure in ((False, None), (True, None), (False, 'context'), (False, 'predict')):
            with self.subTest(no_viewer=no_viewer, failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                image = root / 'camera.png'
                Image.new('RGB', (2, 2)).save(image)
                classes = root / 'classes.txt'
                classes.write_text('road = road\n', encoding='utf-8')
                references = {}
                events = []

                class Dataset:
                    def __init__(self, *args, **kwargs):
                        references['dataset'] = weakref.ref(self)
                    def select_views(self, *args):
                        return [{'camera': 'CAM_FRONT', 'image_path': image, 'lidar_token': 'lidar',
                                 'scene_name': 'scene', 'sample_token': 'current', 'camera_token': 'camera'}]
                    def load_lidar(self, *args):
                        xyz = np.zeros((2, 3), np.float32)
                        references['xyz'] = weakref.ref(xyz)
                        return {'xyz': xyz}
                    def projection(self, *args):
                        pixels = np.array([[0, 0], [1, 1]])
                        references['pixels'] = weakref.ref(pixels)
                        return {'point_indices': np.arange(2), 'pixels': pixels}

                class Segmenter:
                    def __init__(self, *args):
                        references['segmenter'] = weakref.ref(self)
                    def predict(self, image, categories, instance_callback):
                        references['callback'] = weakref.ref(instance_callback)
                        closure = dict(zip(instance_callback.__code__.co_freevars,
                                           (cell.cell_contents for cell in instance_callback.__closure__)))
                        for name in ('rider', 'support'):
                            references[name] = weakref.ref(closure[name])
                        if failure == 'predict':
                            raise RuntimeError('predict failed')
                        return np.ones((2, 2), np.uint8), []

                def context(*args, **kwargs):
                    self.assertIs(kwargs['dataset'], references['dataset']())
                    self.assertIs(args[5], references['segmenter']())
                    events.append('context')
                    if failure == 'context':
                        raise RuntimeError('context failed')
                    return {'enabled': True, 'generated_samples': 0}

                def cleanup():
                    events.append('cleanup')
                    return collect_garbage()

                def assert_released():
                    for name, reference in references.items():
                        self.assertIsNone(reference(), name + ' retained after inference')

                def export(*args, **kwargs):
                    assert_released()
                    events.append('export')

                def page(*args, **kwargs):
                    assert_released()
                    events.append('page')

                torch_stub = SimpleNamespace()
                with patch.object(six_class, 'ensure_environment'), \
                     patch.object(six_class, 'NuScenesMini', Dataset), \
                     patch.object(six_class, 'Sam3Segmenter', Segmenter), \
                     patch.object(six_class, 'save_frame_bev', lambda *args, **kwargs: None), \
                     patch.object(six_class.gc, 'collect', cleanup), \
                     patch.object(six_class, 'page', page), \
                     patch.object(temporal_context, 'generate_temporal_context', context), \
                     patch.object(scene_export, 'export_scenes', export), \
                     patch.dict(sys.modules, {'torch': torch_stub}):
                    command = ['--classes-file', str(classes), '--output-dir', str(root / 'output'),
                               '--point-filter', 'none', '--temporal-relabel', '--device', 'cpu']
                    if no_viewer:
                        command.append('--no-scene-viewer')
                    if failure:
                        with self.assertRaisesRegex(RuntimeError, failure + ' failed'):
                            six_class.main(command)
                    else:
                        self.assertEqual(six_class.main(command), 0)
                    self.assertIs(sys.modules['torch'], torch_stub)
                assert_released()
                if failure:
                    self.assertEqual(events, ['cleanup'] if failure == 'predict' else ['context', 'cleanup'])
                    state = json.loads((root / 'output/run_config.json').read_text())
                    self.assertEqual(state['status'], 'failed')
                    self.assertEqual(state['error'], failure + ' failed')
                else:
                    self.assertEqual(events, ['context', 'cleanup', 'page'] if no_viewer
                                     else ['context', 'cleanup', 'export', 'page'])

    def test_scene_generation_releases_preselection_dataset_before_sam(self):
        from tasks.nuscenes_sam3.python import scene_export, six_class
        with tempfile.TemporaryDirectory() as directory:
            references = []
            commands = []
            class Dataset:
                def __init__(self, *args, **kwargs):
                    references.append(weakref.ref(self))
                def frames(self, *args):
                    return [self, self, self]
            def run_six(command):
                self.assertIsNone(references[0](), 'preselection metadata retained during SAM3')
                commands.append(command)
            with patch.object(scene_export, 'ensure_environment'), \
                 patch.object(scene_export, 'CameraFrames', Dataset), \
                 patch.object(six_class, 'main', run_six), \
                 patch.object(scene_export, 'export_scenes', return_value={}):
                self.assertEqual(scene_export.main(['--samples', '0', '--output-dir', str(Path(directory) / 'output')]), 0)
            self.assertEqual(commands[0][commands[0].index('--samples') + 1], '3')


class SceneTemporalArchiveTests(unittest.TestCase):
    def test_filter_removed_assigned_point_not_temporally_overwritten_archive_retains_originals(self):
        from tasks.nuscenes_sam3.python import scene_export
        from tasks.nuscenes_sam3.python.temporal_semantics import fill_unassigned_from_images
        with tempfile.TemporaryDirectory() as directory:
            f = Fixture(Path(directory))
            current = f.save('current')
            original = np.array([3, 0], np.uint8)
            np.savez_compressed(current / 'points.npz', xyz=POINTS, prediction=original)
            write_json(current / 'plane_metadata.json', {'roi_size_m': 10., 'resolution_m_per_pixel': .5, 'max_triangle_edge_m': 3.})
            f.tables['sample']['current'].update(prev='', next='')
            # Core receives original class3, not the filter's all-zero working labels.
            core_calls = []
            def core(xyz, prediction, matrix, timestamp, neighbors, num_classes, config):
                core_calls.append(prediction.copy())
                neighbor = {'sample_token': 'past', 'scene_token': 'scene-a', 'timestamp': NOW-500_000, 'offset': -1,
                            'xyz_global': POINTS.copy(), 'cameras': [{'camera': 'CAM_FRONT', 'camera_token': 'camera-past',
                            'timestamp': NOW-500_000, 'camera_to_global': np.eye(4),
                            'intrinsic': np.array([[20.,0,32.],[0,20.,24.],[0,0,1.]]),
                            'mask': np.full((48,64), 2, np.uint8)}]}
                return fill_unassigned_from_images(xyz, prediction, matrix, timestamp, [neighbor], num_classes, config)
            class Dataset:
                def __init__(self, *args, **kwargs):
                    self.root, self.tables, self.channels = f.root, f.tables, f.channels
                def cameras(self, token): return f.camera_rows(token)
            clean = {'prediction': np.zeros(2, np.uint8), 'instances': [], 'keep_mask': np.array([False, True]),
                     'removed_indices': np.array([0], np.int32), 'metadata': {'algorithm': 'fake', 'kept': 0, 'input': 1, 'removed': 1}}
            polygon = {'filled': np.zeros((20,20), np.uint8)}
            output = f.root / 'scene-output'
            with patch.object(scene_export, 'CameraFrames', Dataset), \
                 patch.object(scene_export, 'source_frames', return_value=[f.sources[0]]), \
                 patch.object(scene_export, 'clean_saved_support', return_value=clean), \
                 patch.object(scene_export, 'save_cleaning', side_effect=lambda path, *a, **kw: path.mkdir(parents=True, exist_ok=True)), \
                 patch.object(scene_export, 'six_ground_plane', return_value=polygon), \
                 patch('tasks.nuscenes_sam3.python.temporal_saved.fill_unassigned_from_images', side_effect=core):
                state = scene_export.export_scenes(f.saved, output, f.root, temporal_relabel=CONFIG)
            self.assertEqual(state['processed_frames'], 1)
            self.assertEqual(len(core_calls), 1)
            np.testing.assert_array_equal(core_calls[0], original)
            with np.load(output / 'scene-a/current.npz', allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive['xyz_lidar'], POINTS)
                np.testing.assert_array_equal(archive['labels'], original)
                np.testing.assert_array_equal(archive['filtered_labels'], [0, 2])
                np.testing.assert_array_equal(archive['temporal_prediction'], [3, 2])
                np.testing.assert_array_equal(archive['temporal_filled_mask'], [False, True])
                np.testing.assert_array_equal(archive['temporal_source_pixel'], [[-1,-1], [34,24]])
                self.assertIn('temporal_source_neighbor', archive.files)
                self.assertIn('temporal_source_camera', archive.files)
                self.assertIn('temporal_vote_count', archive.files)
            with np.load(current / 'points.npz', allow_pickle=False) as unchanged:
                np.testing.assert_array_equal(unchanged['xyz'], POINTS)
                np.testing.assert_array_equal(unchanged['prediction'], original)
            saved = json.loads((output / 'scene-a/temporal/current/temporal_relabel.json').read_text())
            self.assertEqual(saved['sources'][0]['sample_token'], 'past')
            self.assertEqual(saved['sources'][0]['camera_token'], 'camera-past')


if __name__ == '__main__':
    unittest.main()
