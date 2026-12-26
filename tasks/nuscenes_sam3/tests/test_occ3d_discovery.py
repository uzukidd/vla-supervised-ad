import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tasks.flat_ground.python.project_semantics import CAMERAS
from tasks.nuscenes_sam3.python.generator_ui import REQUIRED_TABLES
from tasks.nuscenes_sam3.python.occ3d_ui import Occ3DGenerator, TASK
from tasks.nuscenes_sam3.python.occ3d_vla_data import CAMERA_NAMES, LIDAR_NAMES


class Occ3DDiscoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.datasets = self.root / 'datasets'
        self.datasets.mkdir()

    def generator(self):
        return Occ3DGenerator(None, TASK / 'config/occ3d_classes.txt', self.root / 'jobs',
                              self.root / 'exports', datasets_dir=self.datasets)

    def vla(self, root, count=1):
        scene = root / 'scene_0002'
        (scene / 'calibration').mkdir(parents=True)
        (scene / 'calibration/preview.yaml').touch()
        (scene / 'rosbag').mkdir()
        (scene / 'rosbag/metadata.yaml').touch()
        (scene / 'manifest.json').write_text(json.dumps({
            'format_version': 1, 'name': scene.name, 'status': 'complete',
            'calibration_snapshot': 'calibration', 'bag': 'rosbag', 'frames': 'index.json',
        }))
        frame = {'cameras': dict.fromkeys(CAMERA_NAMES), 'lidars': dict.fromkeys(LIDAR_NAMES)}
        (scene / 'index.json').write_text(json.dumps({
            'format_version': 1, 'time_basis': 'bag_receive_ns', 'frames': [frame] * count,
        }))

    def test_vla_only_links_duplicates_unrelated_and_broken_entries(self):
        raw = self.root / 'outside'
        self.vla(raw, 3)
        (raw / 'junk').mkdir()
        (raw / 'junk/manifest.json').write_text('{')
        for name in ('raw_data0_slice', 'z_duplicate'):
            (self.datasets / name).symlink_to(raw, target_is_directory=True)
        (self.datasets / 'VLA_bags').symlink_to(self.root / 'missing', target_is_directory=True)
        self.vla(self.datasets / 'empty', 0)
        (self.datasets / 'nuscenes').mkdir()
        generator = self.generator()
        self.assertEqual([d['label'] for d in generator.bootstrap['datasets']], ['raw_data0_slice'])
        self.assertEqual(generator.bootstrap['version'], 'vla')
        self.assertEqual(generator.bootstrap['scenes'][0]['frames'], 3)
        with patch.object(generator, '_schedule', side_effect=lambda run, cmd: cmd):
            cmd = generator.start({'scenes': ['scene_0002']})
        self.assertIn('tasks.nuscenes_sam3.python.occ3d_vla_pipeline', cmd)
        self.assertEqual(cmd[cmd.index('--dataset-dir') + 1], str(raw))
        with self.assertRaises(ValueError):
            generator.scenes_for('vla', dataset_id='../outside')

    def test_vla_side_projection_is_opt_in_and_reaches_pipeline(self):
        from tasks.nuscenes_sam3.python.occ3d_vla_pipeline import _parser

        self.vla(self.datasets / 'raw_data0_slice')
        generator = self.generator()
        self.assertFalse(generator.bootstrap['defaults']['vla_side_projection'])
        with patch.object(generator, '_schedule', side_effect=lambda run, cmd: (run, cmd)):
            for enabled in (False, True):
                request = {'scenes': ['scene_0002']}
                if enabled:
                    request.update(vla_side_projection=True, min_depth=.45, fps=True,
                                   dynamic_sampling='keep', dynamic_voxel_size=.08)
                run, cmd = generator.start(request)
                args = _parser().parse_args(cmd[4:])
                self.assertEqual(args.min_depth, .45 if enabled else .2)
                self.assertEqual(args.dynamic_sampling, 'keep' if enabled else 'voxel')
                self.assertEqual(args.dynamic_voxel_size, .08 if enabled else .05)
                self.assertEqual(args.vla_side_projection, enabled)
                self.assertEqual(run['config']['vla_side_projection'], enabled)
            with self.assertRaises(ValueError):
                generator.start({'scenes': ['scene_0002'], 'vla_side_projection': 'false'})

    def test_occ3d_defaults_match_official_semantic_categories(self):
        from tasks.nuscenes_sam3.python.semantic_schema import categories_from_txt
        from tasks.nuscenes_sam3.python.occ3d_generator import CLASSES

        categories = categories_from_txt(TASK / 'config/occ3d_classes.txt')
        self.assertEqual([row.name for row in categories], list(CLASSES[:-1]))
        self.assertNotIn('free', {row.name for row in categories})
        self.assertIn('bicycle', {row.name for row in categories})
        self.assertIn('motorcycle', {row.name for row in categories})
        self.assertNotIn('bike', {row.name for row in categories})
        self.assertNotIn('vehicle', {row.name for row in categories})

    def test_vla_video_tracking_job_config_and_validation(self):
        from tasks.nuscenes_sam3.python.occ3d_vla_pipeline import _parser

        self.vla(self.datasets / 'raw')
        generator = self.generator()
        self.assertFalse(generator.bootstrap['defaults']['sam3_tracking'])
        request = dict(scenes=['scene_0002'], sam3_tracking=True, sam3_track_classes='pedestrian, car')
        with patch.object(generator, '_schedule', side_effect=lambda run, cmd: (run, cmd)):
            run, cmd = generator.start(request)
            args = _parser().parse_args(cmd[4:])
            self.assertTrue(args.sam3_tracking)
            self.assertEqual(args.sam3_track_classes, 'pedestrian,car')
            self.assertEqual(run['config']['sam3_track_classes'], args.sam3_track_classes)
            self.assertEqual(args.sam3_track_profiles['car']['model'], 'bicycle')
            self.assertEqual(args.sam3_track_profiles['pedestrian']['model'], 'single_integrator')
            override = {'car': {'max_distance_m': 12.5, 'model': 'single_integrator'}}
            run, cmd = generator.start(dict(request, sam3_track_profiles=override))
            profiles = _parser().parse_args(cmd[4:]).sam3_track_profiles
            self.assertEqual(profiles, run['config']['sam3_track_profiles'])
            self.assertEqual(profiles['car'], override['car'])
            for bad in (None, [], {'truck': override['car']}, {'car': dict(override['car'], model='unknown')},
                        {'car': dict(override['car'], max_distance_m=-1)}):
                with self.assertRaises(ValueError):
                    generator.start(dict(request, sam3_track_profiles=bad))
            _, road_cmd = generator.start(dict(request, sam3_track_classes='driveable_surface'))
            self.assertEqual(_parser().parse_args(road_cmd[4:]).sam3_track_classes, 'driveable_surface')
            for bad in ({'sam3_tracking':'true'}, {'device':'cpu'}, {'sam3_track_classes':'missing_class'}):
                with self.assertRaises(ValueError):
                    generator.start({**request, **bad})

    def test_road_module_runs_without_object_tracking(self):
        from tasks.nuscenes_sam3.python.occ3d_vla_pipeline import _parser
        self.vla(self.datasets / 'raw')
        generator = self.generator()
        request = dict(scenes=['scene_0002'], road_instances=True, road_classes='driveable_surface, sidewalk',
                       disable_bevfusion=True)
        with patch.object(generator, '_schedule', side_effect=lambda run, cmd: (run, cmd)):
            run, cmd = generator.start(request)
            args = _parser().parse_args(cmd[4:])
            self.assertTrue(args.road_instances)
            self.assertFalse(args.sam3_tracking)
            self.assertEqual(args.road_classes, 'driveable_surface,sidewalk')
            self.assertEqual(run['config']['road_classes'], args.road_classes)
            for bad in ({'road_instances': 'true'}, {'road_classes':'car'}, {'device':'cpu'}, {'road_classes':''}):
                with self.assertRaises(ValueError):
                    generator.start({**request, **bad})

    def test_custom_ui_classes_replace_defaults_for_image_and_video(self):
        from tasks.nuscenes_sam3.python.semantic_schema import categories_from_txt
        from tasks.nuscenes_sam3.python.occ3d_sam3_video import selected_tracking_categories, tracking_classes
        self.vla(self.datasets / 'raw')
        generator = self.generator()
        custom = [dict(generator.bootstrap['classes'][0], name='bike', prompts='bicycle | motorcycle')]
        request = dict(scenes=['scene_0002'], classes=custom, sam3_tracking=True, sam3_track_classes='bike')
        with patch.object(generator, '_schedule', side_effect=lambda run, cmd: cmd):
            command = generator.start(request)
            categories = categories_from_txt(Path(command[command.index('--classes-file') + 1]))
            self.assertEqual([c.name for c in categories], ['bike'])
            selected = tracking_classes(command[command.index('--sam3-track-classes') + 1], {1: 'bike'})
            self.assertEqual(list(selected_tracking_categories(categories, selected)[0].prompts), ['bicycle', 'motorcycle'])
            for removed in ('pedestrian', 'bicycle', 'motorcycle', 'car'):
                with self.assertRaises(ValueError):
                    generator.start(dict(request, sam3_track_classes=removed))

    def test_nuscenes_video_tracking_with_and_without_detector(self):
        from tasks.nuscenes_sam3.python.occ3d_pipeline import _parser

        root = self.datasets / 'nuscenes'
        for version in ('v1.0-mini', 'v1.0-trainval'):
            (root / version).mkdir(parents=True)
            for table in REQUIRED_TABLES:
                (root / version / f'{table}.json').write_text('[]')
        for channel in (*CAMERAS, 'LIDAR_TOP'):
            (root / 'samples' / channel).mkdir(parents=True)
        generator = self.generator()
        self.assertTrue(generator.bootstrap['sam3_semantic_tracking'])
        scenes = [{'name': 'scene-0061', 'frames': 3, 'available': True}]
        with patch.object(generator, 'scenes_for', return_value={'scenes': scenes}), \
                patch.object(generator, '_schedule', side_effect=lambda run, cmd: cmd):
            for version in ('v1.0-mini', 'v1.0-trainval'):
                request = dict(scenes=['scene-0061'], version=version, sam3_tracking=True,
                               sam3_track_classes='pedestrian, car', motion_smoothing=True)
                for disabled in (False, True):
                    command = generator.start(dict(request, disable_bevfusion=disabled))
                    self.assertIn('--sam3-tracking', command)
                    self.assertEqual(command[3], 'tasks.nuscenes_sam3.python.occ3d_pipeline')
                    args = _parser().parse_args(command[4:])
                    self.assertTrue(args.sam3_tracking and args.motion_smoothing)
                    self.assertEqual(args.sam3_track_classes, 'pedestrian,car')
                    self.assertEqual(args.disable_bevfusion, disabled)
                    self.assertEqual(args.sam3_track_profiles['car'], generator.bootstrap['tracking_defaults']['car'])
                mixed = generator.start(dict(request, sam3_track_classes='driveable_surface, car'))
                self.assertEqual(_parser().parse_args(mixed[4:]).sam3_track_classes, 'driveable_surface,car')
                for bad in ({'device': 'cpu'}, {'sam3_track_classes': 'missing_class'}, {'sam3_track_classes': ''}):
                    with self.assertRaises(ValueError):
                        generator.start({**request, **bad})

    def test_disable_bevfusion_independent_of_sam3(self):
        from tasks.nuscenes_sam3.python.occ3d_vla_pipeline import _parser
        from tasks.nuscenes_sam3.python.occ3d_modules import build_detector

        self.vla(self.datasets / 'raw')
        generator = self.generator()
        self.assertFalse(generator.bootstrap['defaults']['disable_bevfusion'])
        with patch.object(generator, '_schedule', side_effect=lambda run, cmd: (run, cmd)):
            for track in (False, True):
                run, cmd = generator.start(dict(scenes=['scene_0002'], disable_bevfusion=True, sam3_tracking=track))
                args = _parser().parse_args(cmd[4:])
                self.assertTrue(args.disable_bevfusion)
                self.assertNotIn('--box-model-root', cmd)
                self.assertIsNone(build_detector(args))
                self.assertFalse(run['config']['dynamic_densification'])
                self.assertEqual(args.sam3_tracking, track)
            _, cmd = generator.start(dict(scenes=['scene_0002']))
            self.assertIn('--box-model-root', cmd)
            self.assertNotIn('--disable-bevfusion', cmd)
            with self.assertRaises(ValueError):
                generator.start(dict(scenes=['scene_0002'], disable_bevfusion='false'))

    def test_motion_smoothing_can_use_either_track_source(self):
        from tasks.nuscenes_sam3.python.occ3d_vla_pipeline import _parser

        self.vla(self.datasets / 'raw')
        generator = self.generator()
        self.assertFalse(generator.bootstrap['defaults']['motion_smoothing'])
        request = dict(scenes=['scene_0002'], motion_smoothing=True)
        with patch.object(generator, '_schedule', side_effect=lambda run, cmd: (run, cmd)):
            for sam_only in (True, False):
                run, cmd = generator.start(dict(request, disable_bevfusion=sam_only, sam3_tracking=sam_only))
                self.assertTrue(_parser().parse_args(cmd[4:]).motion_smoothing)
                self.assertTrue(run['config']['motion_smoothing'])
            with self.assertRaises(ValueError):
                generator.start(dict(request, disable_bevfusion=True))
            with self.assertRaises(ValueError):
                generator.start(dict(request, motion_smoothing='false'))

    def test_nuscenes_same_version_uses_separate_scene_caches(self):
        for name in ('one', 'two'):
            root = self.datasets / name
            version = root / 'v1.0-mini'
            version.mkdir(parents=True)
            for table in REQUIRED_TABLES:
                (version / f'{table}.json').write_text('[]')
            (version / 'scene.json').write_text(json.dumps([{'token': name, 'name': f'scene-{name}'}]))
            for channel in (*CAMERAS, 'LIDAR_TOP'):
                (root / 'samples' / channel).mkdir(parents=True)
        generator = self.generator()
        for source in generator.bootstrap['datasets']:
            listing = generator.scenes_for('v1.0-mini', dataset_id=source['id'])
            self.assertEqual(listing['scenes'][0]['name'], 'scene-' + source['label'])
        self.assertEqual(len(generator.sources), 2)

    def test_preview_and_package_stay_with_selected_vla_root(self):
        for name in ('first', 'second'):
            self.vla(self.datasets / name)
        generator = self.generator()
        first, second = generator.sources
        output = self.root / 'preview'
        output.mkdir()
        (output / 'manifest.json').write_text(json.dumps({
            'format': 'occ3d-preview-v1', 'status': 'completed', 'frames': [{}],
            'dataset_id': 'vla', 'dataset_root': str(self.datasets / 'second'),
        }))
        generator._occ3d_preview_manifest(output, second)
        with self.assertRaises(ValueError):
            generator._occ3d_preview_manifest(output, first)
        export = generator.occ3d_dataset_root / 'export_001'
        export.mkdir(parents=True)
        (export / 'report.json').write_text(json.dumps({
            'format': 'occ3d-vla-pseudo-v1', 'dataset_id': 'vla', 'frame_count': 1, 'scene_count': 1,
        }))
        (export / 'annotations.json').write_text(json.dumps({'scene_infos': {'scene_0002': {}}}))
        generator.runs[export.name] = {'status': 'completed', 'config': {'dataset_id': second}}
        with patch.object(generator, '_schedule_occ3d') as schedule:
            generator.package_occ3d({'source_dataset_id': export.name})
        self.assertEqual(schedule.call_args.args[-1], ('--media-root', str(self.datasets / 'second')))
