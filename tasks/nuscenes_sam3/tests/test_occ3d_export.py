"""Regression tests for Occ3D export media paths."""
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.request import urlopen
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_generator import (
    CLASSES, PREVIEW_FORMAT, _digest, export, grid_config,
)
from tasks.nuscenes_sam3.python.occ3d_package import package_export
from tasks.nuscenes_sam3.python.occ3d_ui import Occ3DGenerator
from tasks.nuscenes_sam3.python.generator_ui import handler_class


class Occ3dExportTests(unittest.TestCase):
    def test_camera_links_match_annotations_for_vla_and_nuscenes(self):
        for dataset_id in ('vla', 'nuscenes'):
            with self.subTest(dataset_id=dataset_id), TemporaryDirectory() as tmp:
                root = Path(tmp)
                dataset = root / 'dataset'
                preview = root / 'preview'
                preview.mkdir()
                grid = grid_config((0, 0, 0), (1, 1, 1), 1)
                labels = np.zeros(grid['shape'], dtype=np.uint8)
                archive = preview / 'labels.npz'
                np.savez(archive, semantics=labels, mask_lidar=labels, mask_camera=labels)
                frames = []
                expected = []
                for i, scene in enumerate(('scene_0002', 'scene_0003')):
                    token = f'frame_{i}'
                    camera_token = f'camera_{i}'
                    name = 'same.png' if dataset_id == 'vla' else f'image_{i}.jpg'
                    image = dataset / scene / name
                    image.parent.mkdir(parents=True)
                    image.write_bytes(scene.encode())
                    lidar = {'token': f'lidar_{i}', 'channel': 'front', 'path': f'{scene}/scan.bin'}
                    (dataset / lidar['path']).touch()
                    lidar_fields = {'lidar_sensors': [lidar], 'timestamp_ns': i} if dataset_id == 'vla' else {'lidar': lidar}
                    frames.append({'scene': scene, 'token': token, 'timestamp_us': i,
                                   'motion_states': [{'track_id': 4, 'observed': bool(i), 'speed_m_s': 1.25}],
                                   'npz': archive.name, 'sha256': _digest(archive), 'ego_pose': {},
                                   'camera_sensor': {camera_token: {
                                       'channel': 'CAM_FRONT',
                                       'source_path': image.relative_to(dataset).as_posix(),
                                       'img_path': f'imgs/CAM_FRONT/{name}',
                                   }}, **lidar_fields})
                    export_name = f'{scene}__{name}' if dataset_id == 'vla' else name
                    expected.append((camera_token, image, f'imgs/CAM_FRONT/{export_name}'))
                manifest = {'format': PREVIEW_FORMAT, 'status': 'completed', 'dataset_id': dataset_id,
                            'grid': grid, 'dataset_root': str(dataset), 'train_split': [], 'val_split': [],
                            'frames': frames, 'classes': CLASSES, 'options': {}}
                (preview / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                out = root / 'export'

                export(preview, out)

                annotations = json.loads((out / 'annotations.json').read_text(encoding='utf-8'))
                for frame, (camera_token, source, expected_path) in zip(frames, expected):
                    scene, token = frame['scene'], frame['token']
                    info = annotations['scene_infos'][scene][token]
                    self.assertEqual(info['motion_states'], frame['motion_states'])
                    self.assertEqual(info['gt_path'], f'gts/{scene}/{token}/labels.npz')
                    self.assertEqual(info['camera_sensor'][camera_token]['img_path'], expected_path)
                    link = out / expected_path
                    self.assertTrue(link.is_symlink())
                    self.assertEqual(link.resolve(strict=True), source.resolve(strict=True))

                archive_path = root / 'release.zip'
                package_export(out, archive_path, media_root=dataset)
                with ZipFile(archive_path) as archive:
                    names = set(archive.namelist())
                    self.assertIn('annotations.json', names)
                    self.assertIn('report.json', names)
                    self.assertIn('gts/scene_0002/frame_0/labels.npz', names)
                    self.assertTrue(all(path in names for _, _, path in expected))
                    self.assertEqual(archive.read(expected[0][2]), expected[0][1].read_bytes())
                    packaged_report = json.loads(archive.read('report.json'))
                    self.assertEqual(packaged_report['sensor_media'], 'embedded_files')
                    self.assertNotIn('source_preview', packaged_report)
                    for info in archive.infolist():
                        self.assertFalse((info.external_attr >> 16) & 0o170000 == 0o120000)

    def test_packaging_rejects_broken_links_and_existing_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'dataset'
            output.mkdir()
            annotations = {'scene_infos': {'scene': {'frame': {
                'gt_path': 'gts/scene/frame/labels.npz',
                'camera_sensor': {'camera': {'img_path': 'imgs/CAM_FRONT/frame.png'}},
                'lidar_sensors': [{'path': 'lidar/front.bin'}],
            }}}}
            report = {'format': 'occ3d-vla-pseudo-v1', 'dataset_id': 'vla', 'frame_count': 1,
                      'scene_count': 1, 'source_preview': '/private/path'}
            (output / 'report.json').write_text(json.dumps(report), encoding='utf-8')
            (output / 'annotations.json').write_text(json.dumps(annotations), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Missing file or broken'):
                package_export(output, root / 'broken.zip')
            (output / 'gts/scene/frame').mkdir(parents=True)
            (output / 'gts/scene/frame/labels.npz').touch()
            (output / 'imgs/CAM_FRONT').mkdir(parents=True)
            (output / 'imgs/CAM_FRONT/frame.png').touch()
            (output / 'lidar').mkdir()
            (output / 'lidar/front.bin').touch()
            media_root = root / 'allowed_media'
            media_root.mkdir()
            outside = root / 'outside.png'
            outside.write_bytes(b'outside')
            image = output / 'imgs/CAM_FRONT/frame.png'
            image.unlink()
            image.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, 'outside the configured dataset'):
                package_export(output, root / 'escape.zip', media_root=media_root)
            self.assertFalse((root / 'escape.zip').exists())
            existing = root / 'existing.zip'
            existing.touch()
            with self.assertRaises(FileExistsError):
                package_export(output, existing)

    def test_ui_lists_completed_exports_and_schedules_with_dataset_boundary(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            exports = root / 'exports'
            raw = root / 'raw'
            raw.mkdir()
            dataset = exports / 'export_001'
            dataset.mkdir(parents=True)
            (dataset / 'report.json').write_text(json.dumps({
                'format': 'occ3d-vla-pseudo-v1', 'dataset_id': 'vla', 'frame_count': 1, 'scene_count': 1,
            }), encoding='utf-8')
            (dataset / 'annotations.json').write_text(json.dumps({
                'scene_infos': {'scene_0001': {'frame_0001': {}}},
            }), encoding='utf-8')
            generator = object.__new__(Occ3DGenerator)
            generator.occ3d_dataset_root = exports
            generator.dataset_roots = {'vla': raw}
            generator.output_root = root / 'jobs'
            generator.output_root.mkdir()
            generator.lock = threading.RLock()
            generator.runs = {}

            self.assertEqual(generator.occ3d_exports(), [{
                'id': 'export_001', 'dataset_id': 'vla', 'frames': 1, 'scenes': 1,
            }])
            with patch.object(generator, '_schedule_occ3d', return_value='scheduled') as schedule:
                self.assertEqual(generator.package_occ3d({'source_dataset_id': 'export_001'}), 'scheduled')
            self.assertEqual(schedule.call_args.args[:3], ('package', 'export_001', dataset))
            self.assertEqual(schedule.call_args.args[4:], (1, ('--media-root', str(raw.resolve()))))
            with patch.object(generator, '_schedule', side_effect=lambda run, command: run):
                exported = generator._schedule_occ3d('export', 'preview_001', dataset, {'scenes': []}, 1)
                packaged = generator._schedule_occ3d('package', 'export_001', dataset, {'scenes': []}, 1)
            self.assertEqual(Path(exported['output_dir']), exports / exported['id'])
            self.assertEqual(Path(packaged['output_dir']), generator.output_root / packaged['id'] / 'output')
            self.assertIn(str(Path(exported['output_dir'])), exported['command'])
            self.assertIn(str(Path(packaged['output_dir']) / 'package.zip'), packaged['command'])
            with self.assertRaises(ValueError):
                generator.package_occ3d({'source_dataset_id': '../outside'})

    def test_package_download_streams_zip_as_attachment(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'package.zip'
            contents = b'published dataset contents' * 100_000
            archive.write_bytes(contents)
            generator = type('PackageResultFixture', (), {
                'runs': {'package_001': {'kind': 'occ3d_package'}},
                'result_path': lambda self, identifier, relative: archive,
            })()
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler_class(generator, occ3d_only=True))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urlopen(f'http://127.0.0.1:{server.server_port}/results/package_001/package.zip') as response:
                    self.assertEqual(response.headers['Content-Disposition'], 'attachment; filename="package.zip"')
                    self.assertEqual(int(response.headers['Content-Length']), len(contents))
                    self.assertEqual(response.read(), contents)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
