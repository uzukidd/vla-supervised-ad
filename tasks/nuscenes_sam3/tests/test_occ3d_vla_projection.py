"""Regression tests for VLA LiDAR-to-camera semantic routing."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tasks.nuscenes_sam3.python.occ3d_generator import OCC3D_COLORS
from tasks.nuscenes_sam3.python.occ3d_vla_data import VlaScene
from tasks.nuscenes_sam3.python.occ3d_vla_pipeline import _preview_cameras, _projection_rows, _segment_frame


class VlaCameraRoutingTests(unittest.TestCase):
    def test_extra_scans_only_go_to_matching_side_cameras(self):
        slices = {'right': slice(0, 2), 'front': slice(2, 3), 'back': slice(3, 5), 'left': slice(5, 8)}
        expected = {'front': [2], 'rear': [3, 4], 'left_front': [5, 6, 7, 2], 'right_front': [0, 1, 2],
                    'left_rear': [5, 6, 7, 3, 4], 'right_rear': [0, 1, 3, 4]}
        for camera, indices in expected.items():
            self.assertEqual(_projection_rows(camera, slices, True).tolist(), indices)

    def test_camera_segmentation_and_overlay_use_only_the_paired_scan(self):
        self.check_projection(False, [3, 1, 4, 2], (1, 2, 3, 4, 2, 3))

    def test_side_projection_uses_nearest_return_across_both_scans(self):
        # All scans overlap: front and back win on the left; right wins on the right.
        self.check_projection(True, [3, 1, 4, 0], (1, 1, 3, 4, 4, 3))

    def test_near_depth_cutoff_matches_semantics_and_preview(self):
        # The front scan is at 0.5 m, visible by default but not at the strict cutoff.
        self.check_projection(False, [3, 1, 4, 2], (1, 2, 3, 4, 2, 3), near=True)
        self.check_projection(False, [3, 0, 4, 2], (None, 2, 3, 4, 2, 3), near=True, min_depth=.5)

    def check_projection(self, enabled, expected_labels, overlay_classes, *, near=False, **options):
        cameras = ('front', 'left_front', 'right_front', 'rear', 'left_rear', 'right_rear')
        sensors = ('right', 'front', 'back', 'left')  # Ensure the code uses names, not tuple position.
        identity = np.eye(4)
        intrinsic = np.array([[1., 0., 4.], [0., 1., 4.], [0., 0., 1.]])
        clouds = {name: np.array([[0, 0, i + 2, 0]], dtype=np.float32) for i, name in enumerate(sensors)}
        if near:
            clouds['front'][0, 2] = .5
        scene = VlaFixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sample = SimpleNamespace(token='frame', ego_to_scene=identity, lidars=tuple(
                SimpleNamespace(name=name, lidar_to_ego=identity) for name in sensors), cameras=tuple(
                SimpleNamespace(name=name, path=root / name, intrinsic=intrinsic, camera_to_ego=identity,
                                timestamp_ns=0, receive_timestamp_ns=0, header_timestamp_ns=0,
                                source_intrinsic=intrinsic, source_distortion=np.zeros(4), model='fisheye')
                for name in cameras))
            for camera in sample.cameras:
                camera.path.touch()
            masks = root / 'sam3' / 'frame'
            masks.mkdir(parents=True)
            (root / 'preview_images').mkdir()
            names = dict(enumerate(('unassigned', 'road', 'sidewalk', 'terrain', 'manmade', 'vegetation', 'other_flat')))
            lookup = np.arange(256, dtype=np.uint8)
            # All points land on pixel (4,4). Without pairing the nearest scan
            # would consume the other sensors' observations from every camera.
            def predict(image, categories, **kwargs):
                return np.full((8, 8), np.asarray(image)[0, 0, 0], np.uint8), []

            with patch('tasks.nuscenes_sam3.python.occ3d_vla_data._pointcloud',
                       side_effect=lambda scan: clouds[scan.name].copy()):
                _segment_frame(scene, sample, SimpleNamespace(predict=predict), [], names, masks, True,
                               side_projection=enabled, **options)
                xyz, _ = scene.load_lidar(sample)
                merged, _, slices = scene.load_lidar(sample, with_slices=True)
            np.testing.assert_array_equal(merged, xyz)
            labels = np.load(masks / 'labels.npy', allow_pickle=False)
            self.assertEqual(labels.tolist(), expected_labels)
            record = {'token': 'frame', 'sample': sample, 'boxes': []}
            _, views, _ = _preview_cameras(root, scene, record, names, lookup, root / 'sam3', root, False,
                                           xyz[:, :3], labels, slices, side_projection=enabled, **options)
            for view, expected_class in zip(views, overlay_classes, strict=True):
                with Image.open(root / view['points_src']) as image:
                    expected = ((0, 0, 0, 0) if expected_class is None else
                                (*bytes.fromhex(OCC3D_COLORS[expected_class][1:]), 230))
                    self.assertEqual(image.getpixel((4, 4)), expected)


class VlaFixture:
    load_lidar = VlaScene.load_lidar

    def load_camera(self, camera):
        names = ('front', 'left_front', 'right_front', 'rear', 'left_rear', 'right_rear')
        return np.full((8, 8, 3), names.index(camera.name) + 1, np.uint8)
