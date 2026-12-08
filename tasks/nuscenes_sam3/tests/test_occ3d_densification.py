"""Dynamic densification changes only the restored object geometry."""
import unittest
from copy import deepcopy

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_generator import _fuse_scene_points, _voxelize_frame
from tasks.nuscenes_sam3.python.occ3d_modules import module_config
from tasks.nuscenes_sam3.python.occ3d_pipeline import _parser as nuscenes_parser
from tasks.nuscenes_sam3.python.occ3d_vla_pipeline import _parser as vla_parser


class DynamicDensificationTests(unittest.TestCase):
    def test_switch_keeps_background_and_current_dynamic_points(self):
        def frame(center, local_x, background):
            pose = np.eye(4)
            pose[:3, 3] = [center, .5, .5]
            return {
                'xyz': np.array([[center + local_x, .5, .5], [background, .5, .5]]),
                'labels': np.array([4, 11], np.uint8),
                'source_dynamic': np.array([True, False]),
                'owner': np.array([1, 0]), 'mutable_zone': np.array([True, False]),
                'boxes': [{'track_id': 1, 'object_cloud_pose': pose}],
                'local': {1: (np.array([[local_x, 0, 0]]), np.array([4], np.uint8))},
                'scene_to_ego': np.eye(4),
            }

        original = [frame(2.5, 0, .5), frame(5.5, 1, 1.5)]
        outputs = []
        for enabled in (True, False):
            frames = deepcopy(original)
            options = {} if enabled else {'dynamic_densification': False}
            background, templates, _ = _fuse_scene_points(frames, 'all_static', False, options)
            self.assertEqual(len(templates), int(enabled))
            np.testing.assert_array_equal(background[0], np.array([[.5, .5, .5], [1.5, .5, .5]]))
            votes = np.ones((8, 1, 1), dtype=bool)
            _, occupancy, allowed_votes = _voxelize_frame(background, frames[0], templates, (0, 0, 0),
                                                          (8, 1, 1), 1., voted_free=votes)
            self.assertFalse(allowed_votes[2, 0, 0])  # Current dynamic evidence remains protected.
            outputs.append(np.flatnonzero(occupancy).tolist())
        self.assertEqual(outputs, [[0, 1, 2, 3], [0, 1, 2]])

    def test_module_defaults_validation_and_worker_args(self):
        self.assertTrue(module_config({})['dynamic_densification'])
        with self.assertRaises(ValueError):
            module_config({'dynamic_densification': 'false'})
        for factory, version in ((nuscenes_parser, 'v1.0-mini'), (vla_parser, 'vla')):
            args = ['--dataset-dir', '.', '--version', version, '--scenes', 'scene', '--samples', '1',
                    '--classes-file', 'classes.txt', '--box-model-root', '.', '--output-dir', 'out',
                    '--work-dir', 'work']
            self.assertTrue(factory().parse_args(args).dynamic_densification)
            self.assertFalse(factory().parse_args([*args, '--no-dynamic-densification']).dynamic_densification)
