"""Dynamic densification changes only the restored object geometry."""
import unittest
from copy import deepcopy

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_generator import _fuse_scene_points, _vote_returns, _voxelize_frame
from tasks.nuscenes_sam3.python.occ3d_modules import farthest_point_indices, module_config, validate_min_depth
from tasks.nuscenes_sam3.python.occ3d_voxels import FREE, visibility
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

    @staticmethod
    def sampling_frame():
        # Two tracked pedestrians, a bicycle and two untracked classes in one cell.
        labels = np.array([11, 11, 11, 7, 7, 7, 2, 255, 255], np.uint8)
        owner = np.array([0, 0, 0, 1, 1, 2, 0, 0, 0])
        xyz = np.array([[x, .5, .5] for x in [1.5, 2.5, 3.5, .1, .5, .6, .7, .8, .9]])
        return dict(xyz=xyz, labels=labels, source_labels=np.array([2, 2, 2, 9, 9, 9, 11, 10, 11]),
                    source_dynamic=labels == 255, owner=owner, mutable_zone=owner > 0,
                    unlabeled=np.zeros(len(labels), bool), scene_to_ego=np.eye(4), local={},
                    boxes=[dict(track_id=i, object_cloud_pose=np.eye(4)) for i in (1, 2)])

    def test_split_sampling_preserves_instances_classes_and_original_indices(self):
        for mode, expected in [('voxel', [4, 5, 6, 7, 8]), ('keep', [3, 4, 5, 6, 7, 8])]:
            with self.subTest(mode=mode):
                raw = self.sampling_frame()
                rec = deepcopy(raw)
                opts = dict(fps=True, fps_points=2, dynamic_sampling=mode, dynamic_voxel_size=1.)
                bg, templates, stats = _fuse_scene_points([rec], 'all_static', False, opts)
                self.assertEqual(len(bg[0]), 2)
                self.assertEqual(stats['sampled_points'], 2 + len(expected))
                idx = rec['sample_indices']
                self.assertEqual(sorted(idx[rec['dynamic']]), expected)
                for key in ('xyz', 'labels', 'owner', 'source_labels', 'source_dynamic', 'unlabeled', 'mutable_zone'):
                    np.testing.assert_array_equal(rec[key], raw[key][idx])
                for track in (1, 2):
                    np.testing.assert_allclose(templates[track][0], rec['xyz'][rec['owner'] == track])

    def test_voxel_sampling_below_static_budget_and_legacy_vote_veto(self):
        rec = self.sampling_frame()
        full = rec['xyz']
        opts = dict(fps=True, fps_points=50, dynamic_voxel_size=1., legacy_occupancy_vote=True, occupancy_vote=True)
        _fuse_scene_points([rec], 'all_static', False, opts)
        self.assertNotIn(3, rec['sample_indices'])  # x=.1 was removed by voxel sampling.
        np.testing.assert_array_equal(_vote_returns(rec, full, False), full)
        measured = _vote_returns(rec, full, True)
        np.testing.assert_array_equal(measured, full[3:])
        labels = np.full((8, 1, 1), 11, np.uint8)
        votes = np.ones_like(labels, bool)
        result = visibility(labels, votes, rec['xyz'], [0, .5, .5], [], (0, .4, .4), .2,
                            voted_free=votes, full_frame_returns=measured, occlusion=False)
        self.assertEqual(result['semantics'][0, 0, 0], 11)
        self.assertEqual(result['semantics'][7, 0, 0], FREE)

    def test_global_and_disabled_sampling_keep_original_behavior(self):
        rec = self.sampling_frame()
        full = rec['xyz']
        _fuse_scene_points([rec], 'all_static', False, {'fps': False, 'fps_points': 1})
        self.assertNotIn('sample_indices', rec)
        _fuse_scene_points([rec], 'all_static', False, {'fps': True, 'fps_points': 3, 'dynamic_sampling': 'global'})
        np.testing.assert_array_equal(rec['sample_indices'], farthest_point_indices(full, 3))
        self.assertIsNone(_vote_returns(rec, full, True))

    def test_sampling_parameters(self):
        for bad in (0, -1, True, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                module_config({'dynamic_voxel_size': bad})
        with self.assertRaises(ValueError):
            module_config({'dynamic_sampling': 'random'})
        for bad in (-1, 6, False, '0.2', float('nan')):
            with self.assertRaises(ValueError):
                validate_min_depth(bad)
        self.assertEqual(validate_min_depth(0), 0.)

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
