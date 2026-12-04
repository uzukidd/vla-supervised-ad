"""Regression tests for per-cell temporal votes and dynamic occupancy protection."""
import unittest

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_generator import _voxelize_frame
from tasks.nuscenes_sam3.python.occ3d_grid import grid_config
from tasks.nuscenes_sam3.python.occ3d_voting import scene_free_votes
from tasks.nuscenes_sam3.python.occ3d_voxels import FREE, visibility


class ObservedFrameVoteTests(unittest.TestCase):
    def test_only_hits_and_traversals_count_toward_threshold(self):
        grid = grid_config((0, 0, 0), (5, 2, 1), 1.)
        identity = np.eye(4)
        origin = np.array([.5, .5, .5])
        through = (origin, np.array([[4.5, .5, .5]]))
        hit = (origin, np.array([[2.5, .5, .5]]))
        observed = [[through, through], [through], [hit, through]]
        frames = observed + [[] for _ in range(7)]

        def vote(source, percent):
            return scene_free_votes(source, [identity], len(source), grid, percent).free

        # Cell 2 gets two free votes and one hit, even though other frames
        # never observe it and one frame has overlapping sensor returns.
        actual = vote(frames, 60.)
        self.assertTrue(actual[2, 0, 0])
        np.testing.assert_array_equal(actual, vote(observed, 60.))
        self.assertFalse(vote(frames, 70.)[2, 0, 0])
        # Cell 4 gets hits only and the other row is never observed.
        self.assertFalse(vote(frames, 0.)[4, 0, 0])
        self.assertFalse(vote(frames, 0.)[:, 1, 0].any())
        self.assertFalse(vote([[through], [hit], []], 50.)[2, 0, 0])


class DynamicFreeVoteTests(unittest.TestCase):
    def test_votes_protect_current_points_and_restored_templates(self):
        # Scene origin is shifted relative to the output ego grid. The moving
        # object contributes a current point at x=2.5 and templates at x=1.5 and 3.5.
        scene_to_ego = np.eye(4)
        scene_to_ego[0, 3] = -10
        pose = np.eye(4)
        pose[:3, 3] = (13.5, .5, .5)
        record = {
            'xyz': np.array([[12.5, .5, .5], [13.5, .5, .5], [14.5, .5, .5]]),
            'labels': np.array([255, 4, 11], np.uint8),
            'owner': np.array([0, 1, 0]), 'dynamic': np.array([True, True, False]),
            'boxes': [{'track_id': 1, 'object_cloud_pose': pose}], 'scene_to_ego': scene_to_ego,
        }
        scene_cloud = (
            np.array([[12.5, .5, .5], [12.6, .5, .5], [14.5, .5, .5]]),
            np.array([11, 11, 11], np.uint8),
        )
        templates = {1: (np.array([[0., 0., 0.], [-2., 0., 0.], [1.5, 0., 0.]]), np.array([4, 4, 4], np.uint8))}
        lower, upper = (0, 0, 0), (5, 1, 1)
        votes = np.ones((5, 1, 1), bool)
        args = (scene_cloud, record, templates, lower, upper, 1.)
        semantics, occupied, protected = _voxelize_frame(*args, voted_free=votes)
        self.assertTrue(votes.all())
        # x=2 has dynamic but unlabelled evidence; static wins the class vote.
        # x=4 is static only; the template point on the upper bound is outside.
        self.assertEqual(protected.ravel().tolist(), [True, False, False, False, True])
        self.assertEqual(semantics.ravel().tolist(), [0, 4, 11, 4, 11])

        returns = record['xyz'] + scene_to_ego[:3, 3]
        for occlusion in (False, True):
            with self.subTest(occlusion=occlusion):
                result = visibility(semantics, occupied, returns, [.5, .5, .5], [], lower, 1.,
                                    occlusion=occlusion, voted_free=protected, include_occupied_mask=True)
                self.assertEqual(result['semantics'].ravel().tolist(), [FREE, 4, 11, 4, FREE])
                self.assertEqual(result['occupied_mask'].ravel().tolist(), [False, True, True, True, False])
                self.assertTrue(result['mask_lidar'][4, 0, 0])
        unchanged_semantics, unchanged_occupied, no_votes = _voxelize_frame(*args)
        self.assertIsNone(no_votes)
        np.testing.assert_array_equal(unchanged_semantics, semantics)
        np.testing.assert_array_equal(unchanged_occupied, occupied)
