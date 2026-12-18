"""Regression checks for scene-space motion, missing frames and real angular units."""
from copy import deepcopy
import json
import unittest

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_motion import SIGNS, _angle, _filter, _transition, smooth_tracks
from tasks.nuscenes_sam3.python.occ3d_generator import _viewer_frame_objects


def box(x, y=0., yaw=None, height=1.7, tid=1):
    center = np.array([x, y, .85])
    result = dict(track_id=tid, center_scene=center.tolist(), score=.9, source='sam3_lidar',
                  corners_scene=(center + SIGNS * [.3, .25, height / 2]).tolist())
    if yaw is not None:
        result.update(yaw_rad=yaw, source='bevfusion_detection')
    return result


def run(times, boxes, category='pedestrian'):
    frames = [dict(timestamp_us=int(round(t * 1e6)), scene_to_ego=np.eye(4), boxes=[],
                   observed_clusters=[] if b is None else [b]) for t, b in zip(times, boxes, strict=True)]
    tracks = [dict(track_id=1, detector_class_name=category, observations=[])]
    original = deepcopy(boxes)
    smooth_tracks(frames, tracks)
    assert boxes == original
    json.dumps([_viewer_frame_objects(f) for f in frames], allow_nan=False)
    return [f['motion_states'][0] if f['motion_states'] else None for f in frames]


class MotionTests(unittest.TestCase):
    def test_rts_reduces_noise_and_uses_future_data(self):
        times = np.arange(28) * .5
        truth = np.stack((1.2 * times, -.5 * times), axis=1)
        noisy = truth + np.random.default_rng(42).normal(0, .2, truth.shape)
        states = run(times, [box(x, y) for x, y in noisy])
        def error(key):
            return np.mean((np.array([s[key][:2] for s in states]) - truth)**2)
        self.assertLess(error('center_scene'), error('filtered_center_scene'))
        self.assertLess(error('center_scene'), error('raw_center_scene'))
        self.assertAlmostEqual(np.median([s['speed_m_s'] for s in states]), 1.3, delta=.13)
        self.assertIsNone(states[4]['body_yaw_rad'])
        self.assertEqual(states[-1]['center_scene'], states[-1]['filtered_center_scene'])
        self.assertNotEqual(states[0]['center_scene'], states[0]['filtered_center_scene'])

    def test_irregular_sampling_short_gap_and_partial_box(self):
        states = run([0, .3, .7, 1.2, 1.8, 2.2], [box(0), box(.3), None, box(1.2, height=.5), box(1.8), box(2.2)])
        self.assertFalse(states[2]['observed'])
        self.assertIsNone(states[2]['raw_center_scene'])
        self.assertAlmostEqual(states[2]['center_scene'][0], .7, delta=.04)
        self.assertAlmostEqual(states[3]['speed_m_s'], 1., delta=.05)
        self.assertAlmostEqual(states[3]['size_lwh_m'][2], 1.7)
        self.assertAlmostEqual(states[3]['raw_size_lwh_m'][2], .5)

    def test_no_extrapolation_across_long_gaps_or_repeated_times(self):
        states = run([0, .5, 1., 3., 3., 3.5], [None, box(0), None, box(20), box(25), None])
        for i in (0, 2, 5):
            self.assertIsNone(states[i])
        for i in (1, 3, 4):
            self.assertIsNone(states[i]['speed_m_s'])
        self.assertEqual(states[4]['segment'], 2)

    def test_ctrv_jacobian_and_straight_limit(self):
        for rate in [0., 1e-8, -.4, .7]:
            state = np.array([1., 2., 0., 4., .4, rate])
            _, f, _ = _transition(state, .47, True)
            delta = np.eye(6) * 1.e-6
            numeric = np.column_stack([(_transition(state+d, .47, True)[0] -
                                        _transition(state-d, .47, True)[0]) / 2e-6 for d in delta])
            np.testing.assert_allclose(f, numeric, atol=1e-7)

    def test_ctrv_turn_wraps_across_pi_and_keeps_covariance_psd(self):
        times = np.arange(21) * .4
        angle = 2.8 + .25 * times
        boxes = [box(16 * np.sin(t), -16 * np.cos(t), _angle(t)) for t in angle]
        states = run(times, boxes, 'car')
        _, smooth = _filter(times, boxes, True)
        for i in range(3, 20):
            self.assertEqual(states[i]['model'], 'ctrv_ekf_rts')
            self.assertLess(abs(_angle(states[i]['body_yaw_rad'] - angle[i])), .08)
            self.assertAlmostEqual(states[i]['speed_m_s'], 4., delta=.1)
            self.assertAlmostEqual(states[i]['yaw_rate_rad_s'], .25, delta=.05)
            self.assertGreaterEqual(np.linalg.eigvalsh(smooth[i][1]).min(), -1e-10)

    def test_position_only_vehicle_and_stationary_or_reversing(self):
        times = np.arange(10)*.5
        moving = run(times, [box(2., 4*t) for t in times], 'vehicle')
        self.assertAlmostEqual(moving[5]['motion_yaw_rad'], np.pi / 2, places=4)
        self.assertIsNone(moving[5]['body_yaw_rad'])
        stopped = run(times, [box(2., 0., .4) for _ in times], 'truck')
        self.assertIsNone(stopped[4]['motion_yaw_rad'])
        self.assertAlmostEqual(stopped[4]['speed_m_s'], 0.)
        reversing = run(times, [box(-t, 0., 0.) for t in times], 'car')
        self.assertAlmostEqual(abs(reversing[4]['motion_yaw_rad']), np.pi)
        self.assertAlmostEqual(reversing[4]['body_yaw_rad'], 0.)

    def test_scene_frame_is_independent_of_ego_motion_and_ids(self):
        frames = [dict(timestamp_us=i*500000, boxes=[box(1), box(i, tid=2)], observed_clusters=[],
                       scene_to_ego=np.eye(4)) for i in range(6)]
        for i, frame in enumerate(frames):
            frame['scene_to_ego'][0, 3] = -i
        tracks = [dict(track_id=i, detector_class_name='person', observations=[]) for i in (1, 2)]
        smooth_tracks(frames, tracks)
        self.assertEqual(frames[3]['motion_states'][0]['speed_m_s'], 0.)
        self.assertAlmostEqual(frames[3]['motion_states'][1]['speed_m_s'], 2., delta=.08)
        self.assertEqual(tracks[0]['observations'], [])
        self.assertEqual(len(tracks[1]['rts_observations']), len(frames))
