"""Per-class association gates and kinematic predictions."""
import unittest

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_cross_camera import Sam3IdTracker
from tasks.nuscenes_sam3.python.occ3d_kinematics import predict_xy, tracking_profiles


class KinematicsTests(unittest.TestCase):
    def test_fast_car_and_distance_override(self):
        for limit, expected in [(20.75, [1, 1, 1, 1]), (3., [1, 2, 3, 4])]:
            profiles = tracking_profiles({5: 'car'}, {'car': {'max_distance_m': limit, 'model': 'bicycle'}})
            tracker = Sam3IdTracker(profiles)
            ids = []
            for i in range(4):
                box = dict(class_id=5, class_name='car', detector_class_name='car',
                           center_scene=[7.3*i, 0., .6], camera_keys=[('rear', 5, 0)])
                tracker.update([box], i*500000, i)
                ids.append(box['track_id'])
            self.assertEqual(ids, expected)

    def test_prediction_and_time_scaled_gate(self):
        from tasks.nuscenes_sam3.python.occ3d_kinematics import association_cost
        profile = dict(max_distance_m=8., model='single_integrator')
        history = [dict(lidar_timestamp_us=0, center_scene=[0., 0., 0.])]
        self.assertIsNone(association_cost(history, 250000, [6., 0.], 'car', profile, True))
        self.assertIsNotNone(association_cost(history, 500000, [8., 0.], 'car', profile, True))
        history.append(dict(lidar_timestamp_us=500000, center_scene=[7., 0., 0.]))
        self.assertIsNone(association_cost(history, 1000000, [2., 0.], 'car', profile, True))
        self.assertIsNotNone(association_cost(history, 1000000, [14., 0.], 'car', profile, False))
        self.assertIsNone(association_cost(history, 1500000, [21., 3.], 'car', profile, False))

    def test_model_selection_and_detector_association(self):
        from tasks.nuscenes_sam3.python.object_tracking import SceneTracker
        from tasks.nuscenes_sam3.python.occ3d_anchor import box_corners
        from tasks.nuscenes_sam3.python.occ3d_motion import smooth_tracks
        for model, tag in [('single_integrator', 'cv_kf_rts'), ('bicycle', 'bicycle_ekf_rts')]:
            profiles = {'car': dict(max_distance_m=12., model=model)}
            tracker = SceneTracker(profiles)
            frames = []
            for i in range(8):
                center = np.array([7.*i, 0., 1.])
                box = dict(class_id=5, detector_class_name='car', class_name='car', center_scene=center.tolist(),
                           corners_scene=box_corners(center, [4., 2., 1.5], 0.).tolist(), camera_keys=[('cam', 5, 0)])
                tracker.update([box], i*500000, i)
                frames.append(dict(boxes=[box], timestamp_us=i*500000))
            self.assertEqual(len(tracker.tracks()), 1)
            smooth_tracks(frames, tracker.tracks(), profiles)
            for frame in frames:
                state, = frame['motion_states']
                self.assertEqual(state['model'], tag)
                self.assertAlmostEqual(state['speed_m_s'], 14., delta=1.)

    def test_bicycle_jacobian(self):
        from tasks.nuscenes_sam3.python.occ3d_motion import _transition
        state = np.array([1., 2., .7, 9., .4, .15])
        _, jac, q = _transition(state, .4, True, 2.7)
        self.assertGreaterEqual(np.linalg.eigvalsh(q).min(), -1e-12)
        numeric = np.column_stack([(_transition(state+d, .4, True, 2.7)[0] -
                                    _transition(state-d, .4, True, 2.7)[0]) / 2e-6 for d in np.eye(6)*1e-6])
        np.testing.assert_allclose(jac, numeric, atol=1e-7)

    def test_turn_prediction(self):
        angles = np.arange(4) * .2
        xy = np.column_stack((12*np.sin(angles), -12*np.cos(angles)))
        history = [dict(center_scene=p.tolist(), lidar_timestamp_us=i*500000) for i, p in enumerate(xy[:3])]
        straight = predict_xy(history, 1500000, 'car', 'single_integrator')
        arc = predict_xy(history, 1500000, 'car', 'bicycle')
        np.testing.assert_allclose(straight, 2*xy[2] - xy[1])
        np.testing.assert_allclose(arc, xy[3], atol=.01)
