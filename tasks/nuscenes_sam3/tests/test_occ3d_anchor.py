"""Single-frame anchor fitting and its SAM3 observation/export boundary."""
import json
import unittest

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_anchor import (
    ANCHORS_LWH, box_corners, fit_anchor_box, fit_visible_car, refine_aligned_center,
)
from tasks.nuscenes_sam3.python.occ3d_cross_camera import associate_boxes, merge_views
from tasks.nuscenes_sam3.python.occ3d_generator import _viewer_frame_objects
from tasks.nuscenes_sam3.python.occ3d_motion import smooth_tracks


def support(size, degrees=0.):
    x, y, z = np.asarray(size) / 2
    corners = np.array([[i, j, k] for i in (-x, x) for j in (-y, y) for k in (-z, z)])
    a = np.deg2rad(degrees)
    corners[:, :2] = corners[:, :2] @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    return np.repeat(corners + [14., -5., 2.], 4, axis=0).astype(np.float32)


def group(points, name):
    return {'name': name, 'rows': np.arange(len(points)), 'cid': 2, 'score': .8,
            'views': [{'key': ('front', 2, 4)}]}


class AnchorTests(unittest.TestCase):
    def test_all_templates_and_corner_order(self):
        for name in ('bike', 'pedestrian', 'car'):
            for size in ANCHORS_LWH[name]:
                for angle in (0., 32.32, 89., 134., 179.5):
                    with self.subTest(name=name, size=size, angle=angle):
                        box = fit_anchor_box(support(size, angle), name)
                        self.assertEqual(box['size_lwh_m'], list(size))
                        self.assertEqual(box['point_coverage'], 1.)
                        self.assertAlmostEqual(np.sin(box['box_yaw_rad'] - np.deg2rad(angle)), 0., places=4)
                        np.testing.assert_allclose(box['center_scene'], [14., -5., 2.], atol=1e-5)
                        corners = np.asarray(box['corners_scene'])
                        edges = corners[[1, 3, 4]] - corners[0]
                        np.testing.assert_allclose(edges @ edges.T, np.diag(np.square(size)), atol=1e-6)
                        self.assertGreater(np.linalg.det(edges), 0.)
                        np.testing.assert_allclose(corners.mean(0), box['center_scene'])

    def test_sparse_and_outlying_returns(self):
        xyz = np.column_stack((np.ones(15), np.full(15, 2.), np.linspace(0, 1., 15)))
        for name in ('person', 'bicycle', 'motorcycle'):
            box = fit_anchor_box(xyz, name)
            self.assertEqual(box['box_yaw_rad'], 0.)
            self.assertEqual(box['size_lwh_m'], list(ANCHORS_LWH[name][1]))
        medium = ANCHORS_LWH['bike'][1]
        xyz = np.vstack((support(np.asarray(medium) * .95, 37.), [60., -30., 25.]))
        box = fit_anchor_box(xyz, 'bike')
        self.assertAlmostEqual(box['point_coverage'], 32 / 33)
        np.testing.assert_allclose(box['center_scene'], [14., -5., 2.], atol=1e-5)
        self.assertEqual(box['size_lwh_m'], list(medium))
        for invalid in (np.empty((0, 3)), [[0., 1., np.nan]], [[1., 2.]]):
            with self.assertRaises(ValueError):
                fit_anchor_box(invalid, 'bike')

    def test_offset_search_recovers_dense_support(self):
        dense = np.repeat(support((.76, .62, 1.66)), 2, axis=0)
        xyz = np.vstack((dense, np.tile([14.8, -5., 2.], (4, 1))))
        box = fit_anchor_box(xyz, 'pedestrian')
        # The unshifted support midpoint is x=14.21, missing a whole side.
        self.assertAlmostEqual(box['center_scene'][0], 14., delta=.025)
        self.assertAlmostEqual(box['point_coverage'], 64 / 68)

    def test_car_search_recovers_center_beyond_bike_range(self):
        points = support((4.5, 1.8, 1.52))
        # Two stray returns shift the trimmed X midpoint by 1.375 m.
        xyz = np.vstack((points, [[19., -5., 2.], [19., -5., 2.]]))
        box = fit_anchor_box(xyz, 'car')
        self.assertEqual(box['size_lwh_m'], list(ANCHORS_LWH['car'][1]))
        np.testing.assert_allclose(box['center_scene'], [14., -5., 2.], atol=.1)
        self.assertAlmostEqual(box['point_coverage'], len(points) / len(xyz))

    def test_parallel_cars_keep_separate_tracks_after_camera_merge(self):
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import Sam3IdTracker

        tracker = Sam3IdTracker()
        points = support(ANCHORS_LWH['car'][1], 45.)
        for frame in range(3):
            clouds, views = [], []
            for lane in (0, 1):
                for cam, offset in [('front', 0.), ('left_front', .8)]:
                    along = frame * .6 + offset
                    across = lane * 2.4
                    shift = np.array([along - across, along + across, 0.]) / np.sqrt(2)
                    rows = np.arange(len(points)) + len(clouds) * len(points)
                    clouds.append(points + shift)
                    views.append(dict(name='car', key=(cam, 5, lane), rows=rows, score=.9,
                                      timestamp_ns=frame * 500_000_000))
            xyz = np.vstack(clouds)
            groups = merge_views(views, xyz)
            boxes = associate_boxes(groups, [], xyz)
            tracker.update(boxes, frame * 500_000, frame)
            self.assertEqual(len(boxes), 2)
            for box in boxes:
                self.assertEqual(len(box['camera_keys']), 2)
                self.assertEqual({key[2] for key in box['camera_keys']}, {box['track_id'] - 1})
        self.assertEqual(len(tracker.tracks()), 2)

    def test_bev_iou_merges_disjoint_scans_and_refits_union(self):
        for name, distance in [('pedestrian', .30), ('bicycle', .65), ('motorcycle', .65), ('car', 1.6)]:
            with self.subTest(name=name):
                points = support(ANCHORS_LWH[name][1], 45.)
                shift = np.array([1., 1., 0.]) * distance / np.sqrt(2)
                xyz = np.vstack((points, points + shift))
                views = [dict(name=name, key=(cam, 1, 0), score=.9, timestamp_ns=0,
                              rows=np.arange(len(points)) + i * len(points))
                         for i, cam in enumerate(('rear', 'left_rear'))]
                merged, = merge_views(views, xyz)
                self.assertEqual(len(merged['views']), 2)
                np.testing.assert_array_equal(merged['rows'], np.arange(len(xyz)))
                box, = associate_boxes([merged], [], xyz)
                self.assertEqual(box['center_scene'], fit_anchor_box(xyz, name)['center_scene'])
                self.assertEqual(len(box['camera_keys']), 2)

    def test_bev_iou_rejects_incompatible_views_and_lateral_neighbors(self):
        points = support(ANCHORS_LWH['bicycle'][1], 45.)
        first = dict(name='bicycle', key=('rear', 3, 0), rows=np.arange(len(points)),
                     score=.9, timestamp_ns=0)
        second = dict(first, key=('left_rear', 3, 1), rows=first['rows'] + len(points))
        # Rotated boxes have little overlap across their short axes, even
        # though their enclosing axis-aligned rectangles overlap strongly.
        for changes, shift in [({}, [-.4, .4, 0.]), ({}, [.3, .3, .5]),
                               ({'name': 'motorcycle', 'key': ('left_rear', 7, 1)}, [.3, .3, 0.]),
                               ({'key': ('rear', 3, 1)}, [.3, .3, 0.]),
                               ({'timestamp_ns': 100_000_001}, [.3, .3, 0.])]:
            with self.subTest(changes=changes, shift=shift):
                xyz = np.vstack((points, points + shift))
                self.assertEqual(len(merge_views([first, dict(second, **changes)], xyz)), 2)

    def test_other_classes_and_detector_priority(self):
        xyz = support((1.8, .7, 1.7), 45.)
        for name in ('truck', 'bus', 'trailer', 'construction_vehicle', 'vehicle'):
            box, = associate_boxes([group(xyz, name)], [], xyz)
            self.assertNotIn('box_yaw_rad', box)
            np.testing.assert_allclose(box['corners_scene'][0], xyz.min(0))
        for name, detected in [('bike', 'bicycle'), ('car', 'car')]:
            view = group(xyz, name)
            detector = dict(class_name=detected, point_indices=list(range(len(xyz))), yaw_rad=.3)
            self.assertEqual(associate_boxes([view], [detector], xyz), [])
            self.assertIs(view['box'], detector)
            self.assertEqual(detector['yaw_rad'], .3)

    def test_path_alignment_uses_smoothed_speed_and_preserves_raw_boxes(self):
        for name in ('pedestrian', 'bike', 'car'):
            for speed in (0., .1, 1.5):
                with self.subTest(name=name, speed=speed):
                    xyz = support(ANCHORS_LWH[name][1], -35.)
                    raw, = associate_boxes([group(xyz, name)], [], xyz)
                    original = np.asarray(raw['corners_scene'])
                    frames = []
                    direction = np.array([-.6, .8, 0.])
                    for i in range(9):
                        shift = direction * speed * i * .5
                        box = dict(raw, track_id=1, center_scene=(raw['center_scene'] + shift).tolist(),
                                   corners_scene=(original + shift).tolist())
                        frames.append(dict(timestamp_us=i * 500000, boxes=[], scene_to_ego=np.eye(4),
                                           observed_clusters=[] if i == 4 else [box]))
                    smooth_tracks(frames, [dict(track_id=1, detector_class_name=name)])
                    for i, frame in enumerate(frames):
                        viewer = _viewer_frame_objects(frame)
                        state, = viewer['motion_states']
                        self.assertEqual(state['observed'], i != 4)
                        self.assertIsNone(state['body_yaw_rad'])
                        if speed < .2:
                            self.assertIsNone(state['motion_yaw_rad'])
                            self.assertEqual(state['box_yaw_rad'], raw['box_yaw_rad'])
                        else:
                            self.assertEqual(state['box_yaw_rad'], state['motion_yaw_rad'])
                            edge = np.subtract(state['corners_scene'][1], state['corners_scene'][0])
                            np.testing.assert_allclose(edge / np.linalg.norm(edge), direction, atol=1e-5)
                        if i != 4:
                            self.assertEqual(viewer['boxes'][0]['box_yaw_rad'], raw['box_yaw_rad'])

    def test_aligned_center_uses_only_owned_returns_and_preserves_rts_path(self):
        for name in ('pedestrian', 'bike', 'car'):
            size = ANCHORS_LWH[name][1]
            for speed in (0., .1, 1.5):
                with self.subTest(name=name, speed=speed):
                    original = support(size, -35.)
                    raw, = associate_boxes([group(original, name)], [], original)
                    frames = []
                    for i in range(7):
                        shift = np.array([0., i * speed * .5, 0.])
                        box = dict(raw, track_id=1, center_scene=(raw['center_scene'] + shift).tolist(),
                                   corners_scene=(raw['corners_scene'] + shift).tolist())
                        points = support(size, 90.) + shift
                        xyz = np.vstack((points + [.11, 0., 0.], np.tile(points - [.11, 0., 0.], (3, 1))))
                        frames.append(dict(timestamp_us=i * 500000, boxes=[], observed_clusters=[] if i==3 else [box],
                                           xyz=xyz, owner=np.repeat([1, 2], [len(points), len(points)*3])))
                    track = dict(track_id=1, detector_class_name=name)
                    smooth_tracks(frames, [track])
                    for i, frame in enumerate(frames):
                        state, = frame['motion_states']
                        rts = state['rts_center_scene']
                        self.assertEqual(track['rts_observations'][i]['center_scene'], rts)
                        correction = np.subtract(state['center_scene'], rts)
                        if speed < .2 or i == 3:
                            np.testing.assert_array_equal(correction, 0.)
                        else:
                            self.assertAlmostEqual(correction[0], .11, places=4)
                            self.assertEqual(correction[2], 0.)
                            self.assertEqual(state['box_yaw_rad'], state['motion_yaw_rad'])
                            np.testing.assert_allclose(state['size_lwh_m'], size)
                        np.testing.assert_allclose(np.mean(state['corners_scene'], axis=0), state['center_scene'])

    def test_center_refinement_ignores_sparse_returns_and_isolated_outliers(self):
        size = ANCHORS_LWH['bike'][1]
        center = np.array([14., -5., 2.])
        points = support(size)
        for cloud in (points, points[:8] + [.1, .1, 0.], np.vstack((points, [14., -4.55, 2.])),
                      points + [0., .1, 3.], points + [10., 10., 0.]):
            np.testing.assert_array_equal(refine_aligned_center(cloud, center, size, 0.), center)

    def test_same_l_corner_gives_two_placements_without_rotating_to_course(self):
        points = np.array([[x, y, z] for t in np.linspace(.1, 1.5, 12) for z in (-.35, .35)
                           for x, y in [(-.7, .7-t), (-.7+t, .7)]])
        angle = np.deg2rad(24.)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        center = np.array([12., -4., 1.])
        cloud = center + points @ rotation.T
        sensor = center + rotation @ [-8., 8., .3]
        for degrees, expected, long_axis in [(8, [1.75, -.25, 0], 0), (188, [1.75, -.25, 0], 0),
                                             (81, [.25, -1.75, 0], 1)]:
            with self.subTest(course=degrees):
                fitted, yaw, count = fit_visible_car(cloud, sensor, center, [5., 2., 2.], angle + np.deg2rad(degrees))
                self.assertEqual(count, 2)
                np.testing.assert_allclose((fitted - center) @ rotation, expected, atol=1e-6)
                self.assertAlmostEqual(np.sin(yaw - angle - long_axis * np.pi/2), 0., places=6)
        self.assertIsNone(fit_visible_car(cloud, sensor, center, [5., 2., 2.], angle + np.pi/4))

    def test_single_visible_face_fits_even_with_full_coverage(self):
        size = np.array(ANCHORS_LWH['car'][2])
        center = np.array([14., -5., 2.])
        angle = .93
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        for axis in (0, 1):
            for sign in (-1, 1):
                with self.subTest(axis=axis, sign=sign):
                    local = np.array([[sign * .36, y, z] for y in np.linspace(-.75, .75, 15)
                                      for z in np.linspace(-.5, .5, 6)])
                    local[0, 0] = sign * .65  # isolated return nearer to the sensor
                    local[:, [0, 1]] = local[:, [axis, 1 - axis]]
                    normal = sign * rotation[:, axis]
                    points = center + local @ rotation.T
                    corrected, yaw, count = fit_visible_car(points, center + normal * 8, center, size, angle)
                    self.assertEqual(count, 1)
                    np.testing.assert_allclose(corrected, center + (.36 + .05 - size[axis]/2) * normal, atol=.015)

    def test_oblique_edges_separate_two_faces_and_ignore_roof(self):
        rear = [[-1.4, y, z] for y in np.linspace(-.85, .55, 16) for z in np.linspace(-.5, .5, 9)]
        side = [[x, .65, z] for x in np.linspace(-1.3, 2., 34) for z in np.linspace(-.5, .5, 9)]
        roof = [[x, y, .9] for x in np.linspace(-1.4, 2., 27) for y in np.linspace(-.85, .65, 15)]
        cloud = np.array(rear + side + roof)
        corrected, yaw, count = fit_visible_car(cloud, [-8., 6., .3], np.zeros(3), [5., 2., 2.], 0.)
        self.assertEqual(count, 2)
        np.testing.assert_allclose(corrected, [1.05, -.3, 0.], atol=.001)

    def test_visible_face_rejects_weak_or_occluded_planes_and_coverage_loss(self):
        plane = np.array([[-.3, y, z] for y in np.linspace(-.8, .8, 12) for z in np.linspace(-.5, .5, 5)])
        line = np.column_stack((np.full(20, -.3), np.linspace(-.8, .8, 20), np.linspace(-.5, .5, 20)))
        # A far-side cluster in the excluded vertical fringe must still count for coverage.
        fringe = np.tile([-2., 0., -.9], (5, 1))
        spread = plane + np.linspace(-1, 1, len(plane))[:, None] * [1, 0, 0]
        for cloud, origin in [(plane[:10], [-8, 0, 0]), (line, [-8, 0, 0]), (plane, [0, 0, 0]),
                              (plane, [-4, 0, 150]), (np.vstack((plane, fringe)), [-8, 0, 0]),
                              (spread, [-8, 0, 0])]:
            self.assertIsNone(fit_visible_car(cloud, origin, np.zeros(3), [5, 2, 2], 0.))

    def test_refilter_uses_fitted_centers_and_keeps_raw_observations_and_gaps(self):
        frames = []
        size = [5., 2., 2.]
        rear = np.array([[-.35, y, z] for y in np.linspace(-.8, .65, 10) for z in (-.4, .4)])
        side = np.array([[x, .7, z] for x in np.linspace(-.25, 2., 10) for z in (-.4, .4)])
        for i in range(7):
            center = np.array([i, 0., 1.])
            box = dict(track_id=1, source='sam3_lidar', box_yaw_rad=1.5, center_scene=center.tolist(),
                       corners_scene=box_corners(center, size, 1.5).tolist())
            cloud = np.vstack((rear, np.tile([-2., 0., 0.], (60, 1)), side)) + center
            frames.append(dict(timestamp_us=i*500000, boxes=[], observed_clusters=[] if i==3 else [box],
                               xyz=cloud, owner=np.repeat([1, 2, 1], [20, 60, 20]),
                               lidar_scans_scene=[(80, center + [-7, 0, 0]), (100, center + [0, 6, 0])]))
        track = dict(track_id=1, detector_class_name='car')
        smooth_tracks(frames, [track])
        from tasks.nuscenes_sam3.python.occ3d_motion import _filter
        expected = [dict(source='sam3_lidar', center_scene=[i+2.1, -.25, 1.]) if i != 3 else None
                    for i in range(7)]
        forward, smooth = _filter(np.arange(7)*.5, expected, True)
        for i, frame in enumerate(frames):
            state, = frame['motion_states']
            self.assertEqual(state['rts_center_scene'], track['rts_observations'][i]['center_scene'])
            np.testing.assert_allclose(state['filtered_center_scene'], forward[i][0][:3], atol=1e-6)
            np.testing.assert_allclose(state['rts_center_scene'], smooth[i][0][:3], atol=1e-6)
            self.assertIsNone(state['body_yaw_rad'])
            if i == 3:
                self.assertNotIn('fitted_center_scene', state)
                self.assertEqual(state['center_scene'], state['rts_center_scene'])
            else:
                self.assertEqual(state['fitted_face_count'], 2)
                np.testing.assert_allclose(state['fitted_center_scene'], expected[i]['center_scene'])
                self.assertEqual(state['raw_center_scene'], [i, 0., 1.])
                np.testing.assert_allclose(state['center_scene'], [i + 2.1, -.25, 1.], atol=1e-5)
                np.testing.assert_allclose(np.mean(state['corners_scene'], axis=0), state['center_scene'])

    def test_viewer_and_motion_keep_axis_separate_from_heading(self):
        xyz = support(ANCHORS_LWH['bike'][1], -35.)
        box, = associate_boxes([group(xyz, 'bike')], [], xyz)
        self.assertNotIn('yaw_rad', box)
        box['track_id'] = 1
        frame = dict(timestamp_us=0, boxes=[], observed_clusters=[box], scene_to_ego=np.eye(4))
        smooth_tracks([frame], [dict(track_id=1, detector_class_name='bike')])
        viewer = _viewer_frame_objects(frame)
        json.dumps(viewer, allow_nan=False)
        state, = viewer['motion_states']
        self.assertIsNone(state['body_yaw_rad'])
        self.assertEqual(state['box_yaw_rad'], box['box_yaw_rad'])
        self.assertEqual(viewer['boxes'][0]['point_coverage'], 1.)
        np.testing.assert_allclose(viewer['boxes'][0]['corners_ego'], state['corners_scene'])
