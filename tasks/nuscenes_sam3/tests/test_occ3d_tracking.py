"""SAM 3 session lifecycle, scene-scoped IDs and LiDAR-backed multi-view observations."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from tasks.nuscenes_sam3.python.object_pointclouds import ObjectPointClouds
from tasks.nuscenes_sam3.python.object_tracking import SceneTracker
from tasks.nuscenes_sam3.python.occ3d_cross_camera import (
    _foreground, associate_boxes, instance_summary, merge_views,
)
from tasks.nuscenes_sam3.python.occ3d_generator import _track_frame_points, _fuse_scene_points, _voxelize_frame
from tasks.nuscenes_sam3.python.occ3d_sam3_video import _track_sequence, instances, track_camera, tracking_classes


class FakePredictor:
    def __init__(self):
        self.closed = 0

    def handle_request(self, request):
        if request['type'] == 'start_session':
            self.images = request['resource_path']
            return {'session_id': 'test'}
        if request['type'] == 'close_session':
            self.closed += 1
        return {'outputs': {}}

    def handle_stream_request(self, request):
        for i in reversed(range(len(self.images))):
            yield {'frame_index': i, 'outputs': {'out_obj_ids': np.array([0]), 'out_probs': np.array([.9]),
                                                 'out_binary_masks': np.asarray(self.images[i])[None, :, :, 0] > 100}}


def obs(cam, local, ids, name='pedestrian', timestamp=0):
    return dict(key=(cam, 9, local), name=name, rows=np.array(ids), timestamp_ns=timestamp, score=.9)


def cloud(center=0):
    return np.column_stack((center + np.linspace(-.15, .15, 40), np.zeros(40), np.linspace(.1, 1.7, 40)))


class SamTrackingTests(unittest.TestCase):
    def test_jpg_sequence_ids_zero_masks_and_session_cleanup(self):
        predictor = FakePredictor()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            samples = []
            for i in range(2):
                path = folder / f'{i}.jpg'
                Image.new('RGB', (13, 8), 'white' if i else 'black').save(path)
                (folder / str(i)).mkdir()
                camera = SimpleNamespace(name='left_rear', width=13, path=path)
                samples.append(SimpleNamespace(token=str(i), cameras=[camera]))
            def load(cam):
                with Image.open(cam.path) as im:
                    return np.array(im)
            scene = SimpleNamespace(samples=samples, name='scene', load_camera=load)
            classes = {9: 'pedestrian'}
            track_camera(predictor, scene, 'left_rear', classes, folder)
            self.assertEqual(predictor.closed, 1)
            self.assertFalse(list(instances(folder, samples[0], camera, classes)))
            key, _, _, mask = next(instances(folder, samples[1], camera, classes))
            self.assertEqual(key, ('left_rear', 9, 0))
            self.assertEqual(mask.shape, (8, 13))
            self.assertTrue(mask.all())
        predictor.handle_stream_request = lambda _: iter(())
        with self.assertRaisesRegex(RuntimeError, '0 of 2'):
            list(_track_sequence(predictor, [1, 2], 'person'))
        self.assertEqual(predictor.closed, 2)

    def test_nuscenes_pose_time_order_and_original_return_ids(self):
        from tasks.nuscenes_sam3.python.occ3d_sam3_video import NuVideoScene
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import (
            Sam3IdTracker, attach_video_tracks, project_instances,
        )
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pose = {'translation': [100., 0., 0.], 'rotation': [1., 0., 0., 0.]}
            camera_pose = np.eye(4)
            camera_pose[0, 3] = 100.5
            channel = 'CAM_FRONT'
            frames = [dict(sample_token=str(i), lidar_token=str(i), lidar_timestamp=i) for i in (2, 1)]
            Image.new('RGB', (160, 90), 'white').save(folder / 'image.jpg')
            raw = dict(filename='image.jpg', width=160, height=90)
            ds = SimpleNamespace(root=folder, channels={i: {channel: raw} for i in '12'},
                tables={'sample_data': {i: {'ego_pose_token': 'pose'} for i in '12'}, 'ego_pose': {'pose': pose}},
                cameras=lambda t: [dict(camera=channel, timestamp=int(t) + 20, camera_to_global=camera_pose,
                                         intrinsic=np.array([[90., 0, 80], [0, 90., 45], [0, 0, 1.]]))])
            scene = NuVideoScene(ds, dict(scene='scene-0061', frames=frames))
            self.assertEqual([s.token for s in scene.samples], ['1', '2'])
            sample = scene.samples[0]
            self.assertEqual(sample.cameras[0].timestamp_ns, 21000)
            self.assertEqual(sample.cameras[0].camera_to_ego[0, 3], .5)
            for s in scene.samples:
                (folder / s.token).mkdir()
            classes = {9: 'pedestrian'}
            track_camera(FakePredictor(), scene, channel, classes, folder)
            xyz = np.column_stack((np.linspace(.3, .7, 30), np.linspace(-.48, .48, 30), np.linspace(1.9, 2.3, 30)))
            direct = np.zeros(len(xyz), np.uint8)
            views = project_instances(sample, xyz, None, direct, folder, classes, side_projection=False, min_depth=1.)
            groups = merge_views(views, xyz)
            self.assertEqual(len(groups), 1)
            tracked = _track_frame_points(xyz, direct, [], classes, np.arange(256, dtype=np.uint8),
                                          ObjectPointClouds(classes), Sam3IdTracker(), 1, 0, video_groups=groups)
            keep = np.r_[False, np.ones(len(xyz), bool), False]
            attach_video_tracks(tracked, views, groups, classes, folder, sample, keep=keep)
            ids = np.load(folder / '1/track_ids.npy')
            np.testing.assert_array_equal(ids[keep], tracked['owner'])
            self.assertTrue((ids[~keep] == 0).all())
            self.assertEqual(tracked['sam3_instances'][0]['global_id'], 1)

    def test_selected_video_prompts_merge_overlaps_and_protect_foreground(self):
        from shared.python.sam3 import Category
        from tasks.nuscenes_sam3.python.occ3d_sam3_video import fused_camera_mask, video_semantics

        class Prompts(FakePredictor):
            def handle_request(self, request):
                if request['type'] == 'add_prompt':
                    self.prompt = request['text']
                    self.seen.append(self.prompt)
                return super().handle_request(request)

            def handle_stream_request(self, request):
                for i in (1, 0):
                    m = np.zeros((1, 4, 13), bool)
                    x, end, score = {'road': (0, 8, .98), 'truck': (4, 9, .8), 'van': (5, 10, .9),
                                     'person': (9, 11, .95)}[self.prompt]
                    m[:, :, x:end] = True
                    yield {'frame_index': i, 'outputs': {'out_obj_ids': [0], 'out_probs': [score], 'out_binary_masks': m}}

        predictor = Prompts()
        predictor.seen = []
        categories = [Category(1, 'road', ('road',)), Category(2, 'vehicle', ('truck', 'van')),
                      Category(3, 'pedestrian', ('person',))]
        names = {c.id: c.name for c in categories}
        camera = SimpleNamespace(name='CAM_FRONT', width=13, height=4)
        samples = [SimpleNamespace(token=str(i), cameras=[camera]) for i in range(2)]
        scene = SimpleNamespace(samples=samples, name='test', load_camera=lambda _: np.zeros((4, 13, 3), np.uint8))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for sample in samples:
                (folder / sample.token).mkdir()
            track_camera(predictor, scene, camera.name, {2: 'vehicle'}, folder,
                         categories=[categories[1], categories[2]])
            self.assertEqual(predictor.seen, ['truck', 'van'])
            self.assertEqual(predictor.closed, 2)
            for sample in samples:
                raw = np.zeros((4, 13), np.uint8)
                raw[:, 0] = 3
                raw[:, -1] = 1
                video = video_semantics(folder, sample, camera)
                fused = fused_camera_mask(raw, folder, sample, camera, names)
                np.testing.assert_array_equal(fused[0], [3, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 1])
                self.assertEqual(raw[0, 5], 0)
                from tasks.nuscenes_sam3.python.occ3d_generator import _camera_overlay
                from tasks.nuscenes_sam3.python.semantic_schema import palette_for
                palette = palette_for(names)
                result = _camera_overlay(Image.new('RGB', (13, 4)), fused, None, names, {'video_palette': palette}, None)
                np.testing.assert_array_equal(np.array(result)[0, 5], palette[2] // 2)
                tracks = list(instances(folder, sample, camera, {2: 'vehicle'}))
                self.assertEqual(len(tracks), 1)
                np.testing.assert_array_equal(tracks[0][3], video == 2)
                from tasks.nuscenes_sam3.python.occ3d_cross_camera import project_instances
                camera.intrinsic = np.eye(3)
                camera.camera_to_ego = np.eye(4)
                camera.timestamp_ns = 0
                xyz = np.array([[4., 4., 2.], [12., 4., 2.], [20., 4., 2.], [24., 4., 2.]])
                direct = np.array([0, 1, 0, 1], np.uint8)
                project_instances(sample, xyz, None, direct, folder, {2: 'vehicle'}, side_projection=False,
                                  min_depth=1., semantic_names=names)
                np.testing.assert_array_equal(direct, [0, 2, 0, 1])

    def test_static_and_custom_classes_have_local_ids_without_moving_boxes(self):
        from shared.python.sam3 import Category
        from tasks.nuscenes_sam3.python.occ3d_sam3_video import video_semantics
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import project_instances
        from unittest.mock import patch
        categories = [Category(1, 'road', ('road', 'paved street')), Category(2, 'vehicle', ('car',)),
                      Category(3, 'MySign', ('blue sign',))]
        names = {c.id: c.name for c in categories}
        cam = SimpleNamespace(name='CAM_FRONT', width=13, height=4, intrinsic=np.eye(3),
                              camera_to_ego=np.eye(4), timestamp_ns=0)
        samples = [SimpleNamespace(token=str(i), cameras=[cam]) for i in range(2)]
        scene = SimpleNamespace(samples=samples, name='test', load_camera=lambda _: np.full((4, 13, 3), 255, np.uint8))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for sample in samples:
                (folder / sample.token).mkdir()
            for cid in (1, 3):
                classes = tracking_classes(names[cid], names)
                predictor = FakePredictor()
                with patch.object(predictor, 'handle_request', wraps=predictor.handle_request) as calls:
                    track_camera(predictor, scene, cam.name, classes, folder, categories=categories)
                    texts = [call.args[0]['text'] for call in calls.call_args_list if 'text' in call.args[0]]
                    self.assertEqual(texts, list(categories[cid - 1].prompts))
                for sample in samples:
                    self.assertTrue((video_semantics(folder, sample, cam) == cid).all())
                    self.assertEqual(len(list(instances(folder, sample, cam, classes))), 1)
                    xyz = np.array([[x*2., y*2., 2.] for x in range(2, 11) for y in (1.5, 2.5)])
                    direct = np.zeros(len(xyz), np.uint8)
                    views = project_instances(sample, xyz, None, direct, folder, classes, side_projection=False,
                                              min_depth=1., semantic_names=names)
                    self.assertTrue((direct == cid).all())
                    self.assertEqual(views[0]['key'], (cam.name, cid, 0))
                    self.assertGreaterEqual(len(views[0]['rows']), 12)
                    self.assertEqual(merge_views(views, xyz), [])

            # Road-only prompts still produce instance masks, but may not overwrite object semantics.
            track_camera(FakePredictor(), scene, cam.name, {1:'road', 3:'mysign'}, folder,
                         categories=categories, instance_only={1})
            for sample in samples:
                self.assertTrue((video_semantics(folder, sample, cam) == 3).all())
                self.assertEqual(len(list(instances(folder, sample, cam, {1:'road'}))), 1)

    def test_fused_camera_pixel_labels_are_used_before_multiview_voting(self):
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import project_instances
        from tasks.nuscenes_sam3.python.occ3d_sam3_video import load_fused_mask
        cameras = [SimpleNamespace(name=channel, width=8, height=8, intrinsic=np.eye(3), camera_to_ego=np.eye(4))
                   for channel in ('first', 'second')]
        sample = SimpleNamespace(token='key', cameras=cameras)
        names = {0: 'unassigned', 1: 'sidewalk', 2: 'bike', 3: 'road'}
        xyz = np.array([[4., 4., 2.], [6., 6., 2.], [8., 8., 2.]])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / sample.token).mkdir()
            for camera in cameras:
                mask = np.zeros((8, 8), np.uint8)
                if camera.name == 'second':
                    mask[2, 2] = 2
                    mask[3, 3] = 3
                Image.fromarray(mask).save(folder / 'key' / f'video_{camera.name}_class_ids.png')
            direct = np.zeros(3, np.uint8)
            project_instances(sample, xyz, None, direct, folder, {}, side_projection=False, min_depth=1.,
                              semantic_names=names, original_mask=lambda _: np.ones((8, 8), np.uint8))
            # A video foreground hit wins. Conflicting static labels use the first view on a tie.
            np.testing.assert_array_equal(direct, [2, 1, 1])
            np.testing.assert_array_equal(load_fused_mask(folder, sample, cameras[1]).diagonal()[2:5], [2, 3, 1])

    def test_native_bike_wins_over_background_without_inventing_an_occ_subtype(self):
        from tasks.nuscenes_sam3.python.occ3d_generator import _capture_source, _source_preview
        from tasks.nuscenes_sam3.python.occ3d_grid import grid_config
        from tasks.nuscenes_sam3.python.semantic_schema import palette_for
        names = {0: 'unassigned', 1: 'sidewalk', 2: 'bike'}
        grid = grid_config((0, 0, 0), (3, 1, 1), 1.)
        xyz = np.array([[.1, .2, .3], [.2, .2, .3], [1.2, .2, .3], [2.2, .2, .3]])
        rec = dict(xyz=xyz, source_labels=np.array([2, 1, 2, 1], np.uint8),
                   labels=np.array([255, 13, 6, 13], np.uint8), dynamic=np.array([True, False, True, False]),
                   owner=np.array([23, 0, 24, 0]), boxes=[], scene_to_ego=np.eye(4), video_palette=palette_for(names))
        _capture_source(rec, xyz, names, grid)
        cloud = (np.repeat(xyz, 8, axis=0), np.full(32, 13, np.uint8))
        sem, _, _ = _voxelize_frame(cloud, rec, {}, grid['lower'], grid['upper'], 1.)
        np.testing.assert_array_equal(sem.ravel(), [0, 6, 13])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frames' / 'key'
            path.mkdir(parents=True)
            viewer, picture = {}, {}
            fields = _source_preview(rec, viewer, path, names, np.array([255, 13, 255]), picture)
            self.assertEqual(viewer['native_ids'], [2])
            with np.load(Path(tmp) / fields['sam3_semantics']) as archive:
                np.testing.assert_array_equal(archive['point_class_ids'], rec['source_labels'])
                np.testing.assert_array_equal(archive['source_class_ids'], [2, 2, 1])
                self.assertEqual(archive['class_names'][2], 'bike')

    def test_class_validation(self):
        names = {0:'unassigned', 2:'road', 4:'vehicle', 9:'pedestrian'}
        self.assertEqual(tracking_classes('pedestrian, vehicle', names), {9:'pedestrian',4:'vehicle'})
        self.assertEqual(tracking_classes('road', names), {2:'road'})
        for bad in ('unassigned', 'dog', 'vehicle,vehicle', '', None):
            with self.assertRaises(ValueError):
                tracking_classes(bad, names)

    def test_background_and_flat_road_are_not_part_of_near_person(self):
        xyz = np.vstack((cloud(), cloud(5)))
        depths = np.repeat([.6, 5.], 40)
        np.testing.assert_array_equal(_foreground(xyz, np.arange(80), depths, 'pedestrian'), np.arange(40))
        xyz[:, 2] = 0
        self.assertEqual(len(_foreground(xyz, np.arange(80), depths, 'pedestrian')), 0)

    def test_union_never_merges_same_camera_or_class_conflicts(self):
        xyz = cloud()
        views = [obs('left', 1, range(20)), obs('left', 2, range(20, 40)), obs('rear', 1, range(40))]
        groups = merge_views(views, xyz)
        self.assertTrue(all(len(g['views']) <= 2 for g in groups))
        a = obs('left', 0, range(20))
        for b in (obs('rear', 0, range(20, 40), name='car'), obs('rear', 0, range(20, 40), timestamp=200000000)):
            self.assertEqual(len(merge_views([a, b], xyz)), 2)
        self.assertEqual(merge_views([obs('left', 5, [])], xyz), [])

    def test_camera_handoff_and_no_box_do_not_fabricate_a_template(self):
        tracker = SceneTracker()
        names = {0:'unassigned', 9:'pedestrian'}
        lookup = np.full(256, 255, np.uint8)
        lookup[9] = 7
        for step, cameras in enumerate([['left_front'], ['left_front','left_rear'], ['left_rear']]):
            xyz = cloud(step * .2)
            views = [obs(camera, int(camera == 'left_front'), range(40)) for camera in cameras]
            groups = merge_views(views, xyz)
            record = _track_frame_points(xyz, np.zeros(40, np.uint8), [], names, lookup, ObjectPointClouds(names),
                                         tracker, step * 500000, step, video_groups=groups)
            record.update(xyz=xyz, scene_to_ego=np.eye(4))
            self.assertTrue((record['owner'] == 1).all())
            self.assertTrue(all(o['global_id'] == 1 for o in instance_summary(views, groups)))
            bg, templates, _ = _fuse_scene_points([record], 'all_static', False, {'fps':True})
            self.assertFalse(templates)
            self.assertEqual(len(bg[0]), 0)
            sem, _, _ = _voxelize_frame(bg, record, templates, (-1,-1,0), (2,1,2), .1)
            self.assertIn(7, sem)
        self.assertEqual(len(tracker.tracks()), 1)
        self.assertEqual(len(tracker.tracks()[0]['observations']), 3)

    def test_disabled_detector_skips_inference_and_kalman_with_or_without_video(self):
        from unittest.mock import patch
        from tasks.nuscenes_sam3.python import occ3d_vla_pipeline as vla
        from tasks.nuscenes_sam3.python import object_tracking
        sample = SimpleNamespace(token='frame', timestamp_ns=0, ego_to_scene=np.eye(4))
        sample.ego_to_scene[:3, 3] = [5., 1., 0.]
        origins = np.repeat([[1., 0., 2.], [-1., 0., 1.]], [16, 24], axis=0)
        slices = {'front': slice(0, 16), 'rear': slice(16, 40)}
        scene = SimpleNamespace(name='test', samples=[sample], load_lidar=lambda *a, **kw: (cloud(), origins, slices))
        lookup = np.full(256, 255, np.uint8)
        lookup[9] = 7
        views = [obs('left_front', 0, range(40)), obs('left_rear', 1, range(40))]
        with TemporaryDirectory() as tmp, patch.object(vla, '_detect_frame', side_effect=AssertionError), \
                patch.object(object_tracking, 'SceneTracker', side_effect=AssertionError), \
                patch.object(vla, 'project_instances', return_value=views):
            folder = Path(tmp)
            (folder / 'frame').mkdir()
            np.save(folder / 'frame/labels.npy', np.full(40, 9, np.uint8))
            for enabled in (True, False):
                work = folder / str(enabled)
                records, tracks = vla._scene_records(scene, None, {0:'unassigned', 9:'pedestrian'}, lookup,
                                                    folder, work, video_classes={9:'pedestrian'} if enabled else None)
                self.assertFalse(list(work.iterdir()))
                self.assertEqual(len(tracks), int(enabled))
                self.assertTrue((records[0]['owner'] == int(enabled)).all())
                self.assertTrue((records[0]['labels'] == 7).all())
                self.assertFalse(records[0]['boxes'])
                if enabled:
                    stops, sensors = zip(*records[0]['lidar_scans_scene'])
                    self.assertEqual(stops, (16, 40))
                    np.testing.assert_allclose(sensors, [[6., 1., 2.], [4., 1., 1.]])
                    self.assertEqual([o['global_id'] for o in records[0]['sam3_instances']], [1, 1])

    def test_sam3_without_kalman_preserves_view_handoff_and_rejects_jumps(self):
        from tasks.nuscenes_sam3.python.occ3d_cross_camera import Sam3IdTracker
        tracker = Sam3IdTracker()
        for i, (x, cams) in enumerate([(0, ['front']), (.3, ['front', 'left']), (.5, ['left']),
                                       (.9, ['rear']), (20, ['rear'])]):
            xyz = cloud(x)
            groups = merge_views([obs(c, int(c == 'left'), range(40)) for c in cams], xyz)
            boxes = associate_boxes(groups, [], xyz)
            tracker.update(boxes, i * 500000, i)
            self.assertEqual(boxes[0]['track_id'], 1 if i < 4 else 2)
        self.assertEqual([len(t['observations']) for t in tracker.tracks()], [4, 1])

    def test_real_box_takes_precedence_and_motion_gate_rejects_teleport(self):
        tracker = SceneTracker()
        for i, distance in enumerate([0, .1, 20]):
            xyz = cloud(distance)
            groups = merge_views([obs('left', 0, range(40))], xyz)
            if i == 0:
                boxes = associate_boxes(groups, [], xyz)
                boxes[0].update(source='bevfusion_detection', point_indices=list(range(40)))
                self.assertFalse(associate_boxes(groups, boxes, xyz))
            else:
                boxes = associate_boxes(groups, [], xyz)
            tracker.update(boxes, i*500000, i)
            self.assertEqual(boxes[0]['track_id'], 1 if i < 2 else 2)

    def test_two_people_crossing_prefer_consistent_local_ids(self):
        tracker = SceneTracker()
        for i, positions in enumerate([(-.3, .3), (.05, -.05)]):
            boxes = []
            for local, center in enumerate(positions):
                xyz = cloud(center)
                groups = merge_views([obs('left', local, range(40))], xyz)
                boxes.extend(associate_boxes(groups, [], xyz))
            tracker.update(boxes, i*500000, i)
            self.assertEqual([b['track_id'] for b in boxes], [1, 2])
