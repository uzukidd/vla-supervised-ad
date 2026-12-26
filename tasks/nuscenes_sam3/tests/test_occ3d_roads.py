"""Road IDs use existing semantic occupancy, never add or flatten geometry."""
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_roads import RoadLayer, _associate, _spread
from tasks.nuscenes_sam3.python.occ3d_sam3_video import road_classes


def view(cam, local, rows, cid=12):
    return dict(key=(cam, cid, local), score=.8, rows=np.array(rows))


def frame(xyz, views, cid=12):
    n = len(xyz)
    return dict(xyz=np.asarray(xyz, np.float32), source_labels=np.full(n, cid, np.uint8),
                labels=np.full(n, 11, np.uint8), owner=np.zeros(n, np.int32), road_views=views,
                source_dynamic=np.zeros(n, bool), mutable_zone=np.zeros(n, bool), scene_to_ego=np.eye(4))


class RoadTests(unittest.TestCase):
    def setUp(self):
        self.lookup = np.full(256, 255, np.uint8)
        self.lookup[12] = 11
        self.grid = dict(lower=[0, 0, 0], upper=[10, 4, 4], shape=[10, 4, 4], resolution=1.)
        self.labels = dict(semantics=np.full((10, 4, 4), 11, np.uint8), occupied_mask=np.ones((10, 4, 4), bool))
        self.points = [[i+.1, .1, .1] for i in range(10)]

    def test_validates_static_prompts(self):
        names = {0:'unassigned', 2:'road', 5:'car', 9:'left_path'}
        self.assertEqual(road_classes('road, LEFT_PATH', names), {2:'road', 9:'left_path'})
        for bad in ('road,road', 'car', '', 'unassigned', 'road,missing', None):
            with self.assertRaises(ValueError):
                road_classes(bad, names)

    def test_road_identity_does_not_follow_connected_components(self):
        a, b, side, rear, upper, other = [('front',12,0), ('front',12,1), ('left',12,0),
                                          ('rear',12,2), ('left',12,1), ('rear',14,0)]
        first = np.asarray(self.points)
        second = first + [0, 1, 0]
        rows = np.arange(len(first))
        ids = _associate([(0, a, rows, first), (0, b, rows + 10, second),
                          (0, side, np.arange(20), np.vstack([first, second])),
                          (3, rear, rows, first), (3, upper, rows + 20, first + [0,0,2]), (3, other, rows, first)])
        self.assertEqual(ids[a], ids[rear])
        self.assertNotEqual(ids[a], ids[b])
        self.assertIn(ids[side], (ids[a], ids[b]))
        self.assertEqual(len({ids[a], ids[b], ids[upper], ids[other]}), 4)

    def test_duplicate_prompt_does_not_split_the_same_surface(self):
        a, b = ('left', 12, 0), ('left', 12, 1)
        xyz = np.asarray(self.points)
        ids = _associate([(0, a, np.arange(10), xyz), (0, b, np.arange(5), xyz[:5])])
        self.assertEqual(ids[a], ids[b])

    def test_vla_road_only_keeps_static_points_and_has_no_motion_tracks(self):
        from types import SimpleNamespace
        from tasks.nuscenes_sam3.python.occ3d_vla_pipeline import _scene_records
        points = np.array([[x, y, 2., 0.] for x in range(2, 10) for y in (2, 4)], np.float32)
        camera = SimpleNamespace(name='front', intrinsic=np.diag([2.,2.,1.]), camera_to_ego=np.eye(4),
                                 width=16, height=8, timestamp_ns=0)
        sample = SimpleNamespace(token='one', timestamp_ns=0, ego_to_scene=np.eye(4), cameras=[camera])
        scene = SimpleNamespace(samples=[sample], load_lidar=lambda *a, **kw: (
            points, np.zeros((16,3)), {'front':slice(0,8), 'back':slice(8,16)}))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'one').mkdir()
            np.save(root/'one/labels.npy', np.full(16,12,np.uint8))
            np.savez(root/'one/video_front_12.npz', ids=[0], scores=[.9], bits=np.full((1,8,2),255,np.uint8))
            records, tracks = _scene_records(scene, None, {0:'unassigned',12:'driveable_surface'}, self.lookup,
                                            root, root/'scene', roads={12:'driveable_surface'})
            self.assertFalse(tracks)
            np.testing.assert_array_equal(records[0]['owner'], 0)
            np.testing.assert_array_equal(np.sort(records[0]['road_views'][0]['rows']), np.arange(8))

    def test_scene_fusion_preserves_real_height_and_excludes_free_dynamic_and_wrong_class(self):
        xyz = np.array(self.points)
        xyz[5:,2] += 1
        a = frame(xyz, [view('front', 0, range(10))])
        b = frame(xyz[:5], [view('side', 3, range(5))])
        a['owner'][6] = 1
        a['source_labels'][7] = 14
        self.labels['semantics'][3,0,0] = 13
        self.labels['semantics'][4,0,0] = 17
        self.labels['occupied_mask'][2,0,0] = False
        before = {k:v.copy() for k,v in self.labels.items()}
        layer = RoadLayer([a,b], {12:'driveable_surface'}, self.lookup)
        cells, ids = layer.rasterize(np.eye(4), self.grid, self.labels)
        np.testing.assert_array_equal(ids, 1)
        np.testing.assert_array_equal(np.array(np.unravel_index(cells, self.grid['shape'])).T,
                                      [[0,0,0],[1,0,0],[5,0,1],[8,0,1],[9,0,1]])
        for k,v in before.items():
            np.testing.assert_array_equal(self.labels[k], v)
        transform = np.eye(4)
        transform[1,3] = 1
        moved, _ = layer.rasterize(transform, self.grid, self.labels)
        self.assertTrue(np.all(np.unravel_index(moved, self.grid['shape'])[1] == 1))

    def test_growth_never_wraps_or_crosses_empty_or_other_semantic_cells(self):
        semantic = np.array([12,12,12, 12,0,12, 14,12,12])
        cells, ids = _spread(np.array([2]), np.array([8]), semantic, (1,3,3), 1)
        np.testing.assert_array_equal(cells, [1,2,5])
        np.testing.assert_array_equal(ids, 8)
        cells, _ = _spread(np.array([2]), np.array([8]), semantic, (1,3,3), 10)
        np.testing.assert_array_equal(cells, [0,1,2,3,5,7,8])

    def test_sparse_archive_and_viewer_agree_including_empty_frame(self):
        for views in ([], [view('back', 0, range(5))]):
            with TemporaryDirectory() as tmp:
                rec = frame(self.points, views)
                layer = RoadLayer([rec], {12:'driveable_surface'}, self.lookup)
                folder = Path(tmp)/'frames'/'test'
                folder.mkdir(parents=True)
                picture = {}
                fields = layer.write_frame(rec, self.grid, self.labels, picture, folder)
                pairs = np.frombuffer(base64.b64decode(picture['road_cells']), '<u4').reshape(-1,2)
                with np.load(Path(tmp)/fields['road_instances']) as data:
                    np.testing.assert_array_equal(data['flat_indices'], pairs[:,0])
                    np.testing.assert_array_equal(data['instance_ids'], pairs[:,1])
                    self.assertEqual(len(pairs), 6 if views else 0)
                self.assertEqual(picture['road_instances'], fields['roads'])
                self.assertEqual(len(fields['roads']), int(bool(views)))
