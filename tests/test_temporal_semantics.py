"""Model-free synthetic geometry tests. / 无模型的合成几何单元测试。"""
import argparse
import copy
import unittest
from unittest import mock

import numpy as np

from tasks.nuscenes_sam3.python import temporal_semantics as temporal
from tasks.nuscenes_sam3.python.temporal_semantics import (
    add_temporal_args,
    fill_unassigned_from_images,
    temporal_config_from_args,
    validate_temporal,
)


NOW = 10_000_000


def _yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def _pose(rotation, translation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def _dense_depth_at(pixels, depths, queries, width):
    height = int(max(np.max(pixels[:, 1], initial=0),
                     np.max(queries[:, 1], initial=0))) + 1
    buffer = temporal._depth_buffer(pixels, depths, height, width)
    return buffer[queries[:, 1], queries[:, 0]]


def _dense_nearby_depth(raw_pixels, raw_depth, pixels, radius, height, width):
    return temporal._nearby_depth(
        temporal._depth_buffer(raw_pixels, raw_depth, height, width), pixels, radius)


class TemporalSemanticsTests(unittest.TestCase):
    def setUp(self):
        # Camera looks forward along world x, with right=-y and down=-z,
        # then undergoes another yaw. Both sensor poses translate and rotate.
        forward = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
        self.camera_pose = _pose(_yaw(0.6) @ forward, [3.0, -2.0, 1.5])
        self.lidar_pose = _pose(_yaw(-0.38), [-4.0, 7.0, 0.5])
        self.intrinsic = np.array([[20.0, 0, 32], [0, 20.0, 24], [0, 0, 1]])
        self.config = {"enabled": True, "pixel_radius": 0}

    def global_points(self, camera_points):
        points = np.asarray(camera_points, dtype=float).reshape(-1, 3)
        return points @ self.camera_pose[:3, :3].T + self.camera_pose[:3, 3]

    def current_points(self, camera_points):
        return ((self.global_points(camera_points) - self.lidar_pose[:3, 3])
                @ self.lidar_pose[:3, :3])

    def neighbor(self, camera_points=((0.2, 0.2, 10.0),), label=2,
                 timestamp=NOW - 500_000, camera_timestamp=None, offset=-1):
        return {
            "sample_token": f"sample-{timestamp}", "scene_token": "scene-1",
            "timestamp": timestamp, "offset": offset,
            "xyz_global": self.global_points(camera_points),
            "cameras": [{
                "camera": "CAM_FRONT", "camera_token": f"camera-{timestamp}",
                "timestamp": timestamp if camera_timestamp is None else camera_timestamp,
                "camera_to_global": self.camera_pose.copy(),
                "intrinsic": self.intrinsic.copy(),
                "mask": np.full((48, 64), label, dtype=np.uint8),
            }],
        }

    def fill(self, points=((0.2, 0.2, 10.0),), prediction=None, neighbors=None, **config):
        xyz = self.current_points(points)
        if prediction is None:
            prediction = np.zeros(len(xyz), dtype=np.uint8)
        if neighbors is None:
            neighbors = [self.neighbor(points)]
        return fill_unassigned_from_images(
            xyz, prediction, self.lidar_pose, NOW, neighbors, 5,
            {**self.config, **config})

    def assert_unfilled(self, result):
        self.assertFalse(np.any(result["filled_mask"]))
        np.testing.assert_array_equal(result["source_neighbor"], -1)
        np.testing.assert_array_equal(result["source_camera"], -1)
        np.testing.assert_array_equal(result["source_pixel"], -1)

    def test_defaults_and_independent_config(self):
        expected = {"enabled": False, "max_time_gap": 0.75, "depth_tolerance": 0.75,
                    "depth_relative": 0.02, "pixel_radius": 2, "min_votes": 1}
        self.assertEqual(validate_temporal(), expected)
        cfg = validate_temporal()
        cfg["enabled"] = True
        self.assertEqual(validate_temporal(), expected)
        source = {"pixel_radius": np.int64(3)}
        self.assertEqual(validate_temporal(source)["pixel_radius"], 3)
        self.assertEqual(list(source), ["pixel_radius"])

    def test_config_rejects_unknown_nonfinite_bool_and_wrong_types(self):
        invalid = [None, [], "yes", 1]
        for value in invalid[1:]:
            with self.subTest(config=value), self.assertRaises(ValueError):
                validate_temporal(value)
        cases = [{"unknown": 1}, {"enabled": 1}, {"enabled": "false"},
                 {"enabled": np.bool_(True)}, {"pixel_radius": 1.0},
                 {"pixel_radius": -1}, {"min_votes": 0}, {"min_votes": 65536}]
        for key in ("max_time_gap", "depth_tolerance", "depth_relative"):
            cases += [{key: value} for value in (True, np.bool_(False), np.nan,
                                                  np.inf, -np.inf, -0.1, "0.5", 10 ** 400)]
        for key in ("pixel_radius", "min_votes"):
            cases += [{key: value} for value in (True, np.nan, np.inf, "2")]
        cases.append({"max_time_gap": 0})
        for config in cases:
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_temporal(config)

    def test_argparse_flags_and_validation(self):
        parser = add_temporal_args(argparse.ArgumentParser())
        self.assertEqual(temporal_config_from_args(parser.parse_args([])), validate_temporal())
        args = parser.parse_args([
            "--temporal-relabel", "--temporal-max-time-gap", "0.6",
            "--temporal-depth-tolerance", "0.3", "--temporal-depth-relative", "0.04",
            "--temporal-pixel-radius", "1", "--temporal-min-votes", "2",
        ])
        self.assertEqual(temporal_config_from_args(args), {
            "enabled": True, "max_time_gap": 0.6, "depth_tolerance": 0.3,
            "depth_relative": 0.04, "pixel_radius": 1, "min_votes": 2})
        self.assertEqual(temporal_config_from_args(argparse.Namespace()), validate_temporal())
        with self.assertRaises(ValueError):
            temporal_config_from_args(parser.parse_args(["--temporal-depth-relative", "nan"]))

    def test_disabled_does_not_access_neighbor_records(self):
        class Unreadable:
            def __iter__(self):
                raise AssertionError("disabled mode inspected neighbors")
        prediction = np.array([0, 3], dtype=np.uint8)
        points = self.current_points([(0.2, 0.2, 10), (1.2, 0.2, 10)])
        for neighbors in (Unreadable(), [None, {"timestamp": "invalid"}], None):
            result = fill_unassigned_from_images(points, prediction, self.lidar_pose,
                                                 NOW, neighbors, 5)
            np.testing.assert_array_equal(result["prediction"], prediction)
            self.assertFalse(np.shares_memory(result["prediction"], prediction))
            self.assertEqual(result["sources"], [])
            self.assert_unfilled(result)

    def test_full_rigid_geometry_reads_image_label_and_preserves_inputs(self):
        points = [(0.2, 0.2, 10), (1.2, 0.2, 10)]
        neighbor = self.neighbor(points, label=0)
        neighbor["cameras"][0]["mask"][24, 32] = 4
        neighbor["cameras"][0]["mask"][24, 34] = 2
        # Deliberately unrelated point-label fields must never supply labels.
        neighbor["prediction"] = np.array([1, 1], dtype=np.uint8)
        neighbor["labels"] = np.array([1, 1], dtype=np.uint8)
        before = copy.deepcopy(neighbor)
        prediction = np.array([0, 0], dtype=np.uint8)
        xyz = self.current_points(points)
        xyz_before = xyz.copy()
        result = fill_unassigned_from_images(xyz, prediction, self.lidar_pose,
                                             NOW, [neighbor], 5, self.config)
        np.testing.assert_array_equal(result["prediction"], [4, 2])
        np.testing.assert_array_equal(result["source_pixel"], [[32, 24], [34, 24]])
        np.testing.assert_array_equal(result["vote_count"], [1, 1])
        np.testing.assert_array_equal(result["source_neighbor"], [0, 0])
        np.testing.assert_array_equal(result["source_camera"], [0, 0])
        np.testing.assert_array_equal(prediction, [0, 0])
        np.testing.assert_array_equal(xyz, xyz_before)
        np.testing.assert_array_equal(neighbor["xyz_global"], before["xyz_global"])
        np.testing.assert_array_equal(neighbor["cameras"][0]["mask"], before["cameras"][0]["mask"])
        self.assertEqual(result["sources"][0]["point_count"], 2)
        self.assertEqual(result["sources"][0]["offset"], -1)
        self.assertTrue(result["metadata"]["static_point_assumption"])
        self.assertFalse(result["metadata"]["motion_compensation"])
        self.assertTrue(result["metadata"]["future_frames_offline_only"])
        self.assertFalse(result["metadata"]["uses_future_frames"])

    def test_output_shapes_dtypes_and_empty_points(self):
        expected = {"prediction": np.uint8, "filled_mask": np.bool_,
                    "source_neighbor": np.int16, "source_camera": np.int16,
                    "source_pixel": np.int32, "vote_count": np.uint16,
                    "conflict_mask": np.bool_}
        for points in ([(0.2, 0.2, 10)], []):
            result = self.fill(points=points)
            for key, dtype in expected.items():
                self.assertEqual(result[key].dtype, dtype)
                self.assertEqual(result[key].shape, (len(points), 2) if key == "source_pixel" else (len(points),))

    def test_one_sided_past_and_future_fill(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                neighbor = self.neighbor(timestamp=NOW + direction * 500_000, offset=direction)
                result = self.fill(neighbors=[neighbor])
                self.assertEqual(result["prediction"][0], 2)
                self.assertEqual(result["sources"][0]["offset"], direction)
                self.assertEqual(result["metadata"]["uses_future_frames"], direction > 0)

    def test_lidar_time_window_inclusive_boundary_and_current_excluded(self):
        for delta in (-750_001, -750_000, 0, 750_000, 750_001):
            with self.subTest(delta=delta):
                neighbor = self.neighbor(timestamp=NOW + delta, offset=-1 if delta < 0 else 1)
                result = self.fill(neighbors=[neighbor])
                accepted = abs(delta) == 750_000
                self.assertEqual(bool(result["filled_mask"][0]), accepted)
                self.assertEqual(len(result["sources"]), int(accepted))

    def test_camera_own_asynchronous_timestamp_checked_both_sides(self):
        for delta in (-750_001, -750_000, 750_000, 750_001):
            with self.subTest(delta=delta):
                neighbor = self.neighbor(camera_timestamp=NOW + delta)
                result = self.fill(neighbors=[neighbor])
                self.assertEqual(bool(result["filled_mask"][0]), abs(delta) == 750_000)

    def test_camera_in_window_cannot_rescue_lidar_outside_window(self):
        neighbor = self.neighbor(timestamp=NOW - 750_001, camera_timestamp=NOW)
        self.assert_unfilled(self.fill(neighbors=[neighbor]))

    def test_two_sides_agree_min_votes_and_deterministic_first_source(self):
        neighbors = [self.neighbor(timestamp=NOW + 500_000, offset=1), self.neighbor()]
        result = self.fill(neighbors=neighbors, min_votes=2)
        self.assertEqual(result["prediction"][0], 2)
        self.assertEqual(result["vote_count"][0], 2)
        self.assertEqual(result["source_neighbor"][0], 0)
        self.assertEqual([s["point_count"] for s in result["sources"]], [1, 0])
        self.assertEqual([s["filled_point_count"] for s in result["sources"]], [1, 1])
        low_votes = self.fill(neighbors=neighbors[:1], min_votes=2)
        self.assert_unfilled(low_votes)
        self.assertEqual(low_votes["vote_count"][0], 1)

    def test_conflicts_stay_zero_even_with_majority(self):
        neighbor = self.neighbor()
        neighbor["cameras"] += [copy.deepcopy(neighbor["cameras"][0]) for _ in range(2)]
        neighbor["cameras"][2]["mask"][:] = 3
        result = self.fill(neighbors=[neighbor])
        self.assert_unfilled(result)
        self.assertEqual(result["prediction"][0], 0)
        self.assertTrue(result["conflict_mask"][0])
        self.assertEqual(result["vote_count"][0], 3)
        self.assertEqual(result["metadata"]["num_conflicts"], 1)
        self.assertEqual([s["accepted_point_count"] for s in result["sources"]], [1, 1, 1])
        past_future = self.fill(neighbors=[self.neighbor(), self.neighbor(
            label=3, timestamp=NOW + 500_000, offset=1)])
        self.assertTrue(past_future["conflict_mask"][0])
        self.assert_unfilled(past_future)

    def test_mask_zero_does_not_vote_or_conflict(self):
        result = self.fill(neighbors=[self.neighbor(label=0), self.neighbor()])
        self.assertEqual(result["prediction"][0], 2)
        self.assertEqual(result["source_neighbor"][0], 1)
        self.assertEqual(result["vote_count"][0], 1)
        self.assertFalse(result["conflict_mask"][0])
        self.assert_unfilled(self.fill(neighbors=[self.neighbor(label=0)]))

    def test_assigned_prediction_never_overwritten(self):
        prediction = np.array([4], dtype=np.int32)
        result = self.fill(prediction=prediction, neighbors=[self.neighbor(label=2), self.neighbor(label=3)])
        self.assertEqual(result["prediction"][0], 4)
        self.assertEqual(prediction[0], 4)
        self.assertFalse(result["conflict_mask"][0])
        self.assertEqual(result["vote_count"][0], 0)
        self.assert_unfilled(result)

    def test_no_depth_evidence_rejects_even_with_nonzero_mask(self):
        for raw in ([], [(5, 5, 10)], [(0.2, 0.2, -10)]):
            with self.subTest(raw=raw):
                self.assert_unfilled(self.fill(neighbors=[self.neighbor(raw)]))

    def test_behind_outside_margin_and_range_rejected(self):
        points = [(0.2, 0.2, -10), (0, 0, 0.5), (40, 0, 10),
                  (-15.7, 0.2, 10), (0, -11.8, 10), (0.2, 0.2, 81),
                  (40, 0.2, 70)]
        # Last point has z<80 and Euclidean camera distance>80.
        result = self.fill(points=points)
        self.assert_unfilled(result)
        np.testing.assert_array_equal(result["vote_count"], 0)

    def test_neighbor_depth_occlusion_and_geometry_mismatch(self):
        for source in ((0.1, 0.1, 5), (0.3, 0.3, 15)):
            with self.subTest(source=source):
                self.assert_unfilled(self.fill(neighbors=[self.neighbor([source])]))

    def test_nearest_depth_in_patch_occludes(self):
        neighbor = self.neighbor([(0.2, 0.2, 10), (0.35, 0.05, 5)])
        # Near raw point projects into adjacent pixel, so radius=0 accepts;
        # radius=1 sees the foreground blocker and conservatively rejects.
        self.assertTrue(self.fill(neighbors=[neighbor], pixel_radius=0)["filled_mask"][0])
        self.assert_unfilled(self.fill(neighbors=[neighbor], pixel_radius=1))

    def test_pixel_radius_finds_depth_only_not_neighbor_semantic_pixel(self):
        neighbor = self.neighbor([(0.7, 0.2, 10)], label=0)
        neighbor["cameras"][0]["mask"][24, 32] = 4
        self.assert_unfilled(self.fill(neighbors=[neighbor], pixel_radius=0))
        result = self.fill(neighbors=[neighbor], pixel_radius=1)
        self.assertEqual(result["prediction"][0], 4)
        self.assertEqual(result["vote_count"][0], 1)
        np.testing.assert_array_equal(result["source_pixel"][0], [32, 24])

    def test_current_assigned_foreground_occludes_same_pixel(self):
        points = [(0.2, 0.2, 10), (0.1, 0.1, 5)]
        prediction = np.array([0, 4], dtype=np.uint8)
        result = self.fill(points=points, prediction=prediction,
                           neighbors=[self.neighbor([points[0]])])
        self.assert_unfilled(result)
        np.testing.assert_array_equal(result["prediction"], [0, 4])

    def test_current_all_points_buffer_also_blocks_farther_unassigned(self):
        points = [(0.2, 0.2, 10), (0.1, 0.1, 5)]
        result = self.fill(points=points, neighbors=[self.neighbor([points[0]])])
        self.assert_unfilled(result)

    def test_multiple_same_pixel_same_layer_points_all_receive_votes(self):
        points = [(0.2, 0.2, 10), (0.205, 0.205, 10.25), (0.21, 0.21, 10.5)]
        result = self.fill(points=points, neighbors=[self.neighbor([points[0]])])
        np.testing.assert_array_equal(result["prediction"], [2, 2, 2])
        np.testing.assert_array_equal(result["vote_count"], [1, 1, 1])
        np.testing.assert_array_equal(result["source_pixel"], [[32, 24]] * 3)
        self.assertEqual(result["sources"][0]["point_count"], 3)

    def test_relative_and_absolute_depth_tolerance(self):
        neighbor = self.neighbor([(0.22, 0.22, 11)])
        self.assert_unfilled(self.fill(neighbors=[neighbor], depth_tolerance=0.4, depth_relative=0))
        self.assertTrue(self.fill(neighbors=[neighbor], depth_tolerance=0.4,
                                  depth_relative=0.061)["filled_mask"][0])
        self.assert_unfilled(self.fill(neighbors=[neighbor], depth_tolerance=0.4, depth_relative=0.059))

    def test_original_indices_preserved_when_prior_neighbor_camera_skipped(self):
        skipped = self.neighbor(timestamp=NOW)
        accepted = self.neighbor()
        accepted["cameras"].insert(0, copy.deepcopy(accepted["cameras"][0]))
        accepted["cameras"][0]["timestamp"] = NOW - 750_001
        result = self.fill(neighbors=[skipped, accepted])
        self.assertEqual(result["source_neighbor"][0], 1)
        self.assertEqual(result["source_camera"][0], 1)
        source = result["sources"][0]
        self.assertEqual(source["source_neighbor"], 1)
        self.assertEqual(source["source_camera"], 1)
        self.assertEqual(source["sample_token"], accepted["sample_token"])
        self.assertEqual(source["camera_timestamp"], accepted["timestamp"])

    def test_optional_scene_and_offset(self):
        neighbor = self.neighbor(timestamp=NOW + 100_000)
        del neighbor["scene_token"]
        del neighbor["offset"]
        source = self.fill(neighbors=[neighbor])["sources"][0]
        self.assertIsNone(source["scene_token"])
        self.assertEqual(source["offset"], 1)

    def test_invalid_current_inputs(self):
        xyz = self.current_points([(0.2, 0.2, 10)])
        default = [xyz, np.array([0], dtype=np.uint8), self.lidar_pose, NOW, [], 5, self.config]
        cases = [
            (0, [[np.nan, 0, 0]]), (0, [[np.inf, 0, 0]]), (0, [[True, False, True]]),
            (0, [["1", "2", "3"]]), (0, np.zeros((1, 2))),
            (1, np.array([np.nan])), (1, np.array([0.0])), (1, np.array([True])),
            (1, np.array([-1])), (1, np.array([6])), (1, np.array([[0]])),
            (2, np.full((4, 4), np.nan)), (2, np.eye(3)),
            (3, True), (3, float(NOW)), (3, -1), (3, np.nan),
            (4, None), (5, True), (5, 0), (5, 256), (5, 5.0),
        ]
        for index, value in cases:
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                args = list(default)
                args[index] = value
                fill_unassigned_from_images(*args)

    def test_nonrigid_reflection_and_scale_rejected(self):
        for rotation in (np.diag([2.0, 1, 1]), np.diag([-1.0, 1, 1])):
            invalid = _pose(rotation, [0, 0, 0])
            with self.assertRaises(ValueError):
                fill_unassigned_from_images(np.zeros((1, 3)), np.zeros(1, dtype=np.uint8),
                                             invalid, NOW, [], 5, self.config)
            neighbor = self.neighbor()
            neighbor["cameras"][0]["camera_to_global"] = invalid
            with self.assertRaises(ValueError):
                self.fill(neighbors=[neighbor])
        invalid = self.lidar_pose.copy()
        invalid[3, 0] = 0.1
        with self.assertRaises(ValueError):
            fill_unassigned_from_images(np.zeros((0, 3)), np.zeros(0, dtype=np.uint8),
                                         invalid, NOW, [], 5)

    def test_invalid_neighbor_geometry_and_labels(self):
        bad_neighbors = [
            ("timestamp", True), ("timestamp", np.nan),
            ("xyz_global", [[np.nan, 0, 10]]), ("xyz_global", [[0, np.inf, 10]]),
            ("xyz_global", np.zeros((2, 4))), ("cameras", {}),
            ("sample_token", None), ("offset", 0), ("offset", True),
        ]
        for key, value in bad_neighbors:
            neighbor = self.neighbor()
            neighbor[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.fill(neighbors=[neighbor])
        bad_cameras = [
            ("timestamp", float(NOW)), ("timestamp", True),
            ("camera_to_global", np.full((4, 4), np.nan)),
            ("intrinsic", np.full((3, 3), np.nan)), ("intrinsic", np.zeros((3, 3))),
            ("intrinsic", np.diag([-1.0, 1, 1])),
            ("mask", np.full((48, 64), 6, dtype=np.uint8)),
            ("mask", np.zeros((48, 64), dtype=float)),
            ("mask", np.zeros((48, 64), dtype=bool)),
            ("mask", np.zeros((48, 64, 1), dtype=np.uint8)),
            ("mask", np.zeros((0, 64), dtype=np.uint8)),
            ("camera_token", ""),
        ]
        for key, value in bad_cameras:
            neighbor = self.neighbor()
            neighbor["cameras"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.fill(neighbors=[neighbor])

    def test_sparse_depth_matches_dense_randomized_pixels_and_neighborhoods(self):
        rng = np.random.default_rng(742)
        for height, width in ((1, 1), (3, 8), (9, 5), (13, 17)):
            for count in (0, 1, 70):
                raw_pixels = np.column_stack((rng.integers(width, size=count),
                                              rng.integers(height, size=count)))
                raw_depth = rng.uniform(1, 80, size=count)
                pixels = np.column_stack((rng.integers(width, size=31),
                                          rng.integers(height, size=31)))
                # Include every image edge and repeated pixel minima.
                pixels[:4] = [(0, 0), (width - 1, 0),
                              (0, height - 1), (width - 1, height - 1)]
                buffer = temporal._depth_buffer(raw_pixels, raw_depth, height, width)
                keys, depths = temporal._sparse_depth_buffer(raw_pixels, raw_depth, width)
                self.assertTrue(np.all(keys[1:] > keys[:-1]))
                np.testing.assert_array_equal(
                    temporal._sparse_depth_at(keys, depths, pixels, width),
                    buffer[pixels[:, 1], pixels[:, 0]])
                for radius in (0, 1, 2, 4, max(height, width), 10 ** 100):
                    with self.subTest(shape=(height, width), count=count, radius=radius):
                        np.testing.assert_array_equal(
                            temporal._sparse_nearby_depth(
                                raw_pixels, raw_depth, pixels, radius, height, width),
                            temporal._nearby_depth(buffer, pixels, radius))
                empty = np.empty((0, 2), dtype=np.int32)
                self.assertEqual(temporal._sparse_depth_at(keys, depths, empty, width).shape, (0,))
                self.assertEqual(temporal._sparse_nearby_depth(
                    raw_pixels, raw_depth, empty, 3, height, width).shape, (0,))

    def test_sparse_neighborhood_large_image_and_radius_use_only_occupied_pixels(self):
        height, width = 1_000_000_000, 1_000_000_000
        raw = np.array([[0, 0], [4, 4], [6, 4], [900_000_000, 900_000_000]],
                       dtype=np.int32)
        depths = np.array([8.0, 3.0, 5.0, 1.0])
        pixels = np.array([[0, 0], [5, 4], [width - 1, height - 1]], dtype=np.int32)
        original_full = np.full

        def point_sized_full(shape, *args, **kwargs):
            self.assertIsInstance(shape, int)
            self.assertLessEqual(shape, len(pixels))
            return original_full(shape, *args, **kwargs)

        for radius in (0, 2, 1_000_000, 10 ** 100):
            expected = [min((z for (u, v), z in zip(raw, depths)
                             if abs(int(x) - int(u)) <= radius
                             and abs(int(y) - int(v)) <= radius), default=np.inf)
                        for x, y in pixels]
            with self.subTest(radius=radius), mock.patch.object(
                    temporal.np, "full", side_effect=point_sized_full):
                actual = temporal._sparse_nearby_depth(
                    raw, depths, pixels, radius, height, width)
            np.testing.assert_array_equal(actual, expected)

    def test_fill_never_constructs_dense_depth_buffers_and_queries_only_unassigned(self):
        points = [(0.2, 0.2, 10), (0.1, 0.1, 5), (1.2, 0.2, 10)]
        prediction = np.array([0, 4, 0], dtype=np.uint8)
        neighbors = [self.neighbor([points[0], points[2]])]
        original_full = np.full

        def no_image_full(shape, *args, **kwargs):
            self.assertNotEqual(shape, (48, 64))
            return original_full(shape, *args, **kwargs)

        with mock.patch.object(temporal, "_depth_buffer", side_effect=AssertionError("dense buffer")), \
                mock.patch.object(temporal, "_nearby_depth", side_effect=AssertionError("dense query")), \
                mock.patch.object(temporal.np, "full", side_effect=no_image_full), \
                mock.patch.object(temporal, "_sparse_depth_at", wraps=temporal._sparse_depth_at) as at, \
                mock.patch.object(temporal, "_sparse_nearby_depth",
                                  wraps=temporal._sparse_nearby_depth) as nearby:
            result = self.fill(points, prediction, neighbors)
        np.testing.assert_array_equal(result["prediction"], [0, 4, 2])
        np.testing.assert_array_equal(result["vote_count"], [0, 0, 1])
        # All current points supply occlusion, but only zeros are queried.
        self.assertEqual(len(at.call_args_list[0].args[2]), 2)
        self.assertEqual(len(nearby.call_args.args[2]), 2)

    def test_fill_sparse_matches_dense_reference_randomized_cameras_masks_and_votes(self):
        rng = np.random.default_rng(1937)
        for trial in range(6):
            depth = rng.uniform(6, 16, size=45)
            uv = rng.uniform([15, 12], [48, 36], size=(len(depth), 2))
            points = np.column_stack(((uv[:, 0] - 32) * depth / 20,
                                      (uv[:, 1] - 24) * depth / 20, depth))
            # Add shared pixels and an assigned point that occludes a zero.
            points = np.vstack((points, [(0.2, 0.2, 10), (0.1, 0.1, 5),
                                         (0.205, 0.205, 10.25)]))
            prediction = rng.integers(0, 6, size=len(points), dtype=np.uint8)
            prediction[:30] = 0
            prediction[-3:] = [0, 4, 0]
            neighbors = [self.neighbor(points), self.neighbor(
                points, timestamp=NOW + 500_000, offset=1)]
            for ni, neighbor in enumerate(neighbors):
                neighbor["cameras"].append(copy.deepcopy(neighbor["cameras"][0]))
                for ci, camera in enumerate(neighbor["cameras"]):
                    camera["mask"] = rng.integers(0, 6, size=(48, 64), dtype=np.uint8)
                    camera["camera_token"] += f"-{ci}"
                    if ci:
                        camera["camera_to_global"][:3, 3] += [0.15, -0.1, 0.05]
                    # Skipped cameras must preserve original source indices.
                    if trial == 0 and ni == 0 and ci == 0:
                        camera["timestamp"] = NOW - 800_000
            for radius in (0, 1, 3, 8):
                config = dict(pixel_radius=radius, min_votes=1 + trial % 4,
                              depth_tolerance=0.2 + trial * 0.1,
                              depth_relative=0.01 * trial)
                with self.subTest(trial=trial, radius=radius):
                    actual = self.fill(points, prediction, neighbors, **config)
                    # Route the same acceptance/voting code through the original
                    # dense implementation to compare every public output field.
                    with mock.patch.object(temporal, "_sparse_depth_buffer",
                                           side_effect=lambda p, d, w: (p, d)), \
                            mock.patch.object(temporal, "_sparse_depth_at",
                                              side_effect=_dense_depth_at), \
                            mock.patch.object(temporal, "_sparse_nearby_depth",
                                              side_effect=_dense_nearby_depth):
                        expected = self.fill(points, prediction, neighbors, **config)
                    for key in actual:
                        if isinstance(actual[key], np.ndarray):
                            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
                        else:
                            self.assertEqual(actual[key], expected[key], key)
                    assigned = prediction != 0
                    np.testing.assert_array_equal(actual["prediction"][assigned], prediction[assigned])
                    np.testing.assert_array_equal(actual["vote_count"][assigned], 0)

    def test_depth_tolerance_accepts_exact_boundary(self):
        for raw_z, accepted in ((11.0, True), (np.nextafter(11.0, np.inf), False)):
            neighbor = self.neighbor()
            neighbor["xyz_global"] = np.array([[0, 0, raw_z]])
            neighbor["cameras"][0]["camera_to_global"] = np.eye(4)
            result = fill_unassigned_from_images(
                np.array([[0, 0, 10.0]]), np.zeros(1, dtype=np.uint8), np.eye(4),
                NOW, [neighbor], 5,
                {**self.config, "depth_tolerance": 1.0, "depth_relative": 0})
            self.assertEqual(bool(result["filled_mask"][0]), accepted)

    def test_no_neighbors_and_maximum_class_id(self):
        self.assert_unfilled(self.fill(neighbors=[]))
        neighbor = self.neighbor(label=255)
        result = fill_unassigned_from_images(
            self.current_points([(0.2, 0.2, 10)]), np.array([0], dtype=np.uint8),
            self.lidar_pose, NOW, [neighbor], 255, self.config)
        self.assertEqual(result["prediction"][0], 255)


if __name__ == "__main__":
    unittest.main()
