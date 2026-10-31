"""Independent synthetic geometry checks for neighbor-height BEV filling.

中文：使用独立构造的几何、语义图验证邻域高程 BEV 填补。
"""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from tasks.nuscenes_sam3.python import elevation_fill
from tasks.nuscenes_sam3.python.elevation_fill import fill_bev_from_neighbor_heights


def _camera(name="CAM_FRONT", *, camera_xyz=(0., 0., 10.), rotation=None,
            ego_xyz=(0., 0., 27.), yaw=0., image_size=(64, 64), focal=20., principal=31.2):
    transform = np.eye(4)
    transform[:3, :3] = np.diag([1., -1., -1.]) if rotation is None else rotation
    transform[:3, 3] = camera_xyz
    return {
        "camera": name,
        "ego_pose": {"translation": list(ego_xyz), "rotation": [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]},
        "camera_to_global": transform,
        "intrinsic": np.array([[focal, 0., principal], [0., focal, principal], [0., 0., 1.]]),
        "image_size_wh": image_size,
    }


def _run(xyz=(), labels=(), *, cameras=None, masks=None, **kwargs):
    cameras = [_camera()] if cameras is None else cameras
    masks = [np.ones((64, 64), dtype=np.uint8) for _ in cameras] if masks is None else masks
    return fill_bev_from_neighbor_heights(
        np.asarray(xyz, dtype=float).reshape(-1, 3), np.asarray(labels, dtype=np.uint8),
        cameras, masks, roi_size=5., resolution=1., **kwargs)


class TestElevationFill(unittest.TestCase):
    def test_projected_slope_uses_neighbor_z_and_floor_current_mask(self):
        # Target x=1,y=0 has donor heights 2 and 6, hence global Z=4.
        # Independent hand calculation: downward camera z=10 -> camera (1,0,6),
        # u=20/6+31.2=34.533..., v=31.2. Flat Z=0 would floor to pixel u=33.
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[31, 34] = 2
        result = _run([(0, 0, 2), (2, 0, 6)], [1, 1], masks=[mask], radius_cells=1)
        assert result["candidate_mask"][2, 3]
        assert result["neighbor_count"][2, 3] == 2
        assert result["candidate_heights_global"][2, 3] == 4
        assert result["heights_global"][2, 3] == 4
        assert result["labels"][2, 3] == 2
        assert result["inferred_mask"][2, 3]
        assert result["camera_count"][2, 3] == result["vote_count"][2, 3] == 1
        # Observations are immutable even when the image has no matching class there.
        assert result["observed_labels"][2, 2] == result["labels"][2, 2] == 1
        assert not result["inferred_mask"][2, 2]
        mask[31, 34] = 1
        again = _run([(0, 0, 2), (2, 0, 6)], [1, 1], masks=[mask], radius_cells=1)
        assert again["labels"][2, 3] == 1

    def test_donors_are_equally_weighted_cells_and_height_uses_winning_class(self):
        # Left cell has 3 class-1 points, 2 class-2 points: height must be mean
        # of 1,2,3 (=2), not all heights. Right cell has one height-6 point.
        xyz = [(-1, 0, 1), (-1, 0, 2), (-1, 0, 3), (-1, 0, 80), (-1, 0, 90), (1, 0, 6)]
        result = _run(xyz, [1, 1, 1, 2, 2, 2], radius_cells=1)
        assert result["observed_labels"][2, 1] == 1
        assert result["heights_global"][2, 1] == 2
        assert result["neighbor_count"][2, 2] == 2
        assert result["heights_global"][2, 2] == 4  # (2+6)/2, not point weighted.

    def test_observed_tie_chooses_small_id_and_only_its_heights(self):
        result = _run([(0, 0, 2), (0, 0, 6), (0, 0, 100), (0, 0, 200)], [1, 1, 2, 2])
        assert result["labels"][2, 2] == 1
        assert result["heights_global"][2, 2] == 4
        assert not result["candidate_mask"][2, 2]
        assert result["neighbor_count"][2, 2] == 0  # Center is excluded.

    def test_no_labeled_surface_donors_stays_unknown(self):
        for xyz, labels in [([], []), ([(0, 0, 5)], [0]), ([(0, 0, 5)], [3])]:
            with self.subTest(xyz=xyz, labels=labels):
                result = _run(xyz, labels)
                assert not result["candidate_mask"].any()
                assert not result["observed_mask"].any()
                assert not result["inferred_mask"].any()
                assert not result["labels"].any()
                assert not result["neighbor_count"].any()
                assert not result["camera_count"].any()
                assert np.isnan(result["heights_global"]).all()
                assert np.isnan(result["candidate_heights_global"]).all()

    def test_non_surface_only_veto_unknown_allowed_surface_takes_precedence(self):
        xyz = [(-1, 0, 2), (0, 0, 50), (0, 1, 50), (-1, 0, 90)]
        result = _run(xyz, [1, 0, 3, 3], radius_cells=1)
        assert result["observed_mask"][2, 1]  # Surface + non-surface remains observed.
        assert result["heights_global"][2, 1] == 2
        assert result["inferred_mask"][2, 2]  # An unknown point does not veto a hole.
        assert result["neighbor_count"][1, 2] == 1
        assert not result["candidate_mask"][1, 2]  # Non-surface only is blocked.
        assert result["labels"][1, 2] == 0
        assert np.isnan(result["heights_global"][1, 2])

    def test_square_radius_clipped_edges_and_no_recursive_donors(self):
        result = _run([(0, 0, 2)], [1], radius_cells=1)
        assert result["inferred_mask"][1, 1]  # Diagonal donor is inside square.
        assert not result["candidate_mask"][2, 4]  # 2 cells away never gets a new donor.
        assert result["neighbor_count"][2, 4] == 0
        wider = _run([(0, 0, 2)], [1], radius_cells=2)
        assert wider["inferred_mask"][2, 4]
        assert wider["neighbor_count"][2, 4] == 1
        edge = _run([(-2, 2, 2)], [1], radius_cells=1)
        assert edge["candidate_mask"].sum() == 3
        assert edge["neighbor_count"].sum() == 3

    def test_no_semantic_support_keeps_final_height_nan_but_preserves_candidate_z(self):
        for value in (0, 3):
            result = _run([(0, 0, 2)], [1], masks=[np.full((64, 64), value, np.uint8)], radius_cells=1)
            assert result["candidate_mask"][2, 3]
            assert result["camera_count"][2, 3] == 1
            assert result["vote_count"][2, 3] == 0
            assert result["candidate_heights_global"][2, 3] == 2
            assert np.isnan(result["heights_global"][2, 3])
            assert result["labels"][2, 3] == 0
            assert not result["inferred_mask"][2, 3]

    def test_depth_range_or_outside_image_cannot_fill(self):
        for camera_xyz, max_distance in [((0, 0, 1), 80.), ((0, 0, 100), 80.), ((0, 0, 10), 1.)]:
            with self.subTest(camera_xyz=camera_xyz, max_distance=max_distance):
                result = _run([(0, 0, 2)], [1], cameras=[_camera(camera_xyz=camera_xyz)],
                              max_distance=max_distance, radius_cells=1)
                assert result["candidate_mask"].any()
                assert not result["inferred_mask"].any()
                assert not result["camera_count"].any()
                assert np.isnan(result["heights_global"][~result["observed_mask"]]).all()

    def test_one_pixel_margin_uses_continuous_uv(self):
        for principal, expected in [(0.9, False), (1., True), (62.99, True), (63., False)]:
            with self.subTest(principal=principal, expected=expected):
                camera = _camera(camera_xyz=(1, 0, 10), principal=principal, focal=1.)
                result = _run([(0, 0, 2)], [1], cameras=[camera], radius_cells=1)
                assert bool(result["inferred_mask"][2, 3]) is expected

    def test_strict_depth_threshold_at_one_metre(self):
        result = _run([(0, 0, 2)], [1], cameras=[_camera(camera_xyz=(0, 0, 3))], radius_cells=1)
        assert result["candidate_mask"][2, 3]
        assert result["camera_count"][2, 3] == 0
        assert not result["inferred_mask"].any()

    def test_camera_majority_tie_small_id_and_conflict_counts(self):
        cameras = [_camera(name=f"CAM_{i}") for i in range(4)]
        masks = [np.full((64, 64), label, np.uint8) for label in (2, 2, 1, 3)]
        result = _run([(0, 0, 2)], [1], cameras=cameras, masks=masks, radius_cells=1)
        assert result["camera_count"][2, 3] == 4
        assert result["vote_count"][2, 3] == 3  # Non-surface camera abstains.
        assert result["labels"][2, 3] == 2
        assert result["conflict"][2, 3]
        tied = _run([(0, 0, 2)], [1], cameras=cameras[:2], masks=[masks[0], masks[2]], radius_cells=1)
        assert tied["labels"][2, 3] == 1
        assert tied["conflict"][2, 3]
        assert tied["vote_count"][2, 3] == 2
        assert not tied["conflict"][2, 2]  # Observed cells are never reprojected.

    def test_surface_id_254_supported_without_class_dense_grids(self):
        result = _run([(0, 0, 2)], [254], masks=[np.full((64, 64), 254, np.uint8)],
                      plane_ids=(254,), num_classes=255, radius_cells=1)
        assert result["observed_labels"][2, 2] == 254
        assert result["labels"][2, 3] == 254
        assert result["heights_global"][2, 3] == 2

    def test_cam_front_yaw_translation_and_full_camera_rotation(self):
        # BEV yaw +90 degrees: local x points global +y; local y points global -x.
        # Target local (1,0) -> global (10,21), donor local (0,0) -> global (10,20).
        # Camera at (12,19,10), columns are camera right/global +y, down/global +x,
        # forward/global -z, so target in camera coordinates is (2,-2,8).
        rotation = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
        front = _camera(camera_xyz=(12, 19, 10), rotation=rotation, ego_xyz=(10, 20, 37), yaw=np.pi / 2)
        other = _camera(name="CAM_OTHER", ego_xyz=(-100, -100, -100))
        mask = np.zeros((64, 64), dtype=np.uint8)
        # u=20*2/8+31.2=36.2, v=20*(-2)/8+31.2=26.2.
        mask[26, 36] = 2
        result = _run([(10, 20, 2)], [1], cameras=[other, front],
                      masks=[np.zeros((64, 64), np.uint8), mask], radius_cells=1)
        assert result["metadata"]["reference_camera"] == "CAM_FRONT"
        expected = np.array([[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 0], [0, 0, 0, 1.]])
        np.testing.assert_allclose(result["global_from_bev"], expected, atol=1e-14)
        assert result["observed_mask"][2, 2]
        assert result["heights_global"][2, 3] == 2
        assert result["labels"][2, 3] == 2
        assert result["inferred_mask"][2, 3]

    def test_input_arrays_and_calibration_are_immutable(self):
        xyz = np.array([[0., 0., 2.], [0, 1, 3]])
        labels = np.array([1, 2], dtype=np.uint8)
        camera = _camera()
        mask = np.ones((64, 64), dtype=np.uint8)
        xyz_before, labels_before, mask_before = xyz.copy(), labels.copy(), mask.copy()
        camera_before = deepcopy(camera)
        for array in (xyz, labels, mask, camera["camera_to_global"], camera["intrinsic"]):
            array.flags.writeable = False
        result = fill_bev_from_neighbor_heights(xyz, labels, [camera], [mask], roi_size=5, resolution=1)
        np.testing.assert_array_equal(xyz, xyz_before)
        np.testing.assert_array_equal(labels, labels_before)
        np.testing.assert_array_equal(mask, mask_before)
        np.testing.assert_array_equal(camera["camera_to_global"], camera_before["camera_to_global"])
        np.testing.assert_array_equal(camera["intrinsic"], camera_before["intrinsic"])
        assert camera["ego_pose"] == camera_before["ego_pose"]
        assert not np.shares_memory(result["labels"], result["observed_labels"])

    def test_outside_roi_points_ignore_without_integer_overflow_and_axes(self):
        xyz = [(-2, 2, 2), (2, -2, 3), (2.5, 0, 9), (0, 2.5, 9), (1e300, -1e300, 9)]
        result = _run(xyz, [1, 2, 1, 1, 1], radius_cells=1)
        assert result["observed_mask"].sum() == 2
        assert result["observed_labels"][0, 0] == 1
        assert result["observed_labels"][4, 4] == 2
        assert result["heights_global"][4, 4] == 3

    def test_result_shapes_dtypes_and_candidate_invariants(self):
        result = _run([(0, 0, 2)], [1], radius_cells=1)
        for key in ("labels", "observed_labels"):
            assert result[key].shape == (5, 5) and result[key].dtype == np.uint8
        for key in ("observed_mask", "inferred_mask", "candidate_mask", "conflict"):
            assert result[key].shape == (5, 5) and result[key].dtype == np.bool_
        for key in ("neighbor_count", "vote_count"):
            assert result[key].shape == (5, 5) and result[key].dtype == np.uint32
        assert result["camera_count"].dtype == np.uint8
        assert result["heights_global"].dtype == np.float64
        assert not np.any(result["inferred_mask"] & result["observed_mask"])
        np.testing.assert_array_equal(np.isfinite(result["heights_global"]), result["observed_mask"] | result["inferred_mask"])
        assert result["global_from_bev"].shape == (4, 4)
        assert result["metadata"]["point_labels_modified"] is False

    def test_projection_chunks_do_not_change_results(self):
        expected = _run([(0, 0, 2)], [1], radius_cells=2)
        with patch.object(elevation_fill, "_MAX_CHUNK_CANDIDATES", 2):
            actual = _run([(0, 0, 2)], [1], radius_cells=2)
        for key in expected:
            if isinstance(expected[key], np.ndarray):
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_integral_window_matches_independent_cell_iteration(self):
        # Explicit donor positions/height values avoid using implementation helpers.
        donors = {(0, 0): -3., (0, 4): 7., (2, 1): 2., (3, 3): 8., (4, 0): 1.}
        xyz = [(col - 2., 2. - row, z) for (row, col), z in donors.items()]
        for radius in (1, 2, 64):
            with self.subTest(radius=radius):
                result = _run(xyz, [1] * len(xyz), radius_cells=radius,
                              masks=[np.zeros((64, 64), np.uint8)])
                for row in range(5):
                    for col in range(5):
                        heights = [z for (r, c), z in donors.items()
                                   if (r, c) != (row, col)
                                   and abs(r - row) <= radius and abs(c - col) <= radius]
                        self.assertEqual(result["neighbor_count"][row, col], len(heights))
                        if (row, col) not in donors and heights:
                            self.assertTrue(result["candidate_mask"][row, col])
                            self.assertAlmostEqual(result["candidate_heights_global"][row, col],
                                                   sum(heights) / len(heights))
                        else:
                            self.assertFalse(result["candidate_mask"][row, col])

    def test_half_open_xy_boundaries_and_internal_grid_edges(self):
        points = np.array([[-2.5, -2.5, 1.], [-.5, .5, 2.], [0, 2.5, 3.], [2.5, 0, 4.]])
        result = _run(points, [1, 2, 1, 1], radius_cells=1)
        self.assertEqual(result["observed_mask"].sum(), 2)
        self.assertEqual(result["observed_labels"][4, 0], 1)
        self.assertEqual(result["observed_labels"][1, 2], 2)
        # Decimal cell boundaries should snap only arithmetic roundoff.
        boundary = fill_bev_from_neighbor_heights(
            np.array([[.4, .4, 2.]]), np.array([1], np.uint8), [_camera()],
            [np.zeros((64, 64), np.uint8)], roi_size=2., resolution=.2)
        self.assertTrue(boundary["observed_mask"][2, 7])

    def test_outside_image_remains_unfilled(self):
        result = _run([(0, 0, 2)], [1], cameras=[_camera(principal=-100.)], radius_cells=1)
        self.assertTrue(result["candidate_mask"].any())
        self.assertFalse(result["camera_count"].any())
        self.assertFalse(result["inferred_mask"].any())

    def test_invalid_configuration_rejected(self):
        for kwargs in [
            {"radius_cells": True}, {"radius_cells": 0}, {"radius_cells": 65}, {"radius_cells": 1.5},
            {"num_classes": True}, {"num_classes": 256}, {"num_classes": 1},
            {"plane_ids": ()}, {"plane_ids": (0,)}, {"plane_ids": (1, 1)},
            {"plane_ids": (True,)}, {"plane_ids": (7,)}, {"plane_ids": (255,)},
            {"max_distance": False}, {"max_distance": np.inf}, {"max_distance": 0},
        ]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    _run(**kwargs)

    def test_invalid_or_excessive_grid_rejected(self):
        for roi_size, resolution in [(True, 1), (5, False), (np.nan, 1), (5, 0), (5, .3), (4001, 1)]:
            with self.subTest(roi_size=roi_size, resolution=resolution):
                with self.assertRaises(ValueError):
                    fill_bev_from_neighbor_heights(np.empty((0, 3)), np.empty(0, np.uint8),
                                                  [_camera()], [np.ones((64, 64), np.uint8)],
                                                  roi_size=roi_size, resolution=resolution)

    def test_invalid_point_inputs_rejected(self):
        for xyz, labels in [
            ([[np.nan, 0, 0]], [1]), ([[0, np.inf, 0]], [1]), ([[0, 0]], [1]),
            ([[0, 0, 0]], [True]), ([[0, 0, 0]], [1.]), ([[0, 0, 0]], [-1]),
            ([[0, 0, 0]], [255]), ([[0, 0, 0]], []),
        ]:
            with self.subTest(xyz=xyz, labels=labels):
                with self.assertRaises(ValueError):
                    fill_bev_from_neighbor_heights(np.asarray(xyz), np.asarray(labels), [_camera()],
                                                  [np.ones((64, 64), np.uint8)], roi_size=5, resolution=1)

    def test_invalid_calibration_and_masks_rejected_even_without_donors(self):
        for change in [
            "missing_pose", "nan_pose", "bad_rigid", "singular_intrinsic", "negative_focal",
            "bad_size", "bad_width", "bad_mask", "negative_mask", "boolean_mask", "duplicate_names",
        ]:
            with self.subTest(change=change):
                camera, mask = _camera(), np.ones((64, 64), np.uint8)
                cameras, masks = [camera], [mask]
                if change == "missing_pose":
                    del camera["ego_pose"]
                elif change == "nan_pose":
                    camera["ego_pose"]["translation"][0] = np.nan
                elif change == "bad_rigid":
                    camera["camera_to_global"][0, 0] = 2
                elif change == "singular_intrinsic":
                    camera["intrinsic"][:] = 0
                elif change == "negative_focal":
                    camera["intrinsic"][0, 0] = -1
                elif change == "bad_size":
                    camera["image_size_wh"] = (63, 64)
                elif change == "bad_width":
                    camera["width"] = True
                elif change == "bad_mask":
                    mask[0, 0] = 7
                elif change == "negative_mask":
                    masks[0] = np.full((64, 64), -1, dtype=np.int8)
                elif change == "boolean_mask":
                    masks[0] = mask.astype(bool)
                elif change == "duplicate_names":
                    cameras.append(deepcopy(camera))
                    masks.append(mask.copy())
                with self.assertRaises(ValueError):
                    _run(cameras=cameras, masks=masks)


class TestAlignedElevationFill(unittest.TestCase):
    @staticmethod
    def run_aligned(scene_points, labels, record, *, origin=(0., 0.), resolution=.5,
                    transform=None, rectangle=None, cameras=None, masks=None, **kwargs):
        transform = np.eye(4) if transform is None else transform
        scene_points = np.asarray(scene_points, dtype=float).reshape(-1, 3)
        xyz = scene_points @ transform[:3, :3].T + transform[:3, 3]
        flat = {"resolution": resolution, "origin": list(origin), "record": record}
        if rectangle is not None:
            flat["grid_min_indices"], flat["grid_shape"] = rectangle
        cameras = [_camera()] if cameras is None else cameras
        masks = [np.ones((64, 64), np.uint8)] if masks is None else masks
        return fill_bev_from_neighbor_heights(
            xyz, np.asarray(labels, np.uint8), cameras, masks,
            occupancy_flat=flat, scene_to_global=transform, radius_cells=1, **kwargs)

    def test_original_voxel_winner_rotated_scene_and_negative_lattice(self):
        from tasks.nuscenes_sam3.python.occupancy_grid import build_occupancy_grid, flatten_surface_occupancy

        # XY raw majority is class 1, but neither of its voxels wins class 1.
        # Only the lower voxel wins a surface class (2); that original label is final.
        scene = np.array([[-.75, .25, 2.1]] * 3 + [[-.75, .25, 3.1]] * 5 + [[.25, .25, 4.2]])
        labels = np.array([2, 2, 1, 1, 1, 3, 3, 3, 1], np.uint8)
        occupancy = build_occupancy_grid([(scene, labels)], .5, semantic=True)
        flat = flatten_surface_occupancy(occupancy, (1, 2))
        record = flat["frames"][0]
        self.assertEqual(record["indices"], [[-2, 0], [0, 0]])
        self.assertEqual(record["class_ids"], [2, 1])
        transform = np.array([[0., -1., 0., 10.], [1., 0., 0., 20.],
                              [0., 0., 1., 3.], [0., 0., 0., 1.]])
        camera = _camera(camera_xyz=(10, 20, 20), ego_xyz=(700, -900, 0), yaw=.37)
        mask = np.zeros((64, 64), np.uint8)
        # Target scene (-.25,.25) -> global (9.75,19.75,6.15).
        # Camera coordinates (-.25,.25,13.85): floor(u,v)=(30,31).
        mask[31, 30] = 2
        result = self.run_aligned(scene, labels, record, transform=transform,
                                  cameras=[camera], masks=[mask])
        self.assertEqual(result["labels"].shape, (3, 5))
        self.assertEqual(result["metadata"]["grid_min_indices"], [-3, -1])
        self.assertEqual(result["metadata"]["resolution"], .5)
        np.testing.assert_array_equal(result["grid_origin_scene"], [-1.5, -.5])
        np.testing.assert_array_equal(result["metadata"]["bounds_xy_scene"], [-1.5, -.5, 1., 1.])
        self.assertEqual(result["labels"][1, 1], 2)
        self.assertAlmostEqual(result["heights_global"][1, 1], 5.1)
        self.assertEqual(result["labels"][1, 3], 1)  # Mask 2 cannot change original class 1.
        self.assertEqual(result["neighbor_count"][1, 2], 2)
        self.assertAlmostEqual(result["heights_global"][1, 2], 6.15)
        self.assertTrue(result["inferred_mask"][1, 2])
        expected = transform.copy()
        expected[:3, 3] = [9.75, 19.75, 3.]
        np.testing.assert_allclose(result["global_from_bev"], expected)
        sparse = {tuple(key): (int(label), float(z), bool(inferred)) for key, label, z, inferred in zip(
            result["sparse_indices"], result["sparse_class_ids"],
            result["sparse_heights_global"], result["sparse_inferred_mask"])}
        self.assertEqual(sparse[(-2, 0)], (2, 5.1, False))
        self.assertEqual(sparse[(0, 0)], (1, 7.2, False))
        self.assertEqual(sparse[(-1, 0)], (2, 6.15, True))

    def test_tilted_scene_projects_scene_xy_at_estimated_global_height(self):
        cosine = np.sqrt(3.) / 2
        transform = np.array([[cosine, 0., .5, 10.], [0., 1., 0., 20.],
                              [-.5, 0., cosine, 3.], [0., 0., 0., 1.]])
        # Donor global Z=3-.5*.25+cos(30)*2. Target scene XY=(.75,.25),
        # so its scene Z must increase by .25/cos(30) to keep that GLOBAL Z.
        # Its global x is 10+cos(30)*.75+.5*(2+.25/cos(30)) =11.79356...
        # Downward camera: floor(u,v)=(33,30), at Z=4.60705... .
        mask = np.zeros((64, 64), np.uint8)
        mask[30, 33] = 2
        result = self.run_aligned([(.25, .25, 2)], [1],
                                  {"indices": [[0, 0]], "class_ids": [1]}, transform=transform,
                                  cameras=[_camera(camera_xyz=(10, 20, 20))], masks=[mask])
        self.assertTrue(result["inferred_mask"][1, 2])
        self.assertEqual(result["labels"][1, 2], 2)
        self.assertAlmostEqual(result["heights_global"][1, 2], 3 - .125 + 2 * cosine)

    def test_shifted_origin_explicit_rectangle_edges_and_blockers(self):
        origin = (.15, -.35)
        record = {"indices": [[-2, -1], [1, 0]], "class_ids": [2, 1], "point_counts": [1, 1]}
        # Exact lower cell corner, just below excluded upper x/y edges, blockers,
        # and a raw surface cell absent from the authoritative observations.
        points = [(-.85, -.85, 2), (.9, -.1, 4), (-.1, -.6, 50),
                  (.4, -.6, 0), (-.6, -.1, 70), (1.15, -.6, 2), (.4, .15, 2)]
        result = self.run_aligned(points, [2, 1, 3, 0, 1, 1, 1], record,
                                  origin=origin, rectangle=([-2, -1], [2, 4]))
        self.assertEqual(result["labels"].shape, (2, 4))
        self.assertEqual(result["observed_labels"][1, 0], 2)
        self.assertEqual(result["observed_labels"][0, 3], 1)
        self.assertEqual(result["observed_mask"].sum(), 2)
        self.assertFalse(result["candidate_mask"][1, 1])  # Non-surface veto.
        self.assertTrue(result["candidate_mask"][1, 2])  # Unknown point does not veto.
        self.assertTrue(result["candidate_mask"][0, 0])
        self.assertFalse(result["observed_mask"][0, 0])  # Raw surface never becomes a donor.
        self.assertEqual(result["neighbor_count"][0, 1], 1)
        np.testing.assert_allclose(result["grid_origin_scene"], [-.85, -.85])
        np.testing.assert_allclose(result["metadata"]["bounds_xy_scene"], [-.85, -.85, 1.15, .15])
        np.testing.assert_array_equal(np.isfinite(result["heights_global"]),
                                      result["observed_mask"] | result["inferred_mask"])

    def test_expanded_bounds_preserve_distant_originals_without_roi_clipping(self):
        record = {"indices": [[-10, -2], [20, 1]], "class_ids": [1, 2]}
        result = self.run_aligned([(-4.75, -.75, 2), (10.25, .75, 4)], [1, 2], record,
                                  roi_size=.1)
        # The scene lattice overrides the legacy .2 resolution and tiny ego ROI.
        self.assertEqual(result["cell_resolution"], .5)
        self.assertEqual(result["observed_mask"].sum(), 2)
        self.assertEqual(result["labels"].shape, (6, 33))

    def test_only_original_record_cells_donate_and_no_recursive_fill(self):
        record = {"indices": [[0, 0]], "class_ids": [1]}
        result = self.run_aligned([(.25, .25, 2), (.75, .25, 80)], [1, 2], record,
                                  rectangle=([-2, -2], [5, 5]))
        self.assertEqual(result["observed_mask"].sum(), 1)
        self.assertEqual(result["candidate_mask"].sum(), 8)
        self.assertEqual(result["neighbor_count"][2, 3], 1)
        self.assertEqual(result["candidate_heights_global"][2, 3], 2)
        self.assertFalse(result["candidate_mask"][2, 4])

    def test_empty_record_and_input_immutability(self):
        record = {"indices": [], "class_ids": [], "point_counts": []}
        result = self.run_aligned([], [], record)
        self.assertEqual(result["labels"].shape, (1, 1))
        self.assertEqual(result["sparse_indices"].shape, (0, 2))
        self.assertEqual(result["sparse_indices"].dtype, np.int64)
        self.assertFalse(result["candidate_mask"].any())
        flat = {"resolution": .5, "origin": [0., 0.],
                "record": {"indices": np.array([[-1, 0]]), "class_ids": np.array([2]), "point_counts": [1]}}
        before = deepcopy(flat)
        for array in (flat["record"]["indices"], flat["record"]["class_ids"]):
            array.flags.writeable = False
        fill_bev_from_neighbor_heights(np.array([[-.25, .25, 2.]]), np.array([2], np.uint8),
                                      [_camera()], [np.ones((64, 64), np.uint8)],
                                      occupancy_flat=flat, scene_to_global=np.eye(4))
        np.testing.assert_array_equal(flat["record"]["indices"], before["record"]["indices"])
        np.testing.assert_array_equal(flat["record"]["class_ids"], before["record"]["class_ids"])
        self.assertEqual(flat["origin"], before["origin"])

    def test_aligned_grid_alias_matches_occupancy_flat(self):
        record = {"indices": [[0, 0]], "class_ids": [1]}
        expected = self.run_aligned([(.25, .25, 2)], [1], record)
        actual = fill_bev_from_neighbor_heights(
            np.array([[.25, .25, 2.]]), np.array([1], np.uint8), [_camera()],
            [np.ones((64, 64), np.uint8)], radius_cells=1,
            aligned_grid={"resolution": .5, "origin": [0, 0], "observed_record": record,
                          "scene_to_global": np.eye(4)})
        for key, value in expected.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(actual[key], value)
        self.assertEqual(actual["metadata"], expected["metadata"])

    def test_invalid_schema_transforms_and_bounds_rejected(self):
        base = {"resolution": .5, "origin": [0, 0],
                "record": {"indices": [[0, 0]], "class_ids": [1], "point_counts": [1]}}
        changes = [
            {"resolution": 0}, {"resolution": True}, {"origin": [0, 0, 0]},
            {"origin": [0, np.nan]}, {"record": None},
            {"record": {"indices": [[0., 0.]], "class_ids": [1]}},
            {"record": {"indices": [[0, 0, 0]], "class_ids": [1]}},
            {"record": {"indices": [[0, 0], [0, 0]], "class_ids": [1, 2]}},
            {"record": {"indices": [[0, 0]], "class_ids": [True]}},
            {"record": {"indices": [[0, 0]], "class_ids": [3]}},
            {"record": {"indices": [[0, 0]], "class_ids": [0]}},
            {"record": {"indices": [[0, 0]], "class_ids": [1.]}},
            {"record": {"indices": [[0, 0]], "class_ids": []}},
            {"record": {"indices": [[0, 0]], "class_ids": [1], "point_counts": [0]}},
            {"record": {"indices": [[0, 0]], "class_ids": [1], "point_counts": [1.]}},
            {"grid_min_indices": [0, 0]}, {"grid_shape": [1, 1]},
            {"grid_min_indices": [1, 0], "grid_shape": [1, 1]},
            {"grid_min_indices": [0, 0], "grid_shape": [0, 1]},
            {"grid_min_indices": [0, 0], "grid_shape": [1., 1.]},
            {"grid_min_indices": [0, 0], "grid_shape": [4001, 4001]},
            {"record": {"indices": [[-100000, 0], [100000, 0]], "class_ids": [1, 1]},
             "grid_min_indices": [-100001, -100], "grid_shape": [201, 200003]},
        ]
        for change in changes:
            with self.subTest(change=change):
                flat = {**base, **change}
                with self.assertRaises(ValueError):
                    fill_bev_from_neighbor_heights(np.array([[.25, .25, 2.]]), np.array([1], np.uint8),
                                                  [_camera()], [np.ones((64, 64), np.uint8)],
                                                  occupancy_flat=flat, scene_to_global=np.eye(4))
        for transform in (np.diag([2., 1., 1., 1.]), np.full((4, 4), np.nan), np.eye(3),
                          np.array([[0., 0., 1., 0.], [0., 1., 0., 0.],
                                    [-1., 0., 0., 0.], [0., 0., 0., 1.]])):
            with self.subTest(transform=transform):
                with self.assertRaises(ValueError):
                    fill_bev_from_neighbor_heights(
                        np.array([[.25, .25, 2.]]), np.array([1], np.uint8), [_camera()],
                        [np.ones((64, 64), np.uint8)], occupancy_flat=base, scene_to_global=transform)
        for kwargs in ({"occupancy_flat": base}, {"scene_to_global": np.eye(4)},
                       {"aligned_grid": {}}, {"aligned_grid": {}, "occupancy_flat": base}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    _run(**kwargs)
        with self.assertRaisesRegex(ValueError, "matching its winning class"):
            self.run_aligned([(.25, .25, 2)], [2], base["record"])


if __name__ == "__main__":
    unittest.main()
