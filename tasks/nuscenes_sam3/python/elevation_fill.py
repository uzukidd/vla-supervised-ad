"""Fill BEV holes using observed surface-cell heights and current camera masks.

English API notes are followed by Chinese notes below. Coordinates and heights
are global metres; only the returned BEV layer changes, never input point labels.
中文：坐标和高程使用全局米制坐标；只生成 BEV 图层，不修改原始点标签。
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from tasks.flat_ground.python.geometry import bev_ground_grid, ego_yaw_frame


_MAX_CHUNK_CANDIDATES = 65_536


def _integer(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    if not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return int(value)


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and positive")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _numeric(value, name, shape=None):
    try:
        array = np.asarray(value)
        if array.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain finite real numbers")
        with np.errstate(over="ignore", invalid="ignore"):
            array = array.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain finite real numbers") from error
    if not np.isfinite(array).all() or (shape is not None and array.shape != shape):
        raise ValueError(f"{name} must be finite" + (f" with shape {shape}" if shape else ""))
    return array


def _calibration(camera, mask):
    if not isinstance(camera, Mapping):
        raise ValueError("camera records must be mappings")
    name = camera.get("camera")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("camera records require a nonempty camera name")
    for key in ("ego_pose", "camera_to_global", "intrinsic"):
        if key not in camera:
            raise ValueError(f"camera record requires {key}")
    frame = ego_yaw_frame(camera["ego_pose"], 0.)
    transform = _numeric(camera["camera_to_global"], "camera_to_global", (4, 4))
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-7)):
        raise ValueError("camera_to_global must be a proper rigid 4x4 transform")
    intrinsic = _numeric(camera["intrinsic"], "intrinsic", (3, 3))
    if (intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0
            or not np.allclose(intrinsic[2], [0, 0, 1], rtol=0, atol=1e-8)
            or abs(np.linalg.det(intrinsic)) <= 1e-12):
        raise ValueError("intrinsic must be an invertible pinhole camera matrix")
    height, width = mask.shape
    if "image_size_wh" in camera:
        size = np.asarray(camera["image_size_wh"])
        if (size.shape != (2,) or size.dtype.kind not in "iu"
                or tuple(size) != (width, height)):
            raise ValueError("mask dimensions do not match image_size_wh")
    for key, expected in (("width", width), ("height", height)):
        if key in camera:
            if _integer(camera[key], key, 1, np.iinfo(np.int32).max) != expected:
                raise ValueError("mask dimensions do not match camera width/height")
    return name, frame, transform, intrinsic


def _box_sum(array, radius):
    """Clipped square sum in O(HW), independent of radius. / 积分图方窗求和。"""
    height, width = array.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.float64)
    integral[1:, 1:] = array
    np.cumsum(integral, axis=0, out=integral)
    np.cumsum(integral, axis=1, out=integral)
    rows, cols = np.arange(height), np.arange(width)
    top, bottom = np.maximum(rows - radius, 0), np.minimum(rows + radius + 1, height)
    left, right = np.maximum(cols - radius, 0), np.minimum(cols + radius + 1, width)
    return (integral[bottom[:, None], right] - integral[top[:, None], right]
            - integral[bottom[:, None], left] + integral[top[:, None], left])


def _majority(cells, classes):
    """Return sparse winning cells/classes and pair counts; smaller IDs win ties."""
    pairs, inverse, counts = np.unique(cells * 256 + classes, return_inverse=True, return_counts=True)
    pair_cells, pair_classes = pairs // 256, pairs % 256
    order = np.lexsort((pair_classes, -counts, pair_cells))
    first = np.r_[True, np.diff(pair_cells[order]) != 0]
    chosen = order[first]
    return pair_cells, pair_classes, chosen, inverse, counts


def _lattice_integers(value, name, shape=None):
    array = np.asarray(value)
    if array.dtype.kind not in "iu" or (shape is not None and array.shape != shape):
        raise ValueError(f"{name} must contain integers" + (f" with shape {shape}" if shape else ""))
    # Keeping indices in this range makes cell centres representable in float64.
    if np.any(array < -(2 ** 50)) or np.any(array > 2 ** 50):
        raise ValueError(f"{name} exceeds the supported lattice index range")
    return array.astype(np.int64, copy=False)


def _aligned_observations(xyz, labels, occupancy_flat, scene_to_global, eligible, radius):
    """Rasterize authoritative sparse XY cells. / 在原始场景格网上保留稀疏标签。"""
    if not isinstance(occupancy_flat, Mapping):
        raise ValueError("occupancy_flat must be a single-record mapping")
    resolution = _positive(occupancy_flat.get("resolution"), "occupancy_flat resolution")
    origin = _numeric(occupancy_flat.get("origin"), "occupancy_flat origin", (2,))
    transform = _numeric(scene_to_global, "scene_to_global", (4, 4))
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-7)):
        raise ValueError("scene_to_global must be a proper rigid 4x4 transform")
    if abs(rotation[2, 2]) <= 1e-10:
        raise ValueError("scene_to_global must allow global heights over scene XY")
    record = occupancy_flat.get("record")
    if not isinstance(record, Mapping):
        raise ValueError("occupancy_flat requires a single record mapping")
    indices = np.asarray(record.get("indices"))
    if indices.shape == (0,):
        indices = np.empty((0, 2), dtype=np.int64)
    if indices.ndim != 2 or indices.shape[1] != 2:
        raise ValueError("occupancy_flat record indices must have integer shape (N, 2)")
    indices = _lattice_integers(indices, "occupancy_flat record indices")
    count = len(indices)
    classes = np.asarray(record.get("class_ids"))
    if count == 0 and classes.shape == (0,):
        classes = np.empty(0, dtype=np.uint8)
    if (classes.shape != (count,) or classes.dtype.kind not in "iu"
            or np.any(classes < 1) or np.any(classes > 254)):
        raise ValueError("occupancy_flat class_ids must be integer IDs in 1..254 aligned with indices")
    classes = classes.astype(np.uint8, copy=False)
    if not eligible[classes].all():
        raise ValueError("occupancy_flat class_ids must belong to plane_ids")
    if len(np.unique(indices, axis=0)) != count:
        raise ValueError("occupancy_flat record indices must be unique")
    if "point_counts" in record:
        counts = np.asarray(record["point_counts"])
        if count == 0 and counts.shape == (0,):
            counts = np.empty(0, dtype=np.uint64)
        if counts.shape != (count,) or counts.dtype.kind not in "iu" or np.any(counts <= 0):
            raise ValueError("occupancy_flat point_counts must be positive integers aligned with indices")
    explicit_min = "grid_min_indices" in occupancy_flat
    explicit_shape = "grid_shape" in occupancy_flat
    if explicit_min != explicit_shape:
        raise ValueError("grid_min_indices and grid_shape must be supplied together")
    if explicit_min:
        minimum = _lattice_integers(occupancy_flat["grid_min_indices"], "grid_min_indices", (2,))
        shape_array = _lattice_integers(occupancy_flat["grid_shape"], "grid_shape", (2,))
        height, width = map(int, shape_array)
    elif count:
        minimum = indices.min(axis=0) - radius
        maximum = indices.max(axis=0) + radius
        width, height = map(int, maximum - minimum + 1)
    else:
        minimum = np.zeros(2, dtype=np.int64)
        height = width = 1
    if height < 1 or width < 1 or height * width > 16_000_000:
        raise ValueError("aligned grid must contain 1..16,000,000 cells")
    if (np.any(indices < minimum)
            or np.any(indices >= minimum + [width, height])):
        raise ValueError("aligned grid rectangle must preserve every occupancy_flat record cell")
    with np.errstate(over="ignore", invalid="ignore"):
        low = origin + minimum * resolution
        extent = np.array([width, height]) * resolution
        center = low + extent / 2
    if not np.isfinite(np.r_[low, extent, center]).all():
        raise ValueError("aligned grid coordinates must remain finite")
    x = (np.arange(width) + .5) * resolution - extent[0] / 2
    y = extent[1] / 2 - (np.arange(height) + .5) * resolution
    local_xy = np.stack(np.meshgrid(x, y), axis=-1)
    centered = np.eye(4)
    centered[:2, 3] = center
    global_from_bev = transform @ centered
    shape = (height, width)
    flat_size = height * width
    observed_labels = np.zeros(flat_size, dtype=np.uint8)
    observed_cells = (height - 1 - (indices[:, 1] - minimum[1])) * width + indices[:, 0] - minimum[0]
    observed_labels[observed_cells] = classes
    observed_mask = observed_labels != 0
    with np.errstate(over="ignore", invalid="ignore"):
        scene = (xyz - transform[:3, 3]) @ rotation
        offsets = (scene[:, :2] - origin) / resolution
    if not np.isfinite(offsets).all():
        raise ValueError("transformed point scene XY must remain finite")
    nearest = np.rint(offsets)
    tolerance = 8 * np.finfo(np.float64).eps * np.maximum(1., np.abs(offsets))
    offsets = np.where(np.abs(offsets - nearest) <= tolerance, nearest, offsets)
    inside = ((offsets >= minimum) & (offsets < minimum + [width, height])).all(axis=1)
    keys = np.floor(offsets[inside]).astype(np.int64) - minimum
    cell_ids = (height - 1 - keys[:, 1]) * width + keys[:, 0]
    inside_labels = labels[inside]
    matching = observed_mask[cell_ids] & (inside_labels == observed_labels[cell_ids])
    counts = np.bincount(cell_ids[matching], minlength=flat_size)
    with np.errstate(over="ignore", invalid="ignore"):
        sums = np.bincount(cell_ids[matching], weights=xyz[inside, 2][matching], minlength=flat_size)
    if np.any(counts[observed_mask] == 0):
        raise ValueError("every occupancy_flat observed cell needs points matching its winning class")
    heights = np.full(flat_size, np.nan)
    heights[observed_mask] = sums[observed_mask] / counts[observed_mask]
    if not np.isfinite(heights[observed_mask]).all():
        raise ValueError("observed cell heights must remain finite")
    blocked = np.zeros(flat_size, dtype=bool)
    non_surface = (inside_labels != 0) & ~eligible[inside_labels]
    blocked[cell_ids[non_surface]] = True
    blocked &= ~observed_mask
    grid = {
        "resolution": resolution, "shape": shape, "grid_shape": list(shape),
        "height": height, "width": width, "roi_size": None,
        "x_min": -extent[0] / 2, "x_max": extent[0] / 2,
        "y_min": -extent[1] / 2, "y_max": extent[1] / 2,
        "column_axis": "+x", "row_axis": "-y",
        "coordinate_convention": "scene lattice; cell centres",
        "lattice_origin_scene": origin.tolist(), "grid_origin_scene": low.tolist(),
        "grid_min_indices": minimum.tolist(), "scene_to_global": transform.tolist(),
    }
    return local_xy, grid, global_from_bev, observed_labels, heights, observed_mask, blocked


def fill_bev_from_neighbor_heights(xyz_global, point_labels, cameras, masks,
                                  roi_size=100., resolution=.2, plane_ids=(1, 2),
                                  num_classes=7, radius_cells=2, max_distance=80., *,
                                  occupancy_flat=None, scene_to_global=None, aligned_grid=None):
    """Return observed/inferred semantic BEV grids; 中文说明见下段。

    Cameras use the existing ``camera``, ``ego_pose``, ``camera_to_global`` and
    ``intrinsic`` records; masks are aligned full-resolution integer arrays.
    CAM_FRONT supplies ego XY/yaw (first camera if absent); the frame origin
    is global Z=0, columns +x, rows -y, with lower-inclusive/upper-exclusive
    XY bounds matching the existing fixed BEV raster. All point labels are 0..254.
    Only labels in ``plane_ids`` observe a surface. Their per-cell point-count
    majority wins, ties choose the smaller ID, and the observed height is the
    mean global Z of points of that WINNING class, excluding other classes.

    A cell with no surface observation but any labeled non-surface point is
    blocked; unknown label 0 does not block. Candidate holes have at least one
    original observed surface donor within a clipped square radius, excluding
    the center. Neighbor height is an equal-CELL-weight mean, independent of
    donor point counts. Filled cells never become donors in this call.

    Project only candidate cell centers at that estimated global Z. Each camera
    has one vote, using full camera calibration, camera depth >1 m, slant range
    <= max_distance, a one-pixel UV margin and floor(u), floor(v). Only nonzero
    plane_ids vote; majority wins, ties choose the smaller ID. ``camera_count``
    counts valid projections, ``vote_count`` all accepted surface votes, and
    ``conflict`` two or more distinct accepted classes, including resolved ties.
    These evidence arrays are zero for observed/non-candidate cells.

    All grid arrays are HxW: labels/observed_labels uint8; heights_global and
    candidate_heights_global float64; masks/conflict bool; neighbor_count and
    vote_count uint32; camera_count uint8. candidate_mask requires a donor.
    heights_global is finite only for observed or semantically accepted filled
    cells; candidate_heights_global keeps every candidate estimate for inspection.
    global_from_bev is 4x4 float64. Inputs are never mutated or relabeled.

    With ``occupancy_flat`` and ``scene_to_global`` supplied together, use the
    original scene XY lattice instead of ego yaw/ROI. The single-record mapping
    requires ``resolution``, ``origin`` (2,), and ``record`` with unique integer
    ``indices`` (N,2), ``class_ids`` (N,) in plane_ids, and optional positive
    integer ``point_counts`` (N,). Record winners are copied exactly; global Z
    averages input points of that class in that scene XY cell. Missing matching
    points are an error. Optional paired ``grid_min_indices`` (ix_min,iy_min)
    and ``grid_shape`` (H,W) bound the rectangle and must include all record cells.
    Otherwise bounds cover record extents plus radius_cells (empty: 1x1 at 0,0).
    The rectangle has at most 16M cells; roi_size/resolution arguments do not
    determine it. scene_to_global must be a rigid 4x4 transform with nonvertical
    scene Z. Candidate centers retain their scene XY at estimated global Z.
    global_from_bev places the rectangular BEV center at scene Z=0. Metadata
    includes scene bounds, lattice origin, minimum indices, shape and resolution.
    Aligned results also include grid_origin_scene (low-left XY), cell_resolution,
    and row-major sparse_indices/class_ids/heights_global/inferred_mask for every
    nonzero output cell. ``aligned_grid`` is an alternative single mapping with
    resolution, origin, observed_record, scene_to_global, and optional paired
    min_indices/shape; it cannot be combined with the other alignment arguments.

    中文：同时传入 occupancy_flat 和 scene_to_global 后严格使用原始场景格网；
    resolution、二维 origin、record.indices/class_ids 为必填项，point_counts 可选。
    原始类别直接保留，高程仅平均同格同胜出类别的输入点；缺少对应点时报错。
    grid_min_indices/grid_shape 可指定包含全部观测的矩形，否则按观测范围扩展半径。
    列沿场景 +x、行沿 -y；返回原格网稀疏索引、类别、高程、推断标志及场景边界。
    aligned_grid 是同一接口的单字典形式，使用 observed_record、min_indices、shape。

    中文：仅 plane_ids 指定的已标注表面点参与原始格子投票；平票取较小编号。
    格子高程只平均胜出类别的点。非表面标注独占的格子禁止填充，零标签不阻挡。
    方形邻域只使用原始观测格子，按格子等权平均高程，排除中心且不递归传播。
    在估计全局高程处投影格心，每相机最多一票，只接受表面类别；平票取小编号。
    无语义支持的格子仍为零标签和 NaN 高程，候选高程另行保留供检查。
    """
    num_classes = _integer(num_classes, "num_classes", 2, 255)
    radius_cells = _integer(radius_cells, "radius_cells", 1, 64)
    roi_size, resolution = _positive(roi_size, "roi_size"), _positive(resolution, "resolution")
    max_distance = _positive(max_distance, "max_distance")
    try:
        plane_ids = tuple(plane_ids)
    except TypeError as error:
        raise ValueError("plane_ids must be a nonempty sequence") from error
    if not plane_ids:
        raise ValueError("plane_ids must not be empty")
    plane_ids = tuple(_integer(value, "plane_ids", 1, num_classes - 1) for value in plane_ids)
    if len(set(plane_ids)) != len(plane_ids):
        raise ValueError("plane_ids must be unique")
    plane_ids = tuple(sorted(plane_ids))
    eligible = np.zeros(256, dtype=bool)
    eligible[list(plane_ids)] = True

    xyz = _numeric(xyz_global, "xyz_global")
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz_global must have shape (N, 3)")
    labels = np.asarray(point_labels)
    if labels.shape != (len(xyz),) or labels.dtype.kind not in "iu":
        raise ValueError("point_labels must be an integer vector aligned with xyz_global")
    if np.any(labels < 0) or np.any(labels > 254):
        raise ValueError("point_labels must be in 0..254")
    labels = labels.astype(np.uint8, copy=False)
    if not isinstance(cameras, (list, tuple)) or not 1 <= len(cameras) <= 255:
        raise ValueError("cameras must be a nonempty list of at most 255 records")
    if not isinstance(masks, (list, tuple)) or len(masks) != len(cameras):
        raise ValueError("masks must be aligned with cameras")
    prepared, names = [], []
    for camera, mask in zip(cameras, masks):
        mask = np.asarray(mask)
        if mask.ndim != 2 or not mask.size or mask.dtype.kind not in "iu":
            raise ValueError("masks must be nonempty 2D integer arrays")
        if np.any(mask < 0) or np.any(mask >= num_classes):
            raise ValueError("mask class IDs must be in 0..num_classes-1")
        name, frame, transform, intrinsic = _calibration(camera, mask)
        if name in names:
            raise ValueError("camera names must be unique")
        names.append(name)
        prepared.append((mask, frame, transform, intrinsic))
    reference = names.index("CAM_FRONT") if "CAM_FRONT" in names else 0
    if aligned_grid is not None:
        if occupancy_flat is not None or scene_to_global is not None:
            raise ValueError("aligned_grid cannot be combined with occupancy_flat or scene_to_global")
        if not isinstance(aligned_grid, Mapping):
            raise ValueError("aligned_grid must be a mapping")
        occupancy_flat = {
            "resolution": aligned_grid.get("resolution"), "origin": aligned_grid.get("origin"),
            "record": aligned_grid.get("observed_record"),
        }
        for old_key, new_key in (("min_indices", "grid_min_indices"), ("shape", "grid_shape")):
            if old_key in aligned_grid:
                occupancy_flat[new_key] = aligned_grid[old_key]
        scene_to_global = aligned_grid.get("scene_to_global")
    if (occupancy_flat is None) != (scene_to_global is None):
        raise ValueError("occupancy_flat and scene_to_global must be supplied together")
    if occupancy_flat is not None:
        (local_xy, grid, global_from_bev, observed_labels, heights,
         observed_mask, blocked_cells) = _aligned_observations(
            xyz, labels, occupancy_flat, scene_to_global, eligible, radius_cells)
        shape = local_xy.shape[:2]
    else:
        global_from_bev = prepared[reference][1]
        local_xy, grid = bev_ground_grid(roi_size, resolution)
        shape = local_xy.shape[:2]
        height, width = shape
        flat_size = height * width

        with np.errstate(over="ignore", invalid="ignore"):
            local = (xyz[:, :2] - global_from_bev[:2, 3]) @ global_from_bev[:2, :2]
        if not np.isfinite(local).all():
            raise ValueError("transformed point XY must remain finite")
        # Filter before integer conversion so finite, far-away points cannot overflow.
        inside = ((local[:, 0] >= -roi_size / 2) & (local[:, 0] < roi_size / 2)
                  & (local[:, 1] >= -roi_size / 2) & (local[:, 1] < roi_size / 2))
        xyz_inside, labels_inside = xyz[inside], labels[inside]
        offsets = (local[inside] + roi_size / 2) / resolution
        # Match the existing fixed BEV raster on mathematical cell boundaries.
        nearest = np.rint(offsets)
        tolerance = 8 * np.finfo(np.float64).eps * np.maximum(1., np.abs(offsets))
        offsets = np.where(np.abs(offsets - nearest) <= tolerance, nearest, offsets)
        col = np.clip(np.floor(offsets[:, 0]), 0, width - 1).astype(np.int64)
        y_cell = np.clip(np.floor(offsets[:, 1]), 0, height - 1).astype(np.int64)
        row = height - 1 - y_cell
        cell_id = row * width + col
        surface = eligible[labels_inside]
        surface_ids, surface_labels = cell_id[surface], labels_inside[surface]
        observed_labels = np.zeros(flat_size, dtype=np.uint8)
        heights = np.full(flat_size, np.nan, dtype=np.float64)
        observed_mask = np.zeros(flat_size, dtype=bool)
        if len(surface_ids):
            cells, classes, chosen, inverse, counts = _majority(surface_ids, surface_labels)
            winning_cells = cells[chosen]
            observed_labels[winning_cells] = classes[chosen].astype(np.uint8)
            observed_mask[winning_cells] = True
            # The sparse pair index supplies the winning-class height without HWC grids.
            with np.errstate(over="ignore", invalid="ignore"):
                sums = np.bincount(inverse, weights=xyz_inside[surface, 2], minlength=len(counts))
            heights[winning_cells] = sums[chosen] / counts[chosen]
            if not np.isfinite(heights[winning_cells]).all():
                raise ValueError("observed cell heights must remain finite")

        blocked_cells = np.zeros(flat_size, dtype=bool)
        non_surface = (labels_inside != 0) & ~surface
        blocked_cells[cell_id[non_surface]] = True
        blocked_cells &= ~observed_mask
    observed_2d = observed_mask.reshape(shape)
    donor_count = observed_2d.astype(np.uint32)
    donor_z = np.where(observed_2d, heights.reshape(shape), 0.)
    neighbor_count = _box_sum(donor_count, radius_cells).astype(np.uint32) - donor_count
    height_sum = _box_sum(donor_z, radius_cells) - donor_z
    candidate_mask = (~observed_mask & ~blocked_cells).reshape(shape) & (neighbor_count > 0)
    candidate_heights = np.full(shape, np.nan, dtype=np.float64)
    candidate_heights[candidate_mask] = height_sum[candidate_mask] / neighbor_count[candidate_mask]
    if not np.isfinite(candidate_heights[candidate_mask]).all():
        raise ValueError("neighbor height means must remain finite")

    labels_out = observed_labels.copy().reshape(shape)
    inferred = np.zeros(shape, dtype=bool)
    camera_count = np.zeros(shape, dtype=np.uint8)
    vote_count = np.zeros(shape, dtype=np.uint32)
    conflict = np.zeros(shape, dtype=bool)
    candidate_flat = np.flatnonzero(candidate_mask)
    for start in range(0, len(candidate_flat), _MAX_CHUNK_CANDIDATES):
        selected = candidate_flat[start:start + _MAX_CHUNK_CANDIDATES]
        xy = local_xy.reshape(-1, 2)[selected]
        local_z = (candidate_heights.flat[selected] - global_from_bev[2, 3]
                   - xy @ global_from_bev[2, :2]) / global_from_bev[2, 2]
        local_points = np.column_stack((xy, local_z))
        points = local_points @ global_from_bev[:3, :3].T + global_from_bev[:3, 3]
        if not np.isfinite(points).all():
            raise ValueError("candidate global points must remain finite")
        vote_cells, vote_classes = [], []
        for mask, _, camera_to_global, intrinsic in prepared:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                camera_points = (points - camera_to_global[:3, 3]) @ camera_to_global[:3, :3]
                projected = camera_points @ intrinsic.T
                uv = projected[:, :2] / projected[:, 2, None]
                distance = np.linalg.norm(camera_points, axis=1)
            valid = ((camera_points[:, 2] > 1.) & (distance <= max_distance)
                     & np.isfinite(uv).all(axis=1)
                     & (uv[:, 0] >= 1) & (uv[:, 0] < mask.shape[1] - 1)
                     & (uv[:, 1] >= 1) & (uv[:, 1] < mask.shape[0] - 1))
            hits = np.flatnonzero(valid)
            if not len(hits):
                continue
            flat_indices = selected[hits]
            camera_count.flat[flat_indices] += 1
            pixels = np.floor(uv[hits]).astype(np.int64)
            classes = mask[pixels[:, 1], pixels[:, 0]]
            accepted = eligible[classes]
            if np.any(accepted):
                vote_cells.append(flat_indices[accepted])
                vote_classes.append(classes[accepted])
                vote_count.flat[flat_indices[accepted]] += 1
        if vote_cells:
            cells, classes, chosen, _, _ = _majority(np.concatenate(vote_cells), np.concatenate(vote_classes))
            chosen_cells = cells[chosen]
            labels_out.flat[chosen_cells] = classes[chosen].astype(np.uint8)
            inferred.flat[chosen_cells] = True
            distinct_cells, distinct_counts = np.unique(cells, return_counts=True)
            conflict.flat[distinct_cells] = distinct_counts > 1

    heights_out = heights.reshape(shape)
    heights_out[inferred] = candidate_heights[inferred]
    result = {
        "labels": labels_out, "observed_labels": observed_labels.reshape(shape),
        "heights_global": heights_out, "observed_mask": observed_2d,
        "inferred_mask": inferred, "candidate_mask": candidate_mask,
        "candidate_heights_global": candidate_heights, "neighbor_count": neighbor_count,
        "camera_count": camera_count, "vote_count": vote_count, "conflict": conflict,
        "global_from_bev": global_from_bev.copy(),
        "metadata": {
            **grid, "reference_camera": names[reference], "plane_z_global_m": 0.,
            "bev_frame": "ego XY and yaw at global Z=0; columns +x, rows -y",
            "observed_class": "point-count majority over plane_ids; ties smallest class ID",
            "observed_height": "mean global Z of points belonging to the winning cell class",
            "neighbor_height": "equal-cell mean of original observed cell heights",
            "radius_cells": radius_cells, "neighborhood": "clipped square; center excluded",
            "donor_cells": "original observed cells only; no recursive fills",
            "blocked_cells": "labeled non-surface-only cells; observed surface takes precedence",
            "candidate_mask": "unobserved, unblocked cells with at least one original donor",
            "projection": "cell center at neighbor mean global Z; floor(u), floor(v)",
            "image_margin_pixels": 1, "min_camera_depth_m": 1.,
            "max_camera_distance_m": max_distance, "plane_ids": list(plane_ids),
            "num_classes": num_classes, "cameras": names,
            "fusion": "one surface vote per camera; majority; ties smallest class ID",
            "camera_count": "geometrically valid candidate projections",
            "vote_count": "all accepted surface camera votes, including conflicting votes",
            "conflict": "at least two distinct accepted surface classes",
            "source": "supplied labeled surface points and current camera masks",
            "point_labels_modified": False,
        },
    }
    if occupancy_flat is not None:
        rows, cols = np.nonzero(labels_out)
        minimum = np.asarray(grid["grid_min_indices"], dtype=np.int64)
        result.update({
            "grid_origin_scene": np.asarray(grid["grid_origin_scene"], dtype=np.float64),
            "cell_resolution": grid["resolution"],
            "sparse_indices": np.column_stack((cols + minimum[0], shape[0] - 1 - rows + minimum[1])),
            "sparse_class_ids": labels_out[rows, cols].copy(),
            "sparse_heights_global": heights_out[rows, cols].copy(),
            "sparse_inferred_mask": inferred[rows, cols].copy(),
        })
        low = result["grid_origin_scene"]
        result["metadata"].update({
            "resolution_m_per_pixel": grid["resolution"],
            "bounds_xy_scene": [float(low[0]), float(low[1]),
                                float(low[0] + shape[1] * grid["resolution"]),
                                float(low[1] + shape[0] * grid["resolution"])],
            "bev_frame": "scene XY lattice centered at scene Z=0; columns +x, rows -y",
            "observed_class": "authoritative occupancy_flat record class_ids; preserved exactly",
            "source": "original flattened occupancy winners, matching point heights and current camera masks",
        })
        result["metadata"].pop("plane_z_global_m")
    return result
