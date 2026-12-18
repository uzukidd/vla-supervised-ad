"""Voxelize Occ3D evidence and compute sensor visibility in an XYZ ego grid."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
from operator import index

import numpy as np

FREE = 17
UNKNOWN = 255


def _vector(values, name):
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite XYZ vector")
    return vector


def _resolution(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("resolution must be finite and positive")
    return value


def _points(values):
    points = np.asarray(values, dtype=np.float64)
    if points.shape == (0,):
        points = points.reshape(0, 3)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    return points


def _flat_cells(cells, shape):
    return (cells[:, 0] * shape[1] + cells[:, 1]) * shape[2] + cells[:, 2]


def _inside(points, lower, upper):
    return ((points >= lower) & (points < upper)).all(axis=1)


def _voxel_cells(points, lower, upper, resolution, shape):
    valid = _inside(points, lower, upper)
    cells = np.floor((points[valid] - lower) / resolution).astype(np.intp)
    cells = np.minimum(cells, np.asarray(shape) - 1)  # rounding immediately below upper
    return _flat_cells(cells, shape), valid


def voxelize(sources, lower, upper, resolution):
    """Return uint8 semantics and Boolean occupancy, both indexed as [X, Y, Z].

    Each source is an (ego_xyz, class_ids) pair, in ascending priority order.
    The highest-priority source in a cell wins. Its most frequent specific
    class (1–16) wins ties by smaller ID. IDs 0 and 255 provide geometry only.
    """
    lower = _vector(lower, "lower")
    upper = _vector(upper, "upper")
    resolution = _resolution(resolution)
    cells_per_axis = (upper - lower) / resolution
    rounded = np.rint(cells_per_axis)
    if (np.any(rounded <= 0) or np.any(rounded >= np.iinfo(np.intp).max)
            or not np.allclose(rounded, cells_per_axis, rtol=0, atol=1e-8)):
        raise ValueError("bounds must span a positive integer number of voxels on each axis")
    shape = tuple(int(size) for size in rounded)
    count = prod(shape)
    semantics = np.zeros(count, dtype=np.uint8)
    occupied = np.zeros(count, dtype=bool)
    for xyz, labels in sources:
        xyz = _points(xyz)
        labels = np.asarray(labels)
        if labels.shape != (len(xyz),) or (labels.size and not np.issubdtype(labels.dtype, np.integer)):
            raise ValueError("source labels must be an integer vector aligned with points")
        if np.any((labels < 0) | ((labels >= FREE) & (labels != UNKNOWN))):
            raise ValueError("source labels must be occupied IDs 0–16 or unknown ID 255")
        flat, valid = _voxel_cells(xyz, lower, upper, resolution, shape)
        if not flat.size:
            continue
        labels = labels[valid]
        occupied[flat] = True
        semantics[flat] = 0
        specific = (labels > 0) & (labels < FREE)
        if specific.any():
            keys = flat[specific] * 16 + labels[specific].astype(np.intp) - 1
            votes, counts = np.unique(keys, return_counts=True)
            voxel_ids, class_offsets = np.divmod(votes, 16)
            ranks = counts * 16 + (15 - class_offsets)
            best = np.zeros(count, dtype=np.intp)
            np.maximum.at(best, voxel_ids, ranks)
            winners = best > 0
            semantics[winners] = 16 - best[winners] % 16
    return semantics.reshape(shape), occupied.reshape(shape)


def _trace(origin, endpoints, shape, blockers, *, traversed=None, matching=None):
    """Run batched segment DDA in voxel units and return first-hit IDs and times.

    The optional traversed array records the union of all cells crossed before
    a hit. Matching adds a per-ray semantic blocker near its measured depth.
    """
    hits = np.full(len(endpoints), -1, dtype=np.intp)
    hit_times = np.full(len(endpoints), np.inf)
    if not len(endpoints):
        return hits, hit_times

    direction = endpoints - origin
    moving = direction != 0
    step = np.sign(direction).astype(np.intp)
    inverse = np.divide(1., direction, out=np.zeros_like(direction), where=moving)
    far_side = np.asarray(shape)
    t0 = -origin * inverse
    t1 = (far_side - origin) * inverse
    entry = np.maximum(np.where(moving, np.minimum(t0, t1), -np.inf).max(axis=1), 0.)
    limit = np.minimum(np.where(moving, np.maximum(t0, t1), np.inf).min(axis=1), 1.)
    valid = moving.any(axis=1) & ~((~moving) & ((origin < 0) | (origin >= far_side))).any(axis=1)
    rays = np.flatnonzero(valid & (entry < limit))
    entry = entry[rays]
    limit = limit[rays]
    step = step[rays]
    inverse = inverse[rays]
    start = origin + direction[rays] * entry[:, None]
    cell_floor = np.floor(start)
    cells = cell_floor.astype(np.intp) - ((step < 0) & (start == cell_floor))
    cells = np.clip(cells, 0, far_side - 1)
    next_face = cells + (step > 0)
    edge_times = np.where(step != 0, (next_face - origin) * inverse, np.inf)
    deltas = np.abs(inverse)
    tie_tolerance = 8 * np.finfo(np.float64).eps

    for _ in range(sum(shape) + 1):
        if not len(rays):
            break
        flat = _flat_cells(cells, shape)
        next_edge = np.minimum(np.minimum(edge_times[:, 0], edge_times[:, 1]), edge_times[:, 2])
        exit_time = np.minimum(limit, next_edge)
        crossed = exit_time > entry
        blocked = blockers[flat]
        if matching is not None:
            labels, occupied, pixel_labels, min_time = matching
            blocked |= occupied[flat] & (labels[flat] == pixel_labels[rays]) & (entry >= min_time[rays])
        stopped = crossed & blocked
        hits[rays[stopped]] = flat[stopped]
        hit_times[rays[stopped]] = entry[stopped]
        if traversed is not None:
            traversed[flat[crossed & ~stopped]] = True

        advance = ~stopped & (next_edge < limit)
        if not advance.any():
            break
        rays, cells, step, edge_times, deltas, limit = (
            array[advance] for array in (rays, cells, step, edge_times, deltas, limit)
        )
        entry = next_edge[advance]
        crossed_axes = edge_times <= entry[:, None] + tie_tolerance
        cells += step * crossed_axes
        edge_times += deltas * crossed_axes
        # A slab exit and its DDA boundary can round differently.
        inside = ((cells >= 0) & (cells < far_side)).all(axis=1)
        if not inside.all():
            rays, cells, step, edge_times, deltas, limit, entry = (
                array[inside] for array in (rays, cells, step, edge_times, deltas, limit, entry)
            )

    # Include the measured endpoint in its half-open cell even if arrival was
    # exactly on a face and no positive-length segment entered that cell.
    remaining = np.flatnonzero((hits < 0) & _inside(endpoints, 0, far_side))
    endpoint_cells = _flat_cells(np.floor(endpoints[remaining]).astype(np.intp), shape)
    ending_blocked = blockers[endpoint_cells]
    if matching is not None:
        labels, occupied, pixel_labels, min_time = matching
        ending_blocked |= occupied[endpoint_cells] & (labels[endpoint_cells] == pixel_labels[remaining])
    hits[remaining[ending_blocked]] = endpoint_cells[ending_blocked]
    hit_times[remaining[ending_blocked]] = 1.
    return hits, hit_times


@dataclass(frozen=True)
class _Camera:
    origin: np.ndarray
    rotation: np.ndarray
    intrinsic: np.ndarray
    width: int
    height: int
    mask: np.ndarray | None
    return_rows: np.ndarray
    return_pixels: np.ndarray
    depths: np.ndarray


def _project(points, origin, rotation, intrinsic, width, height):
    camera_xyz = np.einsum("ij,jk->ik", points - origin, rotation)
    uvw = np.einsum("ij,kj->ik", camera_xyz, intrinsic)
    projectable = (camera_xyz[:, 2] > 0.) & (uvw[:, 2] > 0.)
    rows = np.flatnonzero(projectable)
    uv = uvw[rows, :2] / uvw[rows, 2, None]
    inside = _inside(uv, 0, (width, height))
    rows = rows[inside]
    pixels = np.floor(uv[inside]).astype(np.intp)
    return rows, pixels[:, 1] * width + pixels[:, 0], camera_xyz[rows, 2]


def _camera(record, lower, resolution, raw):
    intrinsic = np.asarray(record["intrinsic"], dtype=np.float64)
    transform = np.asarray(record["camera_to_ego"], dtype=np.float64)
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
        raise ValueError("camera intrinsic must be a finite 3x3 matrix")
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("camera_to_ego must be a finite 4x4 rigid transform")
    width, height = index(record["width"]), index(record["height"])
    if width <= 0 or height <= 0:
        raise ValueError("camera width and height must be positive")
    mask = record.get("mask")
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != (height, width) or mask.dtype != np.uint8:
            raise ValueError("camera mask must be a uint8 (height, width) array")
    origin = (transform[:3, 3] - lower) / resolution
    rotation = transform[:3, :3]
    rows, pixels, depths = _project(raw, origin, rotation, intrinsic, width, height)
    # Sort by pixel, with the nearest measured return first in each pixel.
    order = np.lexsort((depths, pixels))
    sorted_pixels = pixels[order]
    first = order[np.flatnonzero(np.r_[True, sorted_pixels[1:] != sorted_pixels[:-1]])] if len(order) else order
    return _Camera(origin, rotation, intrinsic, width, height, mask, rows[first], pixels[first], depths[first])


def _lidar_evidence(origin, raw, shape, occupied):
    free = np.zeros_like(occupied)
    hits, _ = _trace(origin, raw, shape, occupied, traversed=free)
    observed = free.copy()
    observed[hits[hits >= 0]] = True
    return free, observed


def _camera_evidence(cameras, raw, shape, occupied, lidar_free, occlusion):
    observed = np.zeros_like(occupied)
    if not cameras:
        return observed
    if not occlusion:
        for camera in cameras:
            returns = raw[camera.return_rows]
            inside = _inside(returns, 0, shape)
            observed[_flat_cells(np.floor(returns[inside]).astype(np.intp), shape)] = True
        return observed

    candidates = np.flatnonzero(occupied | lidar_free)
    centers = np.column_stack(np.unravel_index(candidates, shape)).astype(np.float64) + .5
    for camera in cameras:
        rows, pixels, depths = _project(
            centers, camera.origin, camera.rotation, camera.intrinsic, camera.width, camera.height
        )
        targets = centers[rows].copy()
        depth_bound = np.full(len(rows), np.inf)
        if len(camera.return_pixels):
            nearest = np.searchsorted(camera.return_pixels, pixels)
            in_buffer = np.flatnonzero(nearest < len(camera.return_pixels))
            matched = in_buffer[camera.return_pixels[nearest[in_buffer]] == pixels[in_buffer]]
            depth_bound[matched] = camera.depths[nearest[matched]]
        capped = depths > depth_bound
        targets[capped] = camera.origin + (targets[capped] - camera.origin) * (
            depth_bound[capped] / depths[capped]
        )[:, None]
        ends = np.concatenate((targets, raw[camera.return_rows]), axis=0)
        hits, _ = _trace(camera.origin, ends, shape, occupied)
        observed[hits[hits >= 0]] = True
        target_cells = candidates[rows]
        visible_free = (hits[:len(rows)] < 0) & (depths < depth_bound) & lidar_free[target_cells]
        observed[target_cells[visible_free]] = True
    return observed


def _refinement(cameras, raw, lidar_groups, shape, semantics, occupied, direct):
    proposed = np.zeros_like(occupied)
    anchors = direct.copy()
    for camera in cameras:
        if camera.mask is None or not len(camera.return_rows):
            continue
        pixel_labels = camera.mask.flat[camera.return_pixels]
        specific = (pixel_labels > 0) & (pixel_labels < FREE)
        ends = raw[camera.return_rows[specific]]
        labels = pixel_labels[specific]
        depths = camera.depths[specific]
        # Search the last voxel-width of calibrated camera depth for a match.
        min_time = np.maximum(0., 1. - 1. / depths)
        hits, times = _trace(
            camera.origin, ends, shape, direct, matching=(semantics, occupied, labels, min_time)
        )
        detected = np.flatnonzero((hits >= 0) & (times >= min_time))
        matched = detected[semantics[hits[detected]] == labels[detected]]
        if not len(matched):
            continue
        anchors[hits[matched]] = True
        # Stop before the matching cell and leave half a voxel of depth margin.
        prefix = np.minimum(times[matched], np.maximum(0., 1. - .5 / depths[matched]))
        prefix_ends = camera.origin + (ends[matched] - camera.origin) * prefix[:, None]
        _trace(camera.origin, prefix_ends, shape, direct, traversed=proposed)

    candidates = proposed & occupied & ~anchors
    if not candidates.any():
        return candidates
    # Independent LiDAR traversal corroborates the proposed free space. Raw
    # returns still block this trace even where the source cloud has no label.
    measured_free = np.zeros_like(occupied)
    for origin, returns in lidar_groups:
        _trace(origin, returns, shape, direct, traversed=measured_free)
    return candidates & measured_free


def ego_roof_bounds(lidar_origin):
    """Return the nuScenes roof and sensor envelope in ego coordinates."""
    origin = _vector(lidar_origin, 'lidar_origin')
    return origin + [-1.25, -.82, -1.0], origin + [2.2, .82, .15]


def _ego_roof_cells(shape, lower, resolution, roof_bounds, sensor_origins):
    roof_lower, roof_upper = roof_bounds
    axes = [lower[i] + (np.arange(size) + .5) * resolution for i, size in enumerate(shape)]
    x, y, z = [(axis >= lo) & (axis < hi) for axis, lo, hi in zip(axes, roof_lower, roof_upper)]
    excluded = x[:, None, None] & y[None, :, None] & z[None, None, :]
    origins = np.asarray(sensor_origins)
    cells = np.floor(origins[_inside(origins, 0, shape)]).astype(np.intp)
    excluded[tuple(cells.T)] = True
    return excluded.ravel()


def visibility(semantics, occupied, raw_points, lidar_origin, cameras, lower, resolution, *,
               occlusion=True, refine=False, include_occupied_mask=False, exclude_ego_roof=False,
               lidar_origins=None, voted_free=None, full_frame_returns=None):
    """Return an Occ3D semantics volume and Boolean LiDAR and camera masks.

    Raw returns and physical sensor poses are in the grid's ego frame. Each
    camera provides intrinsic, camera_to_ego, width, height and an optional
    uint8 mask of Occ3D classes at the native calibration resolution. ID 255
    denotes an unassigned image pixel. The optional preview mask preserves
    occupied geometry after refinement, including cells outside both masks.
    When temporal free votes are supplied, full_frame_returns can veto them
    using pre-FPS returns without adding points to occupancy or semantic votes.
    """
    semantics = np.asarray(semantics)
    occupied = np.asarray(occupied, dtype=bool)
    if semantics.ndim != 3 or semantics.shape != occupied.shape or not all(semantics.shape):
        raise ValueError("semantics and occupied must share a nonempty XYZ grid shape")
    if not np.issubdtype(semantics.dtype, np.integer) or np.any(
        ((semantics < 0) | (semantics >= FREE)) & occupied
    ):
        raise ValueError("occupied cells must have class IDs in 0–16")
    if refine and not occlusion:
        raise ValueError("refinement requires occlusion reasoning")
    lower = _vector(lower, "lower")
    resolution = _resolution(resolution)
    lidar_origin = _vector(lidar_origin, "lidar_origin")
    origin = (lidar_origin - lower) / resolution
    shape = occupied.shape
    raw = _points(raw_points)
    valid_returns = np.isfinite(raw).all(axis=1)
    if lidar_origins is not None:
        lidar_origins = np.asarray(lidar_origins, dtype=np.float64)
        if lidar_origins.shape != raw.shape or not np.isfinite(lidar_origins).all():
            raise ValueError('lidar_origins must contain one finite XYZ origin per raw point')
        if exclude_ego_roof:
            raise ValueError('The nuScenes roof filter requires a single LiDAR origin')
        lidar_origins = (lidar_origins[valid_returns] - lower) / resolution
    raw = raw[valid_returns]
    cameras = list(cameras)
    excluded = None
    if exclude_ego_roof:
        roof_lower, roof_upper = ego_roof_bounds(lidar_origin)
        raw = raw[~_inside(raw, roof_lower, roof_upper)]
        sensor_origins = [origin]
        for camera in cameras:
            pose = np.asarray(camera["camera_to_ego"], dtype=np.float64)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError("camera_to_ego must be a finite 4x4 rigid transform")
            sensor_origins.append((pose[:3, 3] - lower) / resolution)
        excluded = _ego_roof_cells(shape, lower, resolution, (roof_lower, roof_upper), sensor_origins)
    raw = (raw - lower) / resolution
    if excluded is not None:
        rows = np.flatnonzero(_inside(raw, 0, shape))
        keep = np.ones(len(raw), dtype=bool)
        keys = _flat_cells(np.floor(raw[rows]).astype(np.intp), shape)
        keep[rows] = ~excluded[keys]
        raw = raw[keep]
    semantics = np.where(occupied, semantics, 0).astype(np.uint8).ravel()
    occupied = occupied.ravel().copy()
    if excluded is not None:
        occupied[excluded] = False
    direct = np.zeros_like(occupied)
    in_grid = _inside(raw, 0, shape)
    direct[_flat_cells(np.floor(raw[in_grid]).astype(np.intp), shape)] = True
    occupied |= direct
    if voted_free is not None:
        voted_free = np.asarray(voted_free, dtype=bool)
        if voted_free.shape != shape:
            raise ValueError('Voted free mask must match the output grid')
        voted_free = voted_free.ravel().copy()
        if full_frame_returns is not None:
            measured = _points(full_frame_returns)
            if exclude_ego_roof:
                measured = measured[~_inside(measured, roof_lower, roof_upper)]
            measured_cells, _ = _voxel_cells(measured, lower, lower + np.asarray(shape) * resolution,
                                             resolution, shape)
            voted_free[measured_cells] = False
        if excluded is not None:
            voted_free[excluded] = False
        occupied[voted_free] = False
    views = [_camera(record, lower, resolution, raw) for record in cameras]

    if lidar_origins is None:
        groups = [(origin, raw)]
    else:
        origins, source_ids = np.unique(lidar_origins, axis=0, return_inverse=True)
        groups = [(sensor, raw[source_ids == index]) for index, sensor in enumerate(origins)]
    if refine:
        removed = _refinement(views, raw, groups, shape, semantics, occupied, direct)
        occupied[removed] = False
    lidar_free = np.zeros_like(occupied)
    if occlusion:
        mask_lidar = np.zeros_like(occupied)
        for sensor, returns in groups:
            free, observed = _lidar_evidence(sensor, returns, shape, occupied)
            lidar_free |= free
            mask_lidar |= observed
    else:
        mask_lidar = direct
    if excluded is not None:
        lidar_free[excluded] = False
        mask_lidar[excluded] = False
    mask_camera = _camera_evidence(views, raw, shape, occupied, lidar_free, occlusion)
    if excluded is not None:
        mask_camera[excluded] = False
    if voted_free is not None:
        # Apply temporal background evidence after the per-frame visibility pass.
        occupied[voted_free] = False
        lidar_free |= voted_free
        mask_lidar = mask_lidar | voted_free
    # Occupied classes come from the scene vote. The masks store visibility separately.
    output = np.where(occupied, semantics, 0)
    output[lidar_free] = FREE
    result = {
        "semantics": output.reshape(shape),
        "mask_lidar": mask_lidar.reshape(shape),
        "mask_camera": mask_camera.reshape(shape),
    }
    if include_occupied_mask:
        result["occupied_mask"] = occupied.reshape(shape)
        result["occupied_semantics"] = np.where(occupied, semantics, UNKNOWN).astype(np.uint8).reshape(shape)
    return result
