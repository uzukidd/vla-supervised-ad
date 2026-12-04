"""Multi-frame free-space votes on a common scene-aligned XYZ grid."""
from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np

from tasks.nuscenes_sam3.python.occ3d_voxels import _flat_cells, _inside, _trace


@dataclass
class SceneFreeVotes:
    lower: np.ndarray
    free: np.ndarray
    resolution: float

    def in_frame(self, grid, scene_to_ego):
        """Sample the common vote grid at the output ego-grid cell centers."""
        shape = tuple(grid['shape'])
        ego_to_scene = np.linalg.inv(scene_to_ego)
        result = np.zeros(prod(shape), dtype=bool)
        for start in range(0, len(result), 262_144):
            rows = np.arange(start, min(start + 262_144, len(result)))
            centers = np.column_stack(np.unravel_index(rows, shape))
            centers = (centers + .5) * self.resolution + grid['lower']
            world = centers @ ego_to_scene[:3, :3].T + ego_to_scene[:3, 3]
            cells = np.floor((world - self.lower) / self.resolution).astype(np.intp)
            inside = _inside(cells, 0, self.free.shape)
            result[rows[inside]] = self.free[tuple(cells[inside].T)]
        return result.reshape(shape)


def scene_free_votes(observations, transforms, frame_count, grid, percent):
    """Vote using only frames that observe each cell, with at most one vote per frame.

    Each observation supplies scene-frame (sensor origin, endpoints) groups.
    LiDAR hits count as occupied and block the frame's rays even without a
    semantic label. A cell neither hit nor traversed does not enter the vote.
    """
    if percent == 100:
        return None  # A strict greater-than vote can never succeed.
    corners = np.array(list(product(*zip(grid['lower'], grid['upper']))))
    resolution = grid['resolution']
    scene_corners = []
    for scene_to_ego in transforms:
        pose = np.linalg.inv(scene_to_ego)
        scene_corners.append(corners @ pose[:3, :3].T + pose[:3, 3])
    scene_corners = np.concatenate(scene_corners)
    lo = np.floor(scene_corners.min(axis=0) / resolution)
    hi = np.ceil(scene_corners.max(axis=0) / resolution)
    lower = lo * resolution
    shape = tuple(int(value) for value in hi - lo)
    size = prod(shape)
    if size > 32_000_000:
        raise ValueError('占据投票的场景网格超过 3200 万格。请缩小输出范围或增大体素边长。')
    counter_dtype = np.min_scalar_type(frame_count)
    free_counts = np.zeros(size, counter_dtype)
    observed_counts = np.zeros(size, counter_dtype)
    blocked = np.zeros(size, bool)
    traversed = np.zeros_like(blocked)
    processed = 0
    for groups in observations:
        blocked.fill(False)
        traversed.fill(False)
        scaled = []
        for origin, points in groups:
            raw = (np.asarray(points, dtype=np.float64) - lower) / resolution
            inside = _inside(raw, 0, shape)
            cells = np.floor(raw[inside]).astype(np.intp)
            blocked[_flat_cells(cells, shape)] = True
            scaled.append(((origin - lower) / resolution, raw))
        for origin, raw in scaled:
            _trace(origin, raw, shape, blocked, traversed=traversed)
        # _trace stops before hits. The explicit test also covers sensor overlap.
        traversed &= ~blocked
        free_counts[traversed] += 1
        observed_counts[traversed | blocked] += 1
        processed += 1
    if processed != frame_count:
        raise ValueError('Occupancy voting frame count differs from LiDAR observations')
    free = np.empty(size, dtype=bool)
    for start in range(0, size, 262_144):
        batch = slice(start, start + 262_144)
        # Cross-multiply so cells with no observations stay false at any threshold.
        free[batch] = 100. * free_counts[batch] > percent * observed_counts[batch]
    return SceneFreeVotes(lower, free.reshape(shape), resolution)
