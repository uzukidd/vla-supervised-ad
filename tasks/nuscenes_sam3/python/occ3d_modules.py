"""Occ3D module parameters and deterministic per-frame farthest point sampling."""
from argparse import BooleanOptionalAction
from math import isfinite

import numpy as np


MODULE_DEFAULTS = {
    'fps': False, 'fps_points': 20_000,
    'knn_k': 5, 'knn_radius': .6, 'knn_min_neighbors': 3,
    'occupancy_vote': False, 'occupancy_vote_percent': 50.,
    'dynamic_densification': True,
}


def module_config(values):
    config = {key: values.get(key, default) for key, default in MODULE_DEFAULTS.items()}
    if type(config['dynamic_densification']) is not bool:
        raise ValueError('动态物体稠密化必须是布尔值')
    if type(config['fps']) is not bool:
        raise ValueError('FPS 必须是勾选值 / FPS must be a boolean')
    for key, maximum in (('fps_points', 1_000_000), ('knn_k', 128), ('knn_min_neighbors', 128)):
        if type(config[key]) is not int or not 1 <= config[key] <= maximum:
            raise ValueError(f'{key} 必须是 1–{maximum} 的整数')
    if type(config['occupancy_vote']) is not bool:
        raise ValueError('占据投票必须是布尔值')
    percent = config['occupancy_vote_percent']
    if type(percent) not in (float, int) or not 0 <= percent <= 100:
        raise ValueError('占据投票阈值必须在 0–100% 之间')
    config['occupancy_vote_percent'] = float(percent)
    radius = config['knn_radius']
    if type(radius) not in (float, int) or not 0.000001 <= radius <= 100 or not isfinite(radius):
        raise ValueError('KNN 半径必须为 0.000001–100 米')
    config['knn_radius'] = float(radius)
    if config['knn_min_neighbors'] > config['knn_k']:
        raise ValueError('KNN 最少邻居数不能超过 K')
    return config


def add_module_args(parser):
    parser.add_argument('--dynamic-densification', action=BooleanOptionalAction,
                        default=MODULE_DEFAULTS['dynamic_densification'],
                        help='Restore multi-frame dynamic object templates (default: enabled)')
    parser.add_argument('--occupancy-vote', action='store_true', help='Carve free voxels using per-frame LiDAR votes')
    parser.add_argument('--occupancy-vote-percent', type=float, default=MODULE_DEFAULTS['occupancy_vote_percent'])
    parser.add_argument('--fps', action='store_true', help='Downsample each labeled frame before fusion')
    parser.add_argument('--fps-points', type=int, default=MODULE_DEFAULTS['fps_points'])
    parser.add_argument('--knn-k', type=int, default=MODULE_DEFAULTS['knn_k'])
    parser.add_argument('--knn-radius', type=float, default=MODULE_DEFAULTS['knn_radius'], help='Neighbor radius in meters')
    parser.add_argument('--knn-min-neighbors', type=int, default=MODULE_DEFAULTS['knn_min_neighbors'])


def farthest_point_indices(xyz, count):
    """Select original indices by greedy Euclidean FPS with spatial block pruning."""
    if count >= len(xyz):
        return np.arange(len(xyz), dtype=np.intp)
    points = np.asarray(xyz, dtype=np.float64)
    # Morton order groups nearby points into blocks, without removing candidates.
    lower = points.min(axis=0)
    extent = max((points.max(axis=0) - lower).max(), 1e-12)
    cells = np.minimum((points - lower) * (1024 / extent), 1023).astype(np.uint32)
    morton = np.zeros(len(points), dtype=np.uint32)
    for bit in range(10):
        for axis in range(3):
            morton |= ((cells[:, axis] >> bit) & 1) << (3 * bit + axis)
    order = np.argsort(morton, kind='stable')
    block_size = 128
    block_count = (len(points) + block_size - 1) // block_size
    indices = np.minimum(np.arange(block_count * block_size), len(points) - 1)
    blocks = points[order[indices]].reshape(block_count, block_size, 3)
    block_lower, block_upper = blocks.min(axis=1), blocks.max(axis=1)
    nearest = np.full((block_count, block_size), np.inf)
    nearest.ravel()[len(points):] = -np.inf
    maxima = nearest.max(axis=1)
    delta = blocks.reshape(-1, 3) - points.mean(axis=0)
    start = np.einsum('ij,ij->i', delta, delta)
    chosen = int(start[:len(points)].argmax())
    selected = np.empty(count, dtype=np.intp)
    for index in range(count):
        selected[index] = order[chosen]
        nearest.ravel()[chosen] = -np.inf
        if index + 1 == count:
            break
        point = points[selected[index]]
        gap = np.maximum(np.maximum(block_lower - point, point - block_upper), 0.)
        possible = np.einsum('ij,ij->i', gap, gap) <= maxima
        possible[chosen // block_size] = True  # Update the block of the selected point, too.
        delta = blocks[possible] - point
        nearest[possible] = np.minimum(nearest[possible], np.einsum('ijk,ijk->ij', delta, delta))
        maxima[possible] = nearest[possible].max(axis=1)
        block = int(maxima.argmax())
        chosen = block * block_size + int(nearest[block].argmax())
    return selected
