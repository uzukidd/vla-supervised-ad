"""Fill unlabeled current LiDAR points using neighboring camera semantic masks.

English API notes (中文说明见下段): timestamps are integer microseconds; points
use row-vector storage and transforms map column coordinates into global space.
``source_pixel`` stores (u, v). Original neighboring LiDAR supplies depth only,
never labels. A static-point assumption is required: moving objects receive no
motion compensation. Using a future frame is an offline operation.

中文：时间戳为整数微秒，变换矩阵将列向量变到全局坐标；数组按行存点。
来源像素按 (u, v) 记录。邻帧原始点云只提供深度证据，不传播点标签。
算法假定空间点静止，不补偿动态物体运动；使用未来帧仅适用于离线处理。
"""
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np


_DEFAULTS = {
    "enabled": False,
    "max_time_gap": 0.75,
    "depth_tolerance": 0.75,
    "depth_relative": 0.02,
    "pixel_radius": 2,
    "min_votes": 1,
}
_MIN_DEPTH = 1.0
_MAX_DISTANCE = 80.0
_MARGIN = 1
_MAX_SOURCE_INDEX = np.iinfo(np.int16).max
_MAX_VOTES = np.iinfo(np.uint16).max


def _integer(value, name, minimum=0, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, not bool")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside the allowed range")
    return value


def validate_temporal(config=None):
    """Return a validated independent config; reject unknown keys/coercions.

    返回独立配置；拒绝未知键、非有限数、布尔数值和隐式类型转换。
    """
    if config is None:
        return dict(_DEFAULTS)
    if not isinstance(config, Mapping):
        raise ValueError("temporal config must be a mapping")
    unknown = set(config) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown temporal config keys: {sorted(map(str, unknown))}")
    result = {**_DEFAULTS, **config}
    if type(result["enabled"]) is not bool:
        raise ValueError("enabled must be bool")
    for name in ("max_time_gap", "depth_tolerance", "depth_relative"):
        value = result[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite real number, not bool")
        try:
            value = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite real number") from exc
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
        if value < 0 or (name == "max_time_gap" and value == 0):
            raise ValueError(f"{name} must be {'positive' if name == 'max_time_gap' else 'nonnegative'}")
        result[name] = float(value)
    result["pixel_radius"] = _integer(result["pixel_radius"], "pixel_radius")
    result["min_votes"] = _integer(result["min_votes"], "min_votes", 1, _MAX_VOTES)
    return result


def add_temporal_args(parser):
    """Add CLI options to an argparse parser. / 添加命令行参数。"""
    parser.add_argument("--temporal-relabel", action="store_true",
                        help="Fill unassigned points from neighboring image masks (offline/static-point assumption).")
    parser.add_argument("--temporal-max-time-gap", type=float, default=_DEFAULTS["max_time_gap"])
    parser.add_argument("--temporal-depth-tolerance", type=float, default=_DEFAULTS["depth_tolerance"])
    parser.add_argument("--temporal-depth-relative", type=float, default=_DEFAULTS["depth_relative"])
    parser.add_argument("--temporal-pixel-radius", type=int, default=_DEFAULTS["pixel_radius"])
    parser.add_argument("--temporal-min-votes", type=int, default=_DEFAULTS["min_votes"])
    return parser


def temporal_config_from_args(args):
    """Validate argparse options, allowing namespaces without these options.

    从命令行命名空间读取配置；缺少字段时使用默认值。
    """
    return validate_temporal({
        name: getattr(args, "temporal_relabel" if name == "enabled" else f"temporal_{name}", default)
        for name, default in _DEFAULTS.items()
    })


def _numeric_array(value, name, shape=None):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite real numbers")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must remain finite in float64")
    return array


def _points(value, name):
    array = _numeric_array(value, name)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    return array


def _rigid(value, name):
    matrix = _numeric_array(value, name, (4, 4))
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0, atol=1e-5)):
        raise ValueError(f"{name} must be a proper rigid transform")
    return matrix


def _intrinsic(value):
    matrix = _numeric_array(value, "intrinsic", (3, 3))
    if (matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1], rtol=0, atol=1e-8)
            or abs(np.linalg.det(matrix)) < 1e-12):
        raise ValueError("intrinsic must be a valid pinhole camera matrix")
    return matrix


def _labels(value, name, shape, num_classes, mask=False):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array with shape {shape}")
    if mask and array.dtype != np.uint8:
        raise ValueError("mask must have dtype uint8")
    if array.size and (np.min(array) < 0 or np.max(array) > num_classes):
        raise ValueError(f"{name} labels must be in [0, num_classes]")
    return array.astype(np.uint8, copy=True) if not mask else array


def _identifier(record, key, optional=False):
    value = record.get(key)
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _project(global_points, camera_to_global, intrinsic, height, width):
    # Full inverse rigid transform, including rotation and translation.
    camera_points = (global_points - camera_to_global[:3, 3]) @ camera_to_global[:3, :3]
    depth = camera_points[:, 2]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        uvw = camera_points @ intrinsic.T
        uv = uvw[:, :2] / uvw[:, 2:3]
        valid = ((depth > _MIN_DEPTH)
                 & (np.linalg.norm(camera_points, axis=1) <= _MAX_DISTANCE)
                 & np.all(np.isfinite(uv), axis=1)
                 & (uv[:, 0] >= _MARGIN) & (uv[:, 0] < width - _MARGIN)
                 & (uv[:, 1] >= _MARGIN) & (uv[:, 1] < height - _MARGIN))
    indices = np.flatnonzero(valid)
    return indices, np.floor(uv[indices]).astype(np.int32), depth[indices]


def _depth_buffer(pixels, depths, height, width):
    buffer = np.full((height, width), np.inf, dtype=np.float64)
    np.minimum.at(buffer, (pixels[:, 1], pixels[:, 0]), depths)
    return buffer


def _nearby_depth(buffer, pixels, radius):
    """Nearest (minimum z) raw-LiDAR depth in the square pixel neighborhood.

    方形像素邻域内最近的原始 LiDAR 深度，不读取或查找点标签。
    """
    height, width = buffer.shape
    depths = np.full(len(pixels), np.inf, dtype=np.float64)
    if not len(pixels):
        return depths
    # Larger radii cover the whole image; cap offsets without changing results.
    for dy in range(-min(radius, height - 1), min(radius, height - 1) + 1):
        y = pixels[:, 1] + dy
        for dx in range(-min(radius, width - 1), min(radius, width - 1) + 1):
            x = pixels[:, 0] + dx
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            depths[inside] = np.minimum(depths[inside], buffer[y[inside], x[inside]])
    return depths


def _sparse_depth_buffer(pixels, depths, width):
    """Sorted occupied pixel keys and minimum z. / 已占像素排序键及最小深度。"""
    keys = pixels[:, 1].astype(np.int64) * width + pixels[:, 0]
    order = np.argsort(keys)
    keys, starts = np.unique(keys[order], return_index=True)
    return keys, np.minimum.reduceat(depths[order], starts)


def _sparse_depth_at(keys, depths, pixels, width):
    """Query occupied pixels without an image buffer. / 无图像缓冲的像素查询。"""
    result = np.full(len(pixels), np.inf, dtype=np.float64)
    if not len(keys) or not len(pixels):
        return result
    query_keys = pixels[:, 1].astype(np.int64) * width + pixels[:, 0]
    positions = np.searchsorted(keys, query_keys)
    positions = np.minimum(positions, len(keys) - 1)
    found = keys[positions] == query_keys
    result[found] = depths[positions[found]]
    return result


def _sparse_nearby_depth(raw_pixels, raw_depth, pixels, radius, height, width):
    """Square-neighborhood minimum using O(points) storage, even for huge radii.

    方形邻域最小深度仅使用与点数成正比的内存，巨大半径也不遍历整幅图像。
    """
    result = np.full(len(pixels), np.inf, dtype=np.float64)
    if not len(raw_pixels) or not len(pixels):
        return result
    keys, depths = _sparse_depth_buffer(raw_pixels, raw_depth, width)
    rx, ry = min(radius, width - 1), min(radius, height - 1)
    if rx == width - 1 and ry == height - 1:
        result.fill(np.min(depths))
        return result
    # Small patches use vectorized sparse lookup, with one query array at a time.
    # Switch to occupied pixels before the offset count can scale with image area.
    if (2 * rx + 1) * (2 * ry + 1) <= max(25, min(len(keys), len(pixels))):
        query = pixels.astype(np.int64)
        for dy in range(-ry, ry + 1):
            y = query[:, 1] + dy
            for dx in range(-rx, rx + 1):
                x = query[:, 0] + dx
                inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                nearby = np.column_stack((x[inside], y[inside]))
                result[inside] = np.minimum(
                    result[inside], _sparse_depth_at(keys, depths, nearby, width))
        return result
    # Row-major bounds skip empty rows; only occupied pixels in those rows are
    # inspected. Python integer arithmetic also accepts arbitrarily large radii.
    raw_x = keys % width
    for i, (x, y) in enumerate(pixels):
        x, y = int(x), int(y)
        left, right = max(0, x - rx), min(width - 1, x + rx)
        top, bottom = max(0, y - ry), min(height - 1, y + ry)
        start, stop = np.searchsorted(keys, [top * width + left,
                                            bottom * width + right], side="left")
        if stop < len(keys) and keys[stop] == bottom * width + right:
            stop += 1
        inside = (raw_x[start:stop] >= left) & (raw_x[start:stop] <= right)
        if np.any(inside):
            result[i] = np.min(depths[start:stop][inside])
    return result


def fill_unassigned_from_images(xyz, prediction, lidar_to_global, current_timestamp,
                                neighbors, num_classes, config=None):
    """Conservatively fill zeros from temporally adjacent camera masks.

    Every camera casts at most one nonzero vote per point. Any disagreement
    keeps the point zero, regardless of majority. Source indices refer to the
    original input neighbor and its original camera list; source pixels are
    (u, v), floored after projection. ``vote_count`` includes conflicting votes
    and saturates at uint16's maximum. ``sources[*].point_count`` counts final
    fills attributed to that first source; ``accepted_point_count`` counts its
    votes, and ``filled_point_count`` counts its votes for all final fills.
    Depth tolerance is absolute + relative * current camera-space z. Bounds
    retain a one-pixel image margin; the depth neighborhood is square.

    中文：每个相机对每个点最多投一票，任何类别冲突均保持零标签。
    来源索引对应输入列表原位置，像素为向下取整的 (u, v)。点深度容差为
    绝对容差加相对容差乘当前点相机 z；投影保留一像素边缘，深度取方形邻域。
    """
    cfg = validate_temporal(config)
    num_classes = _integer(num_classes, "num_classes", 1, 255)
    xyz = _points(xyz, "xyz")
    transform = _rigid(lidar_to_global, "lidar_to_global")
    timestamp = _integer(current_timestamp, "current_timestamp")
    output = _labels(prediction, "prediction", (len(xyz),), num_classes)
    n = len(xyz)
    result = {
        "prediction": output,
        "filled_mask": np.zeros(n, dtype=bool),
        "source_neighbor": np.full(n, -1, dtype=np.int16),
        "source_camera": np.full(n, -1, dtype=np.int16),
        "source_pixel": np.full((n, 2), -1, dtype=np.int32),
        "vote_count": np.zeros(n, dtype=np.uint16),
        "conflict_mask": np.zeros(n, dtype=bool),
        "metadata": {
            "enabled": cfg["enabled"], "config": dict(cfg),
            "method": "neighbor_camera_mask_projection_with_raw_lidar_depth",
            "static_point_assumption": True,
            "motion_compensation": False,
            "assumption": "Static global points; no dynamic-object motion compensation.",
            "future_frames_offline_only": True, "uses_future_frames": False,
            "max_camera_distance_m": _MAX_DISTANCE, "min_camera_depth_m": _MIN_DEPTH,
            "image_margin_pixels": _MARGIN, "pixel_convention": "floor(u), floor(v)",
            "depth_neighborhood": "square; minimum raw LiDAR camera-space z",
            "num_points": n, "num_unassigned": int(np.count_nonzero(output == 0)),
            "num_filled": 0, "num_conflicts": 0,
        },
        "sources": [],
    }
    # In particular, do not iterate, validate, or project neighbors when disabled.
    if not cfg["enabled"]:
        return result
    if not isinstance(neighbors, (list, tuple)):
        raise ValueError("neighbors must be a list of records")
    if len(neighbors) > _MAX_SOURCE_INDEX + 1:
        raise ValueError("too many neighbors for int16 source indices")
    global_points = xyz @ transform[:3, :3].T + transform[:3, 3]
    if not np.all(np.isfinite(global_points)):
        raise ValueError("transformed current points must be finite")
    unassigned = output == 0
    first_label = np.zeros(n, dtype=np.uint8)
    votes = np.zeros(n, dtype=np.uint64)
    first_neighbor = np.full(n, -1, dtype=np.int16)
    first_camera = np.full(n, -1, dtype=np.int16)
    first_pixel = np.full((n, 2), -1, dtype=np.int32)
    source_hits = []
    for ni, neighbor in enumerate(neighbors):
        if not isinstance(neighbor, Mapping):
            raise ValueError("each neighbor must be a mapping")
        neighbor_timestamp = _integer(neighbor.get("timestamp"), "neighbor timestamp")
        delta = neighbor_timestamp - timestamp
        if delta == 0 or abs(delta) > cfg["max_time_gap"] * 1_000_000:
            continue
        sample_token = _identifier(neighbor, "sample_token")
        scene_token = _identifier(neighbor, "scene_token", optional=True)
        offset = neighbor.get("offset", -1 if delta < 0 else 1)
        offset = _integer(offset, "offset", -1, 1)
        if offset == 0:
            raise ValueError("offset must be -1 or +1")
        raw_global = _points(neighbor.get("xyz_global"), "neighbor xyz_global")
        cameras = neighbor.get("cameras")
        if not isinstance(cameras, (list, tuple)):
            raise ValueError("neighbor cameras must be a list")
        if len(cameras) > _MAX_SOURCE_INDEX + 1:
            raise ValueError("too many cameras for int16 source indices")
        for ci, camera in enumerate(cameras):
            if not isinstance(camera, Mapping):
                raise ValueError("each camera must be a mapping")
            camera_timestamp = _integer(camera.get("timestamp"), "camera timestamp")
            if abs(camera_timestamp - timestamp) > cfg["max_time_gap"] * 1_000_000:
                continue
            camera_name = _identifier(camera, "camera")
            camera_token = _identifier(camera, "camera_token")
            pose = _rigid(camera.get("camera_to_global"), "camera_to_global")
            intrinsic = _intrinsic(camera.get("intrinsic"))
            mask = np.asarray(camera.get("mask"))
            if mask.ndim != 2 or min(mask.shape) == 0:
                raise ValueError("mask must have nonempty shape (H, W)")
            mask = _labels(mask, "mask", mask.shape, num_classes, mask=True)
            height, width = mask.shape
            source = {
                "source_id": len(result["sources"]),
                "source_neighbor": ni, "source_camera": ci,
                "neighbor_index": ni, "camera_index": ci, "offset": offset,
                "sample_token": sample_token, "scene_token": scene_token,
                "camera": camera_name, "camera_token": camera_token,
                "timestamp": neighbor_timestamp, "lidar_timestamp": neighbor_timestamp,
                "camera_timestamp": camera_timestamp,
                "point_count": 0, "accepted_point_count": 0, "filled_point_count": 0,
            }
            result["sources"].append(source)
            if neighbor_timestamp > timestamp or camera_timestamp > timestamp:
                result["metadata"]["uses_future_frames"] = True
            indices, pixels, depth = _project(global_points, pose, intrinsic, height, width)
            current_keys, current_depth = _sparse_depth_buffer(pixels, depth, width)
            queries = unassigned[indices]
            indices, pixels, depth = indices[queries], pixels[queries], depth[queries]
            occluding_depth = _sparse_depth_at(current_keys, current_depth, pixels, width)
            _, raw_pixels, raw_depth = _project(raw_global, pose, intrinsic, height, width)
            evidence = _sparse_nearby_depth(
                raw_pixels, raw_depth, pixels, cfg["pixel_radius"], height, width)
            tolerance = cfg["depth_tolerance"] + cfg["depth_relative"] * depth
            valid = (np.isfinite(evidence) & (np.abs(depth - evidence) <= tolerance)
                     & ((depth - occluding_depth) <= tolerance))
            labels = mask[pixels[:, 1], pixels[:, 0]]
            valid &= labels != 0
            accepted = indices[valid]
            labels = labels[valid]
            source["accepted_point_count"] = int(len(accepted))
            source_hits.append((source, accepted))
            fresh = first_label[accepted] == 0
            new_indices = accepted[fresh]
            first_neighbor[new_indices] = ni
            first_camera[new_indices] = ci
            first_pixel[new_indices] = pixels[valid][fresh]
            first_label[new_indices] = labels[fresh]
            result["conflict_mask"][accepted] |= first_label[accepted] != labels
            votes[accepted] += 1
    filled = unassigned & (first_label != 0) & (votes >= cfg["min_votes"]) & ~result["conflict_mask"]
    output[filled] = first_label[filled]
    result["filled_mask"][:] = filled
    result["source_neighbor"][filled] = first_neighbor[filled]
    result["source_camera"][filled] = first_camera[filled]
    result["source_pixel"][filled] = first_pixel[filled]
    result["vote_count"][:] = np.minimum(votes, _MAX_VOTES).astype(np.uint16)
    for source, accepted in source_hits:
        source["filled_point_count"] = int(np.count_nonzero(filled[accepted]))
        source["point_count"] = int(np.count_nonzero(
            filled[accepted] & (first_neighbor[accepted] == source["source_neighbor"])
            & (first_camera[accepted] == source["source_camera"])))
    result["metadata"]["num_filled"] = int(np.count_nonzero(filled))
    result["metadata"]["num_conflicts"] = int(np.count_nonzero(result["conflict_mask"]))
    return result
