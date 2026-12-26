"""Single-frame SAM3 LiDAR anchor fitting. Box axes are not body headings."""
from __future__ import annotations

import cv2
import numpy as np

from tasks.nuscenes_sam3.python.object_pointclouds import _BICYCLES, _PEDESTRIANS


# Small, medium and large (length, width, height), in metres. The current
# taxonomy has a coarse bike class, not a separate electric two-wheeler class.
ANCHORS_LWH = {
    'car': ((4.20, 1.75, 1.45), (4.70, 1.85, 1.55), (5.10, 2.00, 1.85)),
    **dict.fromkeys(_PEDESTRIANS, ((.60, .50, 1.50), (.80, .65, 1.70), (.90, .80, 1.85))),
    **dict.fromkeys(_BICYCLES, ((1.65, .65, 0.8), (1.90, .80, 0.875), (2.10, .90, 0.950))),
}
SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])


def box_corners(center, size, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    return center + (SIGNS * (.5 * np.asarray(size))) @ rotation.T


def _bounds(samples):
    # Trim isolated returns even in small clusters. Last axis indexes points.
    n = samples.shape[-1]
    trim = max(int(.02 * n), int(n >= 12))
    ordered = np.partition(samples, (trim, n - 1 - trim), axis=-1)
    return ordered[..., trim], ordered[..., n - 1 - trim]


def refine_aligned_center(cloud, center, size, yaw):
    """Translate an aligned anchor in its XY plane, keeping the RTS pose as prior."""
    center = np.asarray(center, dtype=np.float64)
    size = np.asarray(size, dtype=np.float64)
    half = size / 2 + 1e-5
    delta = cloud - center
    # An XY correction cannot recover points above or below the box.
    xy = delta[np.abs(delta[:, 2]) <= half[2], :2]
    if len(xy) < 12:
        return center
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.array([[c, -s], [s, c]])
    local = xy @ axes
    inside = np.count_nonzero((np.abs(local) <= half[:2]).all(axis=1))
    min_gain = max(2, int(np.ceil(.02 * len(cloud))))
    if len(local) - inside < min_gain:
        return center

    # Search up to a quarter of each dimension (capped at 60 cm) at 2 cm
    # resolution. Include the exact trimmed midpoint for tight, off-grid fits.
    limits = np.minimum(size[:2] * .25, .60)
    lo, hi = _bounds(local.T)
    mid = np.clip((lo + hi) / 2, -limits, limits)
    dx, dy = [np.append(np.arange(-n, n + 1) * .02, m)
              for n, m in zip(np.floor(limits / .02).astype(int), mid, strict=True)]
    x_ok = np.abs(local[:, 0] - dx[:, None]) <= half[0]
    y_ok = np.abs(local[:, 1] - dy[:, None]) <= half[1]
    counts = x_ok.astype(np.float32) @ y_ok.T.astype(np.float32)
    # Prefer the smallest displacement and never move for a single stray hit.
    shift = (dx[:, None] / limits[0])**2 + (dy / limits[1])**2
    score = (counts - inside) / len(cloud) - .05 * shift
    score[counts - inside < min_gain] = -np.inf
    i, j = np.unravel_index(score.argmax(), score.shape)
    if score[i, j] <= 0:
        return center
    result = center.copy()
    result[:2] += axes @ [dx[i], dy[j]]
    return result


def _first_hit_axes(points, origins, half, shift):
    """Slab intersection with the proposed box. -1 means no forward hit."""
    direction = points - origins
    start = origins.copy()
    start[:, :2] -= shift
    parallel = np.abs(direction) < 1e-9
    safe = np.where(parallel, 1., direction)
    a, b = (-half - start) / safe, (half - start) / safe
    entry = np.where(parallel, -np.inf, np.minimum(a, b))
    exit_ = np.where(parallel, np.inf, np.maximum(a, b))
    near = entry.max(axis=1)
    hit = (near >= 0) & (near <= exit_.min(axis=1)) & ~np.any(parallel & (np.abs(start) > half), axis=1)
    return np.where(hit, entry.argmax(axis=1), -1)


def _fit_visible_edges(points, sensors):
    """Fit unordered, perpendicular BEV axes with no course or length prior."""
    # A quarter turn spans every unordered pair. Use signed sensor-facing
    # quantiles and a truncated nearest-edge loss so roof hits need not fit.
    angles = np.deg2rad(np.arange(0., 90., .5))
    c, s = np.cos(angles), np.sin(angles)
    axes = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
    local = points[:, :2] @ axes
    side = np.sign(np.median(sensors[:, :2], axis=0) @ axes)
    side[side == 0] = 1.
    signed = local * side[:, None, :]
    face = np.quantile(signed, .95, axis=1, method='hazen')
    residual = np.abs(signed - face[:, None, :])
    # Give a grazing view no credit for a spurious second edge. At this
    # stage there is no candidate center, so test against the actual lines.
    outside = (sensors[:, :2] @ axes) * side[:, None, :] > face[:, None, :] + .05
    residual[~outside] = np.inf
    distance = residual.min(axis=2)
    best = np.argmin(np.minimum(distance, .18).sum(axis=1))
    nearest = residual[best].argmin(axis=1)
    support = []
    for axis in (0, 1):
        rows = np.flatnonzero((nearest == axis) & (distance[best] <= .12))
        if len(rows) < max(4, .10 * len(points)):
            continue
        patch = np.column_stack((local[best, rows, 1-axis], points[rows, 2]))
        span = np.ptp(np.percentile(patch, [5, 95], axis=0), axis=0)
        if span[0] >= .45 and span[1] >= .15 and np.linalg.eigvalsh(np.cov(patch.T))[0] >= .035**2:
            support.append((axis, rows))
    if not support or sum(len(rows) for _, rows in support) < max(6, .35 * len(points)):
        return None
    return axes[best], side[best], face[best], support


def fit_visible_car(cloud, origins, center, size, course):
    """Resolve the two edge-anchored rectangles by unsigned course agreement."""
    center = np.asarray(center, dtype=float)
    half = np.asarray(size) / 2
    delta = cloud - center
    body = np.abs(delta[:, 2]) < .8 * half[2]
    if body.sum() < 8:
        return None
    sensors = np.broadcast_to(origins, cloud.shape)[body] - center
    fit = _fit_visible_edges(delta[body], sensors)
    if fit is None:
        return None
    axes, side, face, support = fit
    direction = np.array([np.cos(course), np.sin(course)])
    local = delta.copy()
    local[:, :2] = delta[:, :2] @ axes
    origins_local = sensors.copy()
    origins_local[:, :2] = sensors[:, :2] @ axes
    candidates = []
    for longitudinal in (0, 1):
        bounds = half[[longitudinal, 1-longitudinal, 2]]
        # Both placements share the same near corner. With just one line,
        # keep the tangential component of the initial center unchanged.
        shift = np.zeros(2)
        for axis, _ in support:
            shift[axis] = side[axis] * (face[axis] + .05 - bounds[axis])
        alignment = direction @ axes[:, longitudinal]
        candidates.append((abs(alignment), longitudinal, bounds, shift))
    agreement, longitudinal, bounds, shift = max(candidates, key=lambda item: item[0])
    if agreement < np.cos(np.deg2rad(35)) or np.any(np.abs(shift) > bounds[:2] + .1):
        return None
    # Allow a few cm of clearance adjustment to retain previously covered
    # returns. A single marginal hit matters on a sparse scan.
    reference = delta[:, :2] @ np.array([direction, [-direction[1], direction[0]]]).T
    inside = (np.abs(reference) <= half[:2] + 1e-5).all(axis=1) & (np.abs(delta[:, 2]) <= half[2] + 1e-5)
    if inside.any():
        lower = local[inside, :2].max(axis=0) - bounds[:2]
        upper = local[inside, :2].min(axis=0) + bounds[:2]
        adjusted = np.clip(shift, lower, upper)
        for axis, _ in support:
            if lower[axis] <= upper[axis] and abs(adjusted[axis] - shift[axis]) <= .05:
                shift[axis] = adjusted[axis]
    # A weak second edge must not veto a well-supported single face.
    choices = [support]
    if len(support) == 2:
        choices.extend([[item] for item in sorted(support, key=lambda item: -len(item[1])) if len(item[1]) >= 6])
    for faces in choices:
        offset = shift.copy()
        if len(faces) == 1:
            offset[1 - faces[0][0]] = 0.
        hits = _first_hit_axes(local[body], origins_local, bounds, offset)
        if any(np.count_nonzero(hits[rows] == axis) < max(3, .6 * len(rows)) for axis, rows in faces):
            continue
        after = (np.abs(local - np.r_[offset, 0.]) <= bounds + 1e-5).all(axis=1)
        if inside.sum() - after.sum() > .03 * len(cloud):
            continue
        axis = axes[:, longitudinal]
        if direction @ axis < 0:
            axis = -axis
        return center + np.r_[axes @ offset, 0.], float(np.arctan2(axis[1], axis[0])), len(faces)
    return None


def _search(xy, z, angles, dx, dy, size, typical, step_deg):
    """Search a local XY grid for each angle, without a candidate x point tensor."""
    c, s = np.cos(angles), np.sin(angles)
    axes = np.stack((c, s, -s, c), axis=1).reshape(-1, 2, 2)
    local = axes @ xy.T
    lo, hi = _bounds(local)
    mid = (lo + hi) / 2
    local -= mid[:, :, None]
    half = size / 2 + 1e-5  # Include points on float32 box faces.
    # A true axis between grid angles can put every corner just outside.
    # Allow half a bin of angular error for ranking, not for reported coverage.
    half[:2] += half[1::-1] * np.sin(np.deg2rad(step_deg / 2))
    x_ok = np.abs(local[:, 0, None, :] - dx[:, None]) <= half[0]
    y_ok = np.abs(local[:, 1, None, :] - dy[:, None]) <= half[1]
    x_ok &= np.abs(z) <= half[2]
    # Each dot product counts the intersection of two sets of point indices.
    coverage = (x_ok.astype(np.float32) @ y_ok.transpose(0, 2, 1).astype(np.float32)) / len(z)

    # Coverage alone favours oversized boxes and cannot distinguish rotations
    # when all points fit. Penalize spread and excess, with a weak medium prior.
    spans = hi - lo
    compactness = (spans / typical[:2]).sum(axis=1)
    mismatch = np.abs(spans / size[:2] - 1).sum(axis=1) + abs(np.ptp(_bounds(z)) / size[2] - 1)
    # Compare templates only after optimizing the pose for each one.
    shift = (dx[:, None] / size[0])**2 + (dy / size[1])**2
    loss = 1 - coverage + .2 * shift + (.14 * compactness + .08 * mismatch)[:, None, None]
    a, i, j = np.unravel_index(loss.argmin(), loss.shape)
    offset = np.array([dx[i], dy[j]])
    center = (mid[a] + offset) @ axes[a]
    return loss[a, i, j], angles[a], offset, center, float(coverage[a, i, j])


def fit_anchor_box(cloud, name):
    """Fit a geometric axis modulo pi without using track or sensor heading."""
    cloud = np.asarray(cloud, dtype=np.float64)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not len(cloud) or not np.isfinite(cloud).all():
        raise ValueError('Anchor support must be nonempty finite Nx3 points')
    sizes = np.asarray(ANCHORS_LWH[name])
    origin = np.median(cloud[:, :2], axis=0)
    xy = cloud[:, :2] - origin
    # No local ground plane is available here. Do not assume scene Z=0.
    bottom, top = _bounds(cloud[:, 2])
    center_z = (bottom + top) / 2
    z = cloud[:, 2] - center_z
    if name == 'car':
        # Cover +/- 2.4 m along the body and +/- 1 m across it. The fine
        # search covers half a coarse step without a large car-sized grid.
        nx, ny, step = 12, 5, .2
    else:
        nx, ny = (3, 3) if name in _PEDESTRIANS else (8, 4)
        step = .1
    dx, dy = np.arange(-nx, nx + 1) * step, np.arange(-ny, ny + 1) * step
    coarse_angles = np.deg2rad(np.arange(0, 180, 5))
    # Try zero first so uninformative (e.g. vertical) support stays at zero.
    fine_angles = np.deg2rad(sorted(np.arange(-5, 5.5, .5), key=abs))
    fine_steps = np.arange(-5, 6) * .02
    # Include the nearest hull rectangle axis as a continuous proposal so
    # exact box corners between 0.5 degree bins are not scored as outside.
    rect = cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32)))
    edge = rect[1] - rect[0]
    hull_yaw = np.arctan2(float(edge[1]), float(edge[0]))
    # Car sizes are closer together: a .025 penalty would select medium
    # even for an exact small-car fit (medium mismatch costs only .018).
    non_medium_penalty = .015 if name == 'car' else .025
    candidates = []
    for index, size in enumerate(sizes):
        _, yaw, offset, _, _ = _search(xy, z, coarse_angles, dx, dy, size, sizes[1], 5.)
        # Refine every template: a small angle error can exclude a whole face.
        delta = (hull_yaw - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        angles = yaw + fine_angles
        if abs(delta) <= np.deg2rad(5):
            angles = np.append(angles, yaw + delta)
        fit = _search(xy, z, angles, offset[0] + fine_steps, offset[1] + fine_steps, size, sizes[1], 0.)
        loss, angle, _, center_xy, coverage = fit
        score = loss if index == 1 else loss + non_medium_penalty
        candidates.append((score, angle, center_xy, coverage, size))
    _, yaw, center_xy, coverage, size = min(candidates, key=lambda item: item[0])
    yaw = float((yaw + np.pi / 2) % np.pi - np.pi / 2)
    center = np.r_[origin + center_xy, center_z]
    return {'center_scene': center.tolist(), 'size_lwh_m': size.tolist(), 'box_yaw_rad': yaw,
            'point_coverage': coverage, 'corners_scene': box_corners(center, size, yaw).tolist()}
