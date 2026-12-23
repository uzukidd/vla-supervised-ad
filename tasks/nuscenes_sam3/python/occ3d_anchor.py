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


def _face_weights(points, origins, half):
    """Per-return XY face votes. The sign of the face comes from its scan origin."""
    visible = np.abs(origins[:, :2]) > half[:2]
    weights = visible.astype(float)
    oblique = visible.all(axis=1)
    if not oblique.any():
        return weights

    # Only ambiguous views need normals. OpenCV keeps the best K distances,
    # avoiding a dense NxN matrix. Reject line-like and non-planar patches.
    xyz = np.ascontiguousarray(points, dtype=np.float32)
    distances, ids = cv2.batchDistance(xyz[oblique], xyz, cv2.CV_32F,
                                      normType=cv2.NORM_L2SQR, K=min(15, len(xyz)))
    patches = points[ids]
    patches -= patches.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(patches.transpose(0, 2, 1) @ patches)
    normal = vectors[:, :, 0]
    normal[np.sum(normal * (origins[oblique] - points[oblique]), axis=1) < 0] *= -1
    cosine = normal[:, :2] * np.sign(origins[oblique, :2])
    planar = (values[:, 1] > .02 * values[:, 2]) & (values[:, 0] < .25 * values[:, 1])
    votes = np.where(cosine >= np.cos(np.deg2rad(20)), 1.,
                     np.where(cosine >= np.cos(np.deg2rad(40)), .5, 0.))
    votes[~planar] = 0.
    # Sparse scans cannot reliably estimate normals. Propose both faces with
    # weaker support; the first-hit test below disambiguates them after fitting.
    votes[distances[:, -1] > .8**2] = .5
    weights[oblique] = votes
    return weights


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


def align_visible_faces(cloud, origins, center, size, yaw):
    """Translate a course-aligned car in XY, never inferring its front/back heading."""
    center = np.asarray(center, dtype=float)
    half = np.asarray(size) / 2
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    local = (cloud - center) @ rotation
    # Keep the roof and lower fringe out of the plane fit, not the coverage test.
    body = np.abs(local[:, 2]) < .8 * half[2]
    points = local[body]
    if len(points) < 12:
        return center
    sensors = (np.broadcast_to(origins, local.shape)[body] - center) @ rotation
    weights = _face_weights(points, sensors, half)
    shift = np.zeros(2)
    support = {}
    for axis in (0, 1):
        across = 1 - axis
        eligible = (weights[:, axis] > 0) & (np.abs(points[:, across]) < .9 * half[across])
        if not eligible.any():
            continue
        # Positive signed distance points toward the sensor for either face.
        sign = np.sign(np.sum(np.sign(sensors[eligible, axis]) * weights[eligible, axis]))
        rows = np.flatnonzero(eligible & (sign * sensors[:, axis] > half[axis]))
        if len(rows) < 12:
            continue
        distances = sign * points[rows, axis]
        confidence = weights[rows, axis]
        order = np.argsort(distances)
        quantiles = (np.cumsum(confidence[order]) - .5 * confidence[order]) / confidence.sum()
        face = np.interp(.95, quantiles, distances[order])
        band = np.abs(distances - face) <= .12
        # At least 40% of votes must form a narrow surface, not a loose cloud.
        # A sparse, half-weight patch needs at least 12 votes in the band.
        if confidence[band].sum() < max(6., .4 * confidence.sum()):
            continue
        offset = sign * (face + .05 - half[axis])
        if abs(offset) > half[axis] + .10:
            continue
        shift[axis] = offset
        support[axis] = rows[band]

    # Validate only after the initial translation: a biased RTS center can
    # place the original first intersection metres ahead of a real return.
    while support:
        hits = _first_hit_axes(points, sensors, half, shift)
        for axis, rows in list(support.items()):
            matched = rows[hits[rows] == axis]
            if len(matched) >= 10 and len(matched) >= .6 * len(rows):
                patch = points[matched][:, [1 - axis, 2]]
                span = np.ptp(np.percentile(patch, [5, 95], axis=0), axis=0)
                # A diagonal scan line can span both dimensions but is not a surface.
                if span[0] >= .5 and span[1] >= .2 and np.linalg.eigvalsh(np.cov(patch.T))[0] >= .05**2:
                    continue
            shift[axis] = 0.
            del support[axis]
            break  # Recheck the remaining face on the new box.
        else:
            break
    if not support:
        return center
    limit = half + 1e-5
    before = (np.abs(local) <= limit).all(axis=1)
    after = (np.abs(local - np.r_[shift, 0.]) <= limit).all(axis=1)
    if before.sum() - after.sum() > .03 * len(local):
        return center
    return center + rotation[:, :2] @ shift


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
