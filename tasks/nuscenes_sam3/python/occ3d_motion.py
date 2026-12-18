"""Offline scene-coordinate KF/CTRV-EKF and Rauch–Tung–Striebel smoothing.

The input is already associated. No smoothed or interpolated state is fed back
into point ownership, rigid templates, visibility or occupied labels.
"""
from __future__ import annotations

from collections import defaultdict
from math import atan2, cos, pi, sin

import numpy as np

from tasks.nuscenes_sam3.python.object_pointclouds import _BICYCLES, _VEHICLES
from tasks.nuscenes_sam3.python.object_tracking import MAX_GAP_SECONDS


TURN_CLASSES = _VEHICLES | _BICYCLES | {'rider'}
MIN_DIRECTION_SPEED = .2  # m/s; movement direction is undefined at rest
SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])


def _angle(value):
    return (value + pi) % (2 * pi) - pi


def _transition(state, dt, turn):
    """Return predicted state, analytic Jacobian and discrete process covariance."""
    result = state.copy()
    f = np.eye(len(state))
    g = np.zeros((len(state), 2))
    if turn:
        # [x, y, z, signed speed, heading, yaw rate]. Exact constant-turn arc,
        # with the straight-line limit for both the displacement and derivative.
        speed, heading, rate = state[3:]
        h = rate * dt / 2
        if abs(h) < 1e-4:
            sinc, derivative = 1 - h*h/6, -h/3
        else:
            sinc, derivative = sin(h)/h, (h*cos(h) - sin(h))/(h*h)
        direction = np.array([cos(heading + h), sin(heading + h)])
        normal = np.array([-direction[1], direction[0]])
        result[:2] += speed * dt * sinc * direction
        result[4] = _angle(heading + rate * dt)
        f[:2, 3] = dt * sinc * direction
        f[:2, 4] = speed * dt * sinc * normal
        f[:2, 5] = speed * dt**2 / 2 * (derivative * direction + sinc * normal)
        f[4, 5] = dt
        # Longitudinal acceleration and angular acceleration (m/s², rad/s²).
        g[:2, 0] = .5 * dt**2 * direction
        g[3, 0] = dt
        g[4, 1], g[5, 1] = .5 * dt**2, dt
        noise = [2.0, .55]
    else:
        # [x, y, z, vx, vy]: single integrator with unobserved random-walk velocity.
        result[:2] += dt * state[3:]
        f[:2, 3:] = np.eye(2) * dt
        g[:2] = np.eye(2) * (.5 * dt**2)
        g[3:] = np.eye(2) * dt
        noise = [1.2, 1.2]
    q = (g * np.square(noise)) @ g.T
    q[2, 2] = .12**2 * dt  # vertical center random walk, not a measured vertical speed
    return result, f, q


def _update(state, cov, box, turn):
    z = list(box['center_scene'])
    std = [.30, .30, .25] if box.get('source') == 'sam3_lidar' else [.18, .18, .15]
    axes = [0, 1, 2]
    if turn and box.get('yaw_rad') is not None:
        axes.append(4)
        std.append(.30)
        z.append(box['yaw_rad'])
    h = np.eye(len(state))[axes]
    residual = np.asarray(z) - h @ state
    if len(axes) == 4:
        residual[3] = _angle(residual[3])
    r = np.diag(np.square(std))
    gain = np.linalg.solve(h @ cov @ h.T + r, h @ cov).T
    state = state + gain @ residual
    if turn:
        state[4] = _angle(state[4])
    # Joseph form prevents loss of positive semidefiniteness on long tracks.
    a = np.eye(len(state)) - gain @ h
    return state, a @ cov @ a.T + gain @ r @ gain.T


def _filter(times, boxes, turn):
    """First and last entries are observed; interior None entries are prediction-only."""
    start = np.array(boxes[0]['center_scene'], dtype=float)
    sigma = .30 if boxes[0].get('source') == 'sam3_lidar' else .18
    if turn:
        # A nonzero initial course is needed to linearize a position-only CTRV.
        heading = boxes[0].get('yaw_rad')
        if heading is None:
            heading = 0.
            for box in boxes[1:]:
                if box is not None:
                    dx, dy = np.asarray(box['center_scene'])[:2] - start[:2]
                    if np.hypot(dx, dy) > .15:
                        heading = atan2(dy, dx)
                        break
        state = np.r_[start, 0., heading, 0.]
        std = [sigma, sigma, sigma, 12., .30 if boxes[0].get('yaw_rad') is not None else 1., .6]
    else:
        state = np.r_[start, 0., 0.]
        std = [sigma, sigma, sigma, 3., 3.]
    cov = np.diag(np.square(std))
    forward = [(state, cov)]
    predictions = []
    for dt, box in zip(np.diff(times), boxes[1:], strict=True):
        state, f, q = _transition(state, dt, turn)
        cov = f @ cov @ f.T + q
        predictions.append((state, cov, f))
        if box is not None:
            state, cov = _update(state, cov, box, turn)
        forward.append((state, cov))

    smooth = forward.copy()
    for k in reversed(range(len(predictions))):
        predicted, prior, f = predictions[k]
        state, cov = forward[k]
        next_state, next_cov = smooth[k + 1]
        gain = np.linalg.solve(prior, f @ cov).T
        delta = next_state - predicted
        if turn:
            delta[4] = _angle(delta[4])
        estimate = state + gain @ delta
        if turn:
            estimate[4] = _angle(estimate[4])
        p = cov + gain @ (next_cov - prior) @ gain.T
        smooth[k] = (estimate, (p + p.T) / 2)
    return forward, smooth


def _size(box):
    corners = np.asarray(box['corners_scene'])
    return np.linalg.norm(corners[[1, 3, 4]] - corners[0], axis=1)


def _track_size(boxes):
    # Detector dimensions use object axes. Never pool them with scene-aligned
    # extents of partial SAM clusters when a rigid box is available.
    rigid = [b for b in boxes if b.get('yaw_rad') is not None]
    chosen = rigid or boxes
    sizes = np.array([_size(b) for b in chosen])
    weights = np.clip([b.get('score', 1.) for b in chosen], .05, 1.)
    result = []
    for values in sizes.T:
        order = np.argsort(values)
        w = weights[order]
        quantiles = (np.cumsum(w) - .5 * w) / w.sum()
        result.append(float(np.interp(.85, quantiles, values[order])))
    return result, bool(rigid)


def _segment(records, indices, observations, name, tid, segment):
    frames = records[indices[0]:indices[-1] + 1]
    boxes = [observations.get(i) for i in range(indices[0], indices[-1] + 1)]
    turn = name in TURN_CLASSES
    times = [(frame['timestamp_us'] - frames[0]['timestamp_us']) / 1e6 for frame in frames]
    forward, smooth = _filter(times, boxes, turn)
    size, oriented = _track_size([observations[i] for i in indices])
    known_speed = len(indices) > 1
    valid_rate = len(indices) >= 3
    path = []
    for frame, box, (filtered, _), (x, p) in zip(frames, boxes, forward, smooth, strict=True):
        velocity = x[3] * np.array([cos(x[4]), sin(x[4])]) if turn else x[3:5]
        speed = float(np.linalg.norm(velocity))
        moving = known_speed and speed >= MIN_DIRECTION_SPEED
        course = atan2(velocity[1], velocity[0]) if moving else None
        # A motion heading alone does not establish body orientation (e.g. reversing).
        body = float(x[4]) if turn and oriented else None
        raw_yaw = box.get('yaw_rad') if box else None
        yaw = body if body is not None else (raw_yaw or 0.)
        rotation = np.array([[cos(yaw), -sin(yaw), 0.], [sin(yaw), cos(yaw), 0.], [0., 0., 1.]])
        corners = x[:3] + (SIGNS * (.5 * np.array(size))) @ rotation.T
        state = {
            'track_id': tid, 'class_name': name, 'segment': segment, 'observed': box is not None,
            'model': 'ctrv_ekf_rts' if turn else 'cv_kf_rts', 'source': box.get('source') if box else None,
            'raw_center_scene': list(box['center_scene']) if box else None,
            'raw_size_lwh_m': _size(box).tolist() if box else None,
            'filtered_center_scene': filtered[:3].tolist(), 'center_scene': x[:3].tolist(),
            'position_std_m': np.sqrt(np.maximum(0, np.diag(p)[:3])).tolist(),
            'velocity_xy_scene_m_s': velocity.tolist() if known_speed else None,
            'speed_m_s': speed if known_speed else None, 'motion_yaw_rad': course, 'body_yaw_rad': body,
            'yaw_rate_rad_s': float(x[5]) if turn and moving and valid_rate else None,
            'size_lwh_m': size, 'box_yaw_rad': yaw, 'corners_scene': corners.tolist(),
        }
        frame['motion_states'].append(state)
        path.append({'lidar_timestamp_us': frame['timestamp_us'], 'center_scene': state['center_scene'],
                     'observed': state['observed'], 'segment': segment})
    return path


def smooth_tracks(records, tracks):
    """Annotate complete scene records before selecting output frames; never join separate IDs."""
    by_id = defaultdict(dict)
    for i, record in enumerate(records):
        record['motion_states'] = []
        for box in [*record['boxes'], *record.get('observed_clusters', ())]:
            tid = box['track_id']
            if i in by_id[tid]:
                raise ValueError(f'Duplicate observation of track {tid} at frame {i}')
            by_id[tid][i] = box
    for track in tracks:
        tid = track['track_id']
        observations = by_id[tid]
        path = track['rts_observations'] = []
        indices = list(observations)
        start = 0
        segment = 0
        for end in range(1, len(indices) + 1):
            if end < len(indices):
                gap = records[indices[end]]['timestamp_us'] - records[indices[end - 1]]['timestamp_us']
                if 0 < gap <= MAX_GAP_SECONDS * 1e6 and all(
                    records[k]['timestamp_us'] < records[k + 1]['timestamp_us']
                    for k in range(indices[end - 1], indices[end])
                ):
                    continue
            path.extend(_segment(records, indices[start:end], observations, track['detector_class_name'], tid, segment))
            start = end
            segment += 1
