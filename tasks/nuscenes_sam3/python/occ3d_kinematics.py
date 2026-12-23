"""Per-class SAM3 association settings and scene-space motion prediction."""
from math import atan2, cos, isfinite, sin, tan

import numpy as np

from tasks.nuscenes_sam3.python.object_pointclouds import _DYNAMIC_NAMES, _PEDESTRIANS


# Reference displacement includes 0.75 m of localization tolerance at 2 Hz.
REFERENCE_SECONDS = .5
_SPEEDS = {'pedestrian': 5, 'person': 5, 'bicycle': 12, 'bike': 25, 'motorcycle': 25, 'rider': 25,
           'vehicle': 40, 'car': 40, 'truck': 30, 'bus': 25, 'trailer': 25, 'construction_vehicle': 15}
TRACK_DEFAULTS = {
    name: {'max_distance_m': .75 + _SPEEDS[name] * REFERENCE_SECONDS,
           'model': 'single_integrator' if name in _PEDESTRIANS else 'bicycle'}
    for name in sorted(_DYNAMIC_NAMES)
}


def tracking_profiles(classes, overrides):
    """Validate only selected 3-D classes; static prompts keep camera-local IDs."""
    names = set(classes.values()) & _DYNAMIC_NAMES
    if not isinstance(overrides, dict) or not set(overrides) <= names:
        raise ValueError('跟踪参数只能配置已勾选的三维目标类别')
    result = {}
    for name in sorted(names):
        row = overrides.get(name, TRACK_DEFAULTS[name])
        if not isinstance(row, dict) or set(row) != {'max_distance_m', 'model'}:
            raise ValueError(f'{name} 需要最大移动距离和运动学模型')
        distance = row['max_distance_m']
        if type(distance) not in (float, int) or not .01 <= distance <= 200 or not isfinite(distance):
            raise ValueError(f'{name} 最大移动距离须在 0.01 至 200 米之间')
        if row['model'] not in ('single_integrator', 'bicycle'):
            raise ValueError(f'{name} 运动学模型无效')
        result[name] = dict(row)
    return result


def wheelbase(name):
    # Nominal wheelbase in metres for a virtual no-slip bicycle.
    return {'car': 2.7, 'vehicle': 2.7, 'truck': 4.5, 'bus': 5.5, 'trailer': 5.,
            'construction_vehicle': 3., 'bicycle': 1.1}.get(name, 1.4)


def predict_xy(history, timestamp_us, name, model):
    """Use the last real displacements, never interpolated/smoothed samples."""
    last = history[-1]
    xy = np.asarray(last['center_scene'][:2], dtype=float)
    if len(history) < 2:
        return xy
    dt = (timestamp_us - last['lidar_timestamp_us']) / 1e6
    previous = history[-2]
    span = (last['lidar_timestamp_us'] - previous['lidar_timestamp_us']) / 1e6
    if span <= 0 or dt <= 0:
        return xy
    delta = xy - previous['center_scene'][:2]
    velocity = delta / span
    if model == 'single_integrator' or len(history) < 3 or np.linalg.norm(delta) < .4:
        return xy + velocity * dt
    # Two chord directions estimate heading change at their time midpoints.
    earlier = history[-3]
    prev_span = (previous['lidar_timestamp_us'] - earlier['lidar_timestamp_us']) / 1e6
    prev_delta = np.subtract(previous['center_scene'][:2], earlier['center_scene'][:2])
    if prev_span <= 0 or np.linalg.norm(prev_delta) < .4:
        return xy + velocity * dt
    heading = atan2(delta[1], delta[0])
    change = heading - atan2(prev_delta[1], prev_delta[0])
    rate = 2 * atan2(sin(change), cos(change)) / (span + prev_span)
    speed = np.linalg.norm(velocity)
    length = wheelbase(name)
    # Limit steering and lateral acceleration to avoid turns from noisy centers.
    max_steer = min(.6, atan2(6. * length, speed**2))
    steer = np.clip(atan2(rate * length, speed), -max_steer, max_steer)
    rate = speed * tan(steer) / length
    mid = heading + rate * (span + dt) / 2
    return xy + speed * dt * np.sinc(rate * dt / (2 * np.pi)) * np.array([cos(mid), sin(mid)])


def association_cost(history, timestamp_us, center, name, profile, same_key):
    """Hard displacement limit, then a tighter gate about the prediction."""
    last = history[-1]
    dt = (timestamp_us - last['lidar_timestamp_us']) / 1e6
    maximum = profile['max_distance_m']
    tolerance = min(.75, maximum * .5)
    limit = tolerance + (maximum - tolerance) * dt / REFERENCE_SECONDS
    if dt <= 0 or np.linalg.norm(np.subtract(center[:2], last['center_scene'][:2])) > limit:
        return None
    prediction = predict_xy(history, timestamp_us, name, profile['model'])
    residual = np.linalg.norm(np.subtract(center[:2], prediction))
    # Bootstrap a fast track only with a persistent local identity. A camera
    # handoff needs much stronger spatial evidence than a shared key.
    if len(history) == 1:
        if same_key:
            # An unconfirmed key may have been recycled. A well-predicted
            # camera handoff should beat a large, otherwise unexplained jump.
            return .10 + .35 * np.sqrt(residual / limit)
        return .6 + .3 * residual if residual <= 1. else None
    gate = min(limit, 2. + 4. * dt**2 if same_key else min(2., 1. + 3. * dt**2))
    if residual > gate:
        return None
    return .35 * residual / gate if same_key else .15 + .40 * residual / gate
