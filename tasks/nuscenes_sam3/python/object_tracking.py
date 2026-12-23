"""Scene-local detection association with a constant-velocity Kalman filter."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from tasks.nuscenes_sam3.python.occ3d_kinematics import association_cost


MAX_GAP_SECONDS = 1.5
INNOVATION_GATE = 9.21  # 99% chi-square threshold for two position dimensions.
POSITION_NOISE = np.eye(2) * 0.5**2
MEASUREMENT = np.eye(4)[:2]


def _hungarian(cost):
    """Assign each row to a distinct column (rows <= columns)."""
    row_count, column_count = cost.shape
    row_dual = np.zeros(row_count + 1)
    column_dual = np.zeros(column_count + 1)
    owner = np.zeros(column_count + 1, dtype=np.int64)
    predecessor = np.zeros_like(owner)
    for row in range(1, row_count + 1):
        owner[0] = row
        column = 0
        visited = np.zeros(column_count + 1, dtype=bool)
        slack = np.full(column_count + 1, np.inf)
        while owner[column]:
            visited[column] = True
            current_row = owner[column]
            available = np.flatnonzero(~visited)
            reduced = cost[current_row - 1, available - 1] - row_dual[current_row] - column_dual[available]
            improved = reduced < slack[available]
            slack[available[improved]] = reduced[improved]
            predecessor[available[improved]] = column
            next_column = available[np.argmin(slack[available])]
            delta = slack[next_column]
            row_dual[owner[visited]] += delta
            column_dual[visited] -= delta
            slack[available] -= delta
            column = next_column
        while column:
            previous = predecessor[column]
            owner[column] = owner[previous]
            column = previous
    assigned = np.empty(row_count, dtype=np.int64)
    columns = np.flatnonzero(owner[1:])
    assigned[owner[columns + 1] - 1] = columns
    return assigned


def _iou(first, second):
    first_area, second_area = cv2.contourArea(first), cv2.contourArea(second)
    if first_area <= 0 or second_area <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = first_area + second_area - intersection
    return float(np.clip(intersection / union, 0, 1)) if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    class_id: int
    category: str
    state: np.ndarray
    covariance: np.ndarray
    footprint: np.ndarray
    last_seen_us: int
    observations: list = field(default_factory=list)
    # A SAM object number is only meaningful within its scene/camera/concept.
    camera_keys: dict = field(default_factory=dict)
    tracking_class: str | None = None

    def predict(self, dt):
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2) * dt
        acceleration = np.vstack((np.eye(2) * (dt**2 / 2), np.eye(2) * dt))
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + 3.0**2 * (acceleration @ acceleration.T)

    def correct(self, center):
        innovation_covariance = self.covariance[:2, :2] + POSITION_NOISE
        gain = np.linalg.solve(innovation_covariance, self.covariance[:2, :]).T
        self.state += gain @ (center[:2] - self.state[:2])
        residual = np.eye(4) - gain @ MEASUREMENT
        self.covariance = residual @ self.covariance @ residual.T + gain @ POSITION_NOISE @ gain.T


class SceneTracker:
    """Associate observed cuboids in timestamp order and assign scene-local IDs."""

    def __init__(self, profiles=None):
        self._profiles = profiles or {}
        self._active = []
        self._history = []
        self._previous_us = None

    def update(self, boxes, timestamp_us, frame_index):
        if self._previous_us is not None and timestamp_us < self._previous_us:
            raise ValueError('Tracking requires nondecreasing LiDAR timestamps')
        dt = 0.0 if self._previous_us is None else (timestamp_us - self._previous_us) / 1e6
        self._previous_us = timestamp_us
        self._active = [track for track in self._active
                        if (timestamp_us - track.last_seen_us) / 1e6 <= MAX_GAP_SECONDS]
        detections = []
        for box in boxes:
            center = np.asarray(box['center_scene'], dtype=np.float64)
            corners = np.asarray(box['corners_scene'], dtype=np.float32)
            footprint = cv2.convexHull(np.ascontiguousarray(corners[:4, :2])).reshape(-1, 2)
            category = box.get('detector_class_name') or str(box['class_id'])
            detections.append((center, footprint, category))

        matched = {}
        if self._active:
            count = len(detections)
            # Give every track an unmatched option so invalid pairs cannot steal detections.
            cost = np.full((len(self._active), count + len(self._active)), 1.05)
            cost[:, :count] = np.inf
            for row, track in enumerate(self._active):
                track.predict(dt)
                covariance = track.covariance[:2, :2] + POSITION_NOISE
                predicted_xy = track.state[:2]
                predicted_footprint = (track.footprint + predicted_xy).astype(np.float32)
                for column, (center, footprint, category) in enumerate(detections):
                    keys = boxes[column].get('camera_keys', ())
                    same = any(track.camera_keys.get(key[:2]) == key[2] for key in keys)
                    if category != track.category and not (same and boxes[column]['class_id'] == track.class_id):
                        continue
                    # For video-backed observations use the selected class model,
                    # not the detector-only 6 m gate (which rejects highway traffic).
                    name = boxes[column].get('class_name', category)
                    profile = self._profiles.get(name)
                    if keys and profile is not None and track.camera_keys:
                        if not same and any(key[:2] in track.camera_keys for key in keys):
                            continue
                        value = association_cost(track.observations, timestamp_us, center, name, profile, same)
                        if value is not None:
                            cost[row, column] = value
                        continue
                    difference = center[:2] - predicted_xy
                    # A persistent video ID is evidence, never permission to teleport.
                    limit = 6.
                    if (keys or track.camera_keys) and category in ('person', 'pedestrian'):
                        limit = min(limit, .75 + 3. * (timestamp_us - track.last_seen_us) / 1e6)
                    if difference @ difference > limit**2:
                        continue
                    distance = difference @ np.linalg.solve(covariance, difference)
                    if distance <= INNOVATION_GATE:
                        overlap = _iou(predicted_footprint, footprint)
                        value = 0.7 * np.sqrt(distance / INNOVATION_GATE) + 0.3 * (1 - overlap)
                        if same:
                            value -= .45
                        elif any(key[:2] in track.camera_keys for key in keys):
                            value += .25
                        cost[row, column] = value
            for row, column in enumerate(_hungarian(cost)):
                if column < count:
                    matched[column] = self._active[row]

        for column, (box, (center, footprint, category)) in enumerate(zip(boxes, detections)):
            track = matched.get(column)
            if track is None:
                velocity = np.asarray(box.get('velocity_scene_m_s', [0, 0, 0]), dtype=np.float64)[:2]
                track = _Track(len(self._history) + 1, int(box['class_id']), category,
                               np.r_[center[:2], velocity], np.diag([0.5**2, 0.5**2, 6.0**2, 6.0**2]),
                               footprint - center[:2], timestamp_us)
                self._active.append(track)
                self._history.append(track)
            else:
                track.correct(center)
                track.footprint = footprint - center[:2]
                track.last_seen_us = timestamp_us
            if box.get('camera_keys') and box.get('class_name', category) in self._profiles:
                track.tracking_class = box.get('class_name', category)
            for key in box.get('camera_keys', ()):
                for other in self._active:
                    if other is not track and other.camera_keys.get(key[:2]) == key[2]:
                        del other.camera_keys[key[:2]]
                track.camera_keys[key[:2]] = key[2]
            box['track_id'] = track.track_id
            track.observations.append({'frame_index': frame_index,
                                       'lidar_timestamp_us': timestamp_us,
                                       'center_scene': center.tolist()})

    def tracks(self):
        return [{'track_id': track.track_id, 'class_id': track.class_id,
                 'detector_class_name': track.category, 'observations': track.observations,
                 **({'tracking_class': track.tracking_class} if track.tracking_class else {})}
                for track in self._history]
