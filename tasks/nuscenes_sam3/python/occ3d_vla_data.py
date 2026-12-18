"""Read exported VLA bag scenes in a local, planar base_link coordinate frame."""
from __future__ import annotations

import ctypes
from ctypes.util import find_library
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import struct
import sys

import cv2
import numpy as np
import yaml


CAMERA_NAMES = ('front', 'left_front', 'right_front', 'rear', 'left_rear', 'right_rear')
LIDAR_NAMES = ('front', 'left', 'right', 'back')
_IMU = '/imu/data_raw'
_VELOCITY = '/cmd_vel_feedback'
_SCHEMAS = {_IMU: 'sensor_msgs/msg/Imu', _VELOCITY: 'geometry_msgs/msg/Twist'}
_MAGIC = b'\x89MCAP0\r\n'
_RECORD = struct.Struct('<BQ')
_MESSAGE = struct.Struct('<HIQQ')
_COMPONENT = re.compile(r'[A-Za-z0-9_-]+')
_NS = 1_000_000_000
# Columns are optical right, down, forward expressed in body forward, left, up.
_OPTICAL_TO_BODY = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


@dataclass(frozen=True)
class VlaCameraFrame:
    name: str
    path: Path
    timestamp_ns: int
    receive_timestamp_ns: int
    header_timestamp_ns: int
    width: int
    height: int
    camera_to_ego: np.ndarray
    intrinsic: np.ndarray
    source_intrinsic: np.ndarray
    source_distortion: np.ndarray
    model: str


@dataclass(frozen=True)
class VlaLidarFrame:
    name: str
    path: Path
    timestamp_ns: int
    receive_timestamp_ns: int
    header_timestamp_ns: int
    lidar_to_ego: np.ndarray
    layout: dict


@dataclass(frozen=True)
class VlaSample:
    token: str
    timestamp_ns: int
    ego_to_scene: np.ndarray
    cameras: tuple[VlaCameraFrame, ...]
    lidars: tuple[VlaLidarFrame, ...]


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _asset(root, relative, *, directory=False):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f'Invalid scene asset {relative!r} under {root}')
    return path


def _identifier(value):
    if not isinstance(value, str) or not _COMPONENT.fullmatch(value):
        raise ValueError(f'Invalid VLA identifier {value!r}')
    return value


def scenes_for(root: str | Path) -> dict[str, Path]:
    """Find exported VLA scenes by manifest name under a scene or dataset directory."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f'Expected a VLA dataset or scene directory: {root}')
    direct = (root / 'manifest.json').is_file()
    candidates = [root] if direct else sorted(path.parent for path in root.glob('*/manifest.json'))
    scenes = {}
    for path in candidates:
        try:
            manifest = _json(_asset(path, 'manifest.json'))
            if not isinstance(manifest, dict) or not {'name', 'frames', 'bag', 'calibration_snapshot'} <= manifest.keys():
                continue
            name = _identifier(manifest['name'])
        except (OSError, ValueError, RuntimeError):
            # A broken or unrelated manifest must not hide other usable scenes.
            continue
        if name in scenes:
            raise ValueError(f'Duplicate VLA scene {name!r} under {root}')
        scenes[name] = path
    if not scenes:
        raise ValueError(f'No exported VLA scenes in {root}')
    return scenes


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError('Truncated MCAP record')
    return data


def _string(data, offset):
    size, = struct.unpack_from('<I', data, offset)
    start = offset + 4
    end = start + size
    if end > len(data):
        raise ValueError('Truncated MCAP string')
    return bytes(data[start:end]).decode('utf-8'), end


@lru_cache(maxsize=1)
def _zstd_native():
    candidates = (find_library('zstd'), 'libzstd.so.1', 'libzstd.dylib',
                  'libzstd.dll', 'zstd.dll', str(Path(sys.prefix) / 'Library/bin/zstd.dll'))
    for name in candidates:
        if name:
            try:
                library = ctypes.CDLL(name)
                break
            except OSError:
                pass
    else:
        raise RuntimeError('Zstd MCAP needs compression.zstd, the zstandard package, or the system libzstd')
    decoder = library.ZSTD_decompress
    decoder.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t)
    decoder.restype = ctypes.c_size_t
    return decoder


def _decode_zstd(data, size):
    try:
        from compression import zstd
    except ImportError:
        try:
            import zstandard
        except ImportError:
            result = ctypes.create_string_buffer(size)
            if _zstd_native()(result, size, data, len(data)) != size:
                raise ValueError('Invalid Zstd MCAP chunk')
            return memoryview(result)
        return zstandard.ZstdDecompressor().decompress(data, max_output_size=size)
    return zstd.decompress(data)


def _chunk(data):
    size, = struct.unpack_from('<Q', data, 16)
    compression, offset = _string(data, 28)
    encoded_size, = struct.unpack_from('<Q', data, offset)
    encoded = data[offset + 8:]
    if len(encoded) != encoded_size:
        raise ValueError('Invalid MCAP chunk length')
    if compression == 'zstd':
        decoded = _decode_zstd(encoded, size)
    elif not compression:
        decoded = encoded
    else:
        raise ValueError(f'Unsupported VLA MCAP compression {compression!r}')
    if len(decoded) != size:
        raise ValueError('Unexpected decoded MCAP chunk length')
    return memoryview(decoded)


def _stream_records(stream, stop):
    while stream.tell() < stop:
        offset = stream.tell()
        opcode, length = _RECORD.unpack(_read_exact(stream, _RECORD.size))
        if stream.tell() + length > stop:
            raise ValueError('MCAP record crosses section boundary')
        yield offset, opcode, length
        stream.seek(offset + _RECORD.size + length)


def _mcap_messages(path):
    """Yield the two ROS2 telemetry topics using the MCAP summary to skip other chunks."""
    channels, schemas = {}, {}

    def accept(opcode, data):
        if opcode == 0x03:  # Schema
            schema_id, = struct.unpack_from('<H', data)
            schemas[schema_id] = _string(data, 2)[0]
        elif opcode == 0x04:  # Channel
            channel_id, schema_id = struct.unpack_from('<HH', data)
            topic, offset = _string(data, 4)
            if topic in _SCHEMAS:
                encoding, _ = _string(data, offset)
                if encoding != 'cdr' or schemas.get(schema_id) != _SCHEMAS[topic]:
                    raise ValueError(f'Unexpected VLA MCAP schema for {topic} in {path}')
                channels[channel_id] = topic
        elif opcode == 0x05:  # Message
            channel_id, _, log_time, publish_time = _MESSAGE.unpack_from(data)
            if channel_id in channels:
                return channels[channel_id], log_time, publish_time, data[_MESSAGE.size:]
        return None

    def chunk_messages(data):
        records = _chunk(data).cast('B')
        offset = 0
        while offset < len(records):
            opcode, length = _RECORD.unpack_from(records, offset)
            start = offset + _RECORD.size
            offset = start + length
            if offset > len(records):
                raise ValueError('Truncated record in MCAP chunk')
            if opcode in (0x03, 0x04, 0x05):
                message = accept(opcode, records[start:offset])
                if message is not None:
                    yield message

    with path.open('rb') as stream:
        if _read_exact(stream, len(_MAGIC)) != _MAGIC:
            raise ValueError(f'Invalid MCAP magic in {path}')
        stream.seek(-37, 2)  # Footer record (9 + 20 bytes) and trailing magic (8).
        footer_offset = stream.tell()
        footer = _read_exact(stream, 37)
        if _RECORD.unpack_from(footer) != (0x02, 20) or footer[-8:] != _MAGIC:
            raise ValueError(f'Invalid MCAP footer in {path}')
        summary, summary_offsets = struct.unpack_from('<QQ', footer, _RECORD.size)
        chunk_indices = []
        if summary:
            stream.seek(summary)
            for _, opcode, length in _stream_records(stream, summary_offsets or footer_offset):
                if opcode in (0x03, 0x04):
                    accept(opcode, _read_exact(stream, length))
                elif opcode == 0x08:  # Chunk Index
                    data = _read_exact(stream, length)
                    chunk_offset, chunk_length, index_size = struct.unpack_from('<QQI', data, 16)
                    if index_size % 10 or 36 + index_size > len(data):
                        raise ValueError('Invalid MCAP chunk message index')
                    indexed_channels = {struct.unpack_from('<H', data, i)[0]
                                        for i in range(36, 36 + index_size, 10)}
                    chunk_indices.append((chunk_offset, chunk_length, indexed_channels))
        # In a standard indexed rosbag, all message data are inside indexed chunks.
        if chunk_indices and channels:
            for offset, expected_length, index_channels in chunk_indices:
                if index_channels and channels.keys().isdisjoint(index_channels):
                    continue
                stream.seek(offset)
                opcode, length = _RECORD.unpack(_read_exact(stream, _RECORD.size))
                if opcode != 0x06 or length + _RECORD.size != expected_length:
                    raise ValueError('MCAP chunk differs from its index')
                yield from chunk_messages(_read_exact(stream, length))
        else:
            stream.seek(len(_MAGIC))
            for _, opcode, length in _stream_records(stream, summary or footer_offset):
                if opcode == 0x06:
                    yield from chunk_messages(_read_exact(stream, length))
                elif opcode in (0x03, 0x04, 0x05):
                    message = accept(opcode, _read_exact(stream, length))
                    if message is not None:
                        yield message


def _cdr_order(data):
    kind = bytes(data[:2])
    if kind == b'\0\1':
        return '<'
    if kind == b'\0\0':
        return '>'
    raise ValueError(f'Unsupported ROS2 CDR encoding {kind.hex()}')


def _read_motion(files):
    imu, velocity, offsets = {}, {}, {'imu_log_minus_header_ns': [],
                                     'velocity_log_minus_publish_ns': []}
    for path in files:
        for topic, receive_ns, publish_ns, data in _mcap_messages(path):
            order = _cdr_order(data)
            if topic == _IMU:
                sec, nsec, frame_size = struct.unpack_from(order + 'iII', data, 4)
                header_ns = sec * _NS + nsec
                if not 0 <= nsec < _NS or abs(receive_ns - header_ns) > _NS:
                    raise ValueError(f'IMU header is outside the bag clock at {receive_ns}')
                # CDR aligns fields relative to the payload after the 4-byte header.
                # Orientation (4 doubles) and covariance (9 doubles) precede gyro XYZ.
                orientation_offset = 4 + ((12 + frame_size + 7) // 8) * 8
                gyro_z, = struct.unpack_from(order + 'd', data, orientation_offset + 15 * 8)
                imu[header_ns] = gyro_z
                offsets['imu_log_minus_header_ns'].append(receive_ns - header_ns)
            else:
                vx, vy, _, _, _, angular_z = struct.unpack_from(order + '6d', data, 4)
                # Twist has no Header. A zero MCAP publish time denotes an unset stamp.
                timestamp_ns = publish_ns or receive_ns
                if abs(receive_ns - timestamp_ns) > _NS:
                    raise ValueError(f'Velocity publish time is outside the bag clock at {receive_ns}')
                velocity[timestamp_ns] = (vx, vy, angular_z)
                offsets['velocity_log_minus_publish_ns'].append(receive_ns - timestamp_ns)
    return imu, velocity, offsets


class _PlanarPose:
    def __init__(self, imu, velocity, anchor_ns, required_times):
        imu_times = np.asarray(sorted(imu), dtype=np.int64)
        twist_times = np.asarray(sorted(velocity), dtype=np.int64)
        for name, stamps in ((_IMU, imu_times), (_VELOCITY, twist_times)):
            if len(stamps) < 2 or np.max(np.diff(stamps)) > 250_000_000:
                raise ValueError(f'Insufficient continuous VLA telemetry on {name}')
            if min(required_times) < stamps[0] - 150_000_000 or max(required_times) > stamps[-1] + 150_000_000:
                raise ValueError(f'VLA sample timestamps exceed telemetry coverage on {name}')
        gyro = np.asarray([imu[key] for key in imu_times], dtype=np.float64)
        twist = np.asarray([velocity[key] for key in twist_times], dtype=np.float64)
        if not np.isfinite(gyro).all() or not np.isfinite(twist[:, :2]).all():
            raise ValueError('Nonfinite VLA motion telemetry')
        grid = np.union1d(np.union1d(imu_times, twist_times), required_times)
        seconds = (grid - anchor_ns) / _NS
        # Constant endpoint velocity/rate only for short slice-edge extrapolation.
        rate = np.interp(seconds, (imu_times - anchor_ns) / _NS, gyro)
        body_velocity = np.column_stack([np.interp(seconds, (twist_times - anchor_ns) / _NS, values)
                                         for values in twist[:, :2].T])
        dt = np.diff(seconds)
        yaw = np.r_[0., np.cumsum((rate[:-1] + rate[1:]) * 0.5 * dt)]
        anchor_index = np.searchsorted(grid, anchor_ns)
        yaw -= yaw[anchor_index]
        cosine, sine = np.cos(yaw), np.sin(yaw)
        vx, vy = body_velocity.T
        scene_velocity = np.column_stack((cosine * vx - sine * vy, sine * vx + cosine * vy))
        xy = np.vstack((np.zeros(2), np.cumsum((scene_velocity[:-1] + scene_velocity[1:]) * 0.5 * dt[:, None], axis=0)))
        xy -= xy[anchor_index]
        self.transforms = {}
        for timestamp_ns in required_times:
            i = np.searchsorted(grid, timestamp_ns)
            transform = np.eye(4)
            transform[:2, :2] = ((cosine[i], -sine[i]), (sine[i], cosine[i]))
            transform[:2, 3] = xy[i]
            self.transforms[timestamp_ns] = transform
        finite_angular = twist[np.isfinite(twist[:, 2]), 2]
        self.diagnostics = dict(imu_gyro_z_median_rad_s=float(np.median(gyro)),
                                velocity_angular_z_raw_median=float(np.median(finite_angular)) if len(finite_angular) else None,
                                velocity_speed_median_m_s=float(np.median(np.hypot(*twist[:, :2].T))))


def _matrices(path, names):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        if not storage.isOpened():
            raise ValueError(f'Could not open VLA calibration {path}')
        values = {name: storage.getNode(name).mat() for name in names}
        if any(value is None or not np.isfinite(value).all() for value in values.values()):
            raise ValueError(f'Missing or nonfinite VLA calibration matrices in {path}')
        return values
    finally:
        storage.release()


def _extrinsics(path, prefix, names):
    keys = {name: f'{prefix}_{name}_in_baselink' for name in names}
    values = _matrices(path, [f'{key}_{suffix}' for key in keys.values() for suffix in ('rotation', 'translation')])
    result = {}
    for name, key in keys.items():
        rotation = values[key + '_rotation']
        translation = values[key + '_translation'].reshape(-1)
        if (rotation.shape != (3, 3) or translation.shape != (3,) or
                not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-5) or
                not np.isclose(np.linalg.det(rotation), 1., rtol=0, atol=1e-5)):
            raise ValueError(f'Invalid sensor-to-base_link transform {key} in {path}')
        # The YAML coefficients are rounded. Project the validated rotation to SO(3).
        u, _, vt = np.linalg.svd(rotation)
        transform = np.eye(4)
        transform[:3, :3] = u @ vt
        transform[:3, 3] = translation
        result[name] = transform
    return result


def _rectified_intrinsic(intrinsic, distortion, size):
    rectified = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        intrinsic, distortion, size, np.eye(3), balance=0.)
    cropped = not np.isfinite(rectified).all() or min(rectified[0, 0], rectified[1, 1]) <= 0
    if cropped:
        rectified = intrinsic.copy()
        rectified[:2, 2] = (np.asarray(size) - 1) / 2

    # Angular fisheye radius must be monotonic over the retained rays. A fitted
    # polynomial can turn over before the full image extent (scene_0004 left rear).
    derivative = np.r_[1., distortion * (3, 5, 7, 9)]
    roots = np.polynomial.polynomial.polyroots(derivative)
    turning_angles = [np.sqrt(root.real) for root in roots if abs(root.imag) < 1e-8 and root.real > 0]
    if turning_angles and min(turning_angles) < np.pi / 2:
        width, height = size
        corners = np.array([(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)])
        normalized = (corners - rectified[:2, 2]) / (rectified[0, 0], rectified[1, 1])
        scale = np.linalg.norm(normalized, axis=1).max() / np.tan(0.95 * min(turning_angles))
        if scale > 1.:
            rectified[:2, :2] *= scale
            cropped = True
    return rectified, cropped


def _camera_calibration(root, config):
    extrinsics = _extrinsics(_asset(root, 'cameras/cam_extrinsics/cams_in_baselink.yaml'), 'cam', CAMERA_NAMES)
    model = config['model']
    if model != 'fisheye' or config['axes'] not in ('body', 'optical'):
        raise ValueError(f'Unsupported VLA camera calibration convention: {config}')
    size = tuple(int(dim) for dim in config['image_size'])
    if len(size) != 2 or min(size) <= 0:
        raise ValueError('Invalid VLA camera calibration image size')
    calibration = {}
    for name, transform in extrinsics.items():
        if config['axes'] == 'body':
            transform[:3, :3] = transform[:3, :3] @ _OPTICAL_TO_BODY
        paths = sorted((root / f'cameras/cam_intrinsics/cam_{name}').glob('inparam_*.yaml'))
        if len(paths) != 1:
            raise ValueError(f'Expected exactly one VLA intrinsic calibration for {name}')
        values = _matrices(_asset(root, paths[0]), ('K', 'D'))
        intrinsic = values['K']
        distortion = values['D'].reshape(-1)
        if (intrinsic.shape != (3, 3) or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0 or
                not np.allclose(intrinsic[2], (0., 0., 1.)) or distortion.shape != (4,)):
            raise ValueError(f'Invalid VLA fisheye intrinsics for {name}')
        rectified, cropped = _rectified_intrinsic(intrinsic, distortion, size)
        calibration[name] = (transform, intrinsic, distortion, rectified, cropped)
    return calibration, model, size


def _timing(row, reference_ns, tolerance_ns, kind, scan_period_ns=0):
    receive_ns, header_ns = int(row['stamp_ns']), int(row['header_stamp_ns'])
    offset = receive_ns - reference_ns
    if offset != int(row['offset_ns']) or abs(offset) > tolerance_ns:
        raise ValueError(f'Invalid frame synchronization offset for {row["topic"]}')
    lag = receive_ns - header_ns
    if abs(lag) > _NS or header_ns <= 0:
        raise ValueError(f'{row["topic"]} {kind} header time is outside the bag clock')
    # Receipt roughly one scan period after the header suggests a scan-start stamp.
    # Exported XYZ has no point times, so represent the rigid scan at its midpoint.
    midpoint_shift = scan_period_ns // 2 if scan_period_ns * 0.75 <= lag <= scan_period_ns * 1.5 else 0
    return header_ns + midpoint_shift, receive_ns, header_ns


def _stats(values):
    return dict(min=int(min(values)), median=int(np.median(values)), max=int(max(values)))


_POINT_FIELD_TYPES = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def _pointcloud(frame):
    layout = frame.layout
    width, height, point_step, row_step = (int(layout[key]) for key in ('width', 'height', 'point_step', 'row_step'))
    raw = frame.path.read_bytes()
    if min(width, height, point_step) <= 0 or row_step < width * point_step or len(raw) != row_step * height:
        raise ValueError(f'VLA point cloud byte count differs from layout: {frame.path}')
    names = ('x', 'y', 'z', 'intensity')
    fields = {field['name']: field for field in layout['fields']}
    order = '>' if layout['is_bigendian'] else '<'
    types, offsets = [], []
    for name in names:
        if name not in fields or int(fields[name]['count']) != 1:
            raise ValueError(f'Missing scalar point field {name} in {frame.path}')
        dtype = np.dtype(order + _POINT_FIELD_TYPES[int(fields[name]['datatype'])])
        offset = int(fields[name]['offset'])
        if offset < 0 or offset + dtype.itemsize > point_step:
            raise ValueError(f'Point field {name} exceeds point stride in {frame.path}')
        types.append(dtype)
        offsets.append(offset)
    dtype = np.dtype(dict(names=names, formats=types, offsets=offsets, itemsize=point_step))
    grid = np.ndarray((height, width), dtype=dtype, buffer=raw, strides=(row_step, point_step))
    points = np.column_stack([grid[name].reshape(-1) for name in names]).astype(np.float32, copy=False)
    return points[np.isfinite(points).all(axis=1)]


def scene_index(root: Path):
    """Check VLA metadata without reading images, point clouds or MCAP records."""
    manifest = _json(_asset(root, 'manifest.json'))
    if manifest['format_version'] != 1 or manifest['status'] != 'complete':
        raise ValueError(f'Expected a completed version 1 VLA scene: {root}')
    frames = _json(_asset(root, manifest['frames']))
    if (frames['format_version'] != 1 or frames['time_basis'] != 'bag_receive_ns'
            or not isinstance(frames['frames'], list) or not frames['frames']):
        raise ValueError(f'Unsupported VLA frame manifest in {root}')
    for row in frames['frames']:
        if (not isinstance(row, dict) or not isinstance(row.get('cameras'), dict)
                or not isinstance(row.get('lidars'), dict) or row['cameras'].keys() != set(CAMERA_NAMES)
                or row['lidars'].keys() != set(LIDAR_NAMES)):
            raise ValueError(f'Incomplete camera or LiDAR sample in {root}')
    calibration = _asset(root, manifest['calibration_snapshot'], directory=True)
    bag = _asset(root, manifest['bag'], directory=True)
    _asset(calibration, 'preview.yaml')
    _asset(bag, 'metadata.yaml')
    return manifest, frames


class VlaScene:
    """Load a scene manifest, relative planar poses, rectified cameras and merged LiDAR."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve(strict=True)
        manifest, frames = scene_index(self.root)
        self.name = _identifier(manifest['name'])
        rows = frames['frames']
        refs = [int(row['reference_time_ns']) for row in rows]
        tokens = [_identifier(row['frame_id']) for row in rows]
        begin, end = (int(manifest[field]) for field in ('effective_start_ns', 'effective_end_ns_exclusive'))
        if (not begin <= refs[0] <= refs[-1] < end or any(a >= b for a, b in zip(refs, refs[1:])) or
                len(set(tokens)) != len(tokens)):
            raise ValueError(f'Invalid VLA frame order or identity in {self.root}')
        tolerance_ns = int(frames['tolerance_ns'])
        calibration = _asset(self.root, manifest['calibration_snapshot'], directory=True)
        preview = yaml.safe_load(_asset(calibration, 'preview.yaml').read_text(encoding='utf-8'))
        camera_calibration, model, size = _camera_calibration(calibration, preview['camera'])
        lidar_calibration = _extrinsics(_asset(calibration, 'lidars/lidars_extrinsics/lidars_in_baselink.yaml'),
                                        'lidar', LIDAR_NAMES)
        lidar_topics = preview['lidar_topics']
        periods = {name: round((end - begin) / int(manifest['message_counts'][lidar_topics[name]]))
                   for name in LIDAR_NAMES}
        timings, required_times = [], set(refs)
        camera_lags, lidar_lags, midpoint_offsets = [], [], []
        for row, reference_ns in zip(rows, refs):
            cameras, lidars = row['cameras'], row['lidars']
            camera_times, lidar_times = {}, {}
            for name in CAMERA_NAMES:
                camera = cameras[name]
                if camera['topic'] != f'/camera_{name}/h264' or (camera['width'], camera['height']) != size:
                    raise ValueError(f'Camera topic or image size differs for {name}')
                camera_times[name] = _timing(camera, reference_ns, tolerance_ns, 'camera')
                camera_lags.append(camera_times[name][1] - camera_times[name][2])
            for name in LIDAR_NAMES:
                lidar = lidars[name]
                if lidar['topic'] != lidar_topics[name]:
                    raise ValueError(f'LiDAR topic differs for {name}')
                lidar_times[name] = _timing(lidar, reference_ns, tolerance_ns, 'LiDAR', periods[name])
                lidar_lags.append(lidar_times[name][1] - lidar_times[name][2])
                midpoint_offsets.append(lidar_times[name][0] - reference_ns)
            timings.append((camera_times, lidar_times))
            required_times.update(times[0] for times in (*camera_times.values(), *lidar_times.values()))

        bag = _asset(self.root, manifest['bag'], directory=True)
        rosbag = yaml.safe_load(_asset(bag, 'metadata.yaml').read_text(encoding='utf-8'))['rosbag2_bagfile_information']
        if rosbag['storage_identifier'] != 'mcap' or not rosbag['relative_file_paths']:
            raise ValueError(f'Expected a ROS2 MCAP bag in {bag}')
        imu, velocity, offsets = _read_motion([_asset(bag, item) for item in rosbag['relative_file_paths']])
        pose = _PlanarPose(imu, velocity, refs[0], sorted(required_times))
        self.metadata = dict(
            scene_id=manifest['scene_id'], time_basis='bag_receive_ns',
            clock='shared Unix realtime nanoseconds',
            pose_source='planar dead reckoning: /imu/data_raw gyro Z and /cmd_vel_feedback linear X/Y',
            camera_calibration_verified=bool(preview['camera'].get('verified', False)),
            camera_rectification_cropped=[name for name, (*_, cropped) in camera_calibration.items() if cropped],
            capture_synchronization_verified=False,
            imu_messages=len(imu), velocity_messages=len(velocity),
            camera_pose_time='approximate capture header',
            lidar_pose_time='header plus half observed scan period when receipt is one period later',
            lidar_scan_period_ns=periods, pose_diagnostics=pose.diagnostics,
            timing_diagnostics={**{key: _stats(values) for key, values in offsets.items()},
                                'camera_receive_minus_header_ns': _stats(camera_lags),
                                'lidar_receive_minus_header_ns': _stats(lidar_lags),
                                'lidar_pose_minus_sample_ns': _stats(midpoint_offsets)},
        )
        samples = []
        for row, token, reference_ns, (camera_times, lidar_times) in zip(rows, tokens, refs, timings):
            ego_to_scene = pose.transforms[reference_ns]
            scene_to_ego = np.linalg.inv(ego_to_scene)
            cameras = []
            for name, (stamp, receive, header) in camera_times.items():
                transform, original, distortion, rectified, _ = camera_calibration[name]
                cameras.append(VlaCameraFrame(
                    name, _asset(self.root, row['cameras'][name]['file']), stamp, receive, header, *size,
                    scene_to_ego @ pose.transforms[stamp] @ transform, rectified, original, distortion, model))
            lidars = []
            for name, (stamp, receive, header) in lidar_times.items():
                info = row['lidars'][name]
                lidars.append(VlaLidarFrame(
                    name, _asset(self.root, info['file']), stamp, receive, header,
                    scene_to_ego @ pose.transforms[stamp] @ lidar_calibration[name], info['layout']))
            samples.append(VlaSample(token, reference_ns, ego_to_scene, tuple(cameras), tuple(lidars)))
        self.samples = tuple(samples)
        self._rectification_maps = {}

    def load_camera(self, camera: VlaCameraFrame) -> np.ndarray:
        """Return rectified uint8 RGB pixels matching the frame's pinhole intrinsic."""
        size = camera.width, camera.height
        raw = cv2.imdecode(np.fromfile(camera.path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None or raw.shape[:2] != size[::-1]:
            raise ValueError(f'Invalid image or camera size for {camera.path}')
        if camera.name not in self._rectification_maps:
            self._rectification_maps[camera.name] = cv2.fisheye.initUndistortRectifyMap(
                camera.source_intrinsic, camera.source_distortion, np.eye(3), camera.intrinsic, size, cv2.CV_16SC2)
        map1, map2 = self._rectification_maps[camera.name]
        return cv2.cvtColor(cv2.remap(raw, map1, map2, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

    def load_lidar(self, sample: VlaSample, *, with_slices=False):
        """Return ego-frame XYZI and scan origins, optionally with named row slices."""
        points, origins = [], []
        slices = {}
        offset = 0
        for scan in sample.lidars:
            cloud = _pointcloud(scan)
            transform = scan.lidar_to_ego.astype(np.float32)
            origin = transform[:3, 3]
            cloud[:, :3] = cloud[:, :3] @ transform[:3, :3].T + origin
            points.append(cloud)
            origins.append(np.broadcast_to(origin, (len(cloud), 3)))
            slices[scan.name] = slice(offset, offset + len(cloud))
            offset += len(cloud)
        merged = np.concatenate(points), np.concatenate(origins)
        return (*merged, slices) if with_slices else merged
