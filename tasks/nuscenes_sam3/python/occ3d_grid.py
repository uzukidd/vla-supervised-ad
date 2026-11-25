"""Grid geometry shared by the Occ3D service and command-line entry points."""
import math


LOWER = (-40., -40., -1.)
UPPER = (40., 40., 5.4)
RESOLUTION = .4
MAX_AXIS = 2048
MAX_VOXELS = 8_000_000
VLA_GRID_FRAME = 'vla_sample_ego'


def grid_config(lower=LOWER, upper=UPPER, resolution=RESOLUTION):
    def finite_number(value):
        if type(value) not in (int, float):
            raise ValueError('网格参数必须是有限数值 / Grid values must be finite numbers')
        try:
            value = float(value)
        except OverflowError:
            raise ValueError('网格参数必须是有限数值 / Grid values must be finite numbers') from None
        if not math.isfinite(value):
            raise ValueError('网格参数必须是有限数值 / Grid values must be finite numbers')
        return value

    if any(not isinstance(bound, (tuple, list)) or len(bound) != 3 for bound in (lower, upper)):
        raise ValueError('上下界必须包含 X、Y、Z 三个值 / Bounds must each contain three XYZ values')
    lower = [finite_number(x) for x in lower]
    upper = [finite_number(x) for x in upper]
    resolution = finite_number(resolution)
    if resolution <= 0:
        raise ValueError('体素边长必须大于 0 / Voxel size must be positive')
    shape = []
    for axis, lo, hi in zip('XYZ', lower, upper):
        cells = (hi - lo) / resolution
        if not math.isfinite(cells) or cells > MAX_AXIS + 1e-8:
            raise ValueError(f'{axis} 轴最多 {MAX_AXIS} 个体素 / Too many voxels on {axis}')
        rounded = round(cells)
        if rounded < 1 or abs(cells - rounded) > 1e-8:
            raise ValueError(f'{axis} 轴长度必须是体素边长的正整数倍 / {axis} extent must be a positive multiple of voxel size')
        shape.append(rounded)
    if math.prod(shape) > MAX_VOXELS:
        raise ValueError(f'每帧最多 {MAX_VOXELS:,} 个体素 / Grid exceeds the per-frame voxel limit')
    return {'shape': shape, 'lower': lower, 'upper': upper, 'resolution': resolution,
            'axis_order': ['X', 'Y', 'Z'], 'frame': 'LIDAR_TOP_keyframe_ego_full_pose'}


def add_grid_args(parser):
    parser.add_argument('--grid-lower', type=float, nargs=3, metavar=('X', 'Y', 'Z'), default=LOWER)
    parser.add_argument('--grid-upper', type=float, nargs=3, metavar=('X', 'Y', 'Z'), default=UPPER)
    parser.add_argument('--voxel-size', type=float, default=RESOLUTION, help='Isotropic voxel side length in meters')
