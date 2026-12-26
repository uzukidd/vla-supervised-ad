"""Local standalone web service for nuScenes and VLA to Occ3D generation."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
import secrets
import shlex
import sys

from shared.python.runtime import ROOT, ensure_environment, save_json
from tasks.nuscenes_sam3.python.generator_ui import (
    BOX_DEFAULTS, OCC3D_DEFAULTS, Generator, handler_class, installed_versions, utcnow, validated_config,
)
from tasks.flat_ground.python.project_semantics import CAMERAS
from tasks.nuscenes_sam3.python.occ3d_grid import LOWER, MAX_AXIS, MAX_VOXELS, RESOLUTION, UPPER, grid_config
from tasks.nuscenes_sam3.python.occ3d_modules import MODULE_DEFAULTS, VLA_MIN_DEPTH, module_config, validate_min_depth
from tasks.nuscenes_sam3.python.occ3d_package import EXPORT_FORMATS
from tasks.nuscenes_sam3.python.occ3d_kinematics import TRACK_DEFAULTS, tracking_profiles
from tasks.nuscenes_sam3.python.occ3d_sam3_video import DEFAULT_TRACK_CLASSES, road_classes, tracking_classes
from tasks.nuscenes_sam3.python.occ3d_vla_data import scene_index, scenes_for as vla_scenes


TASK = ROOT / 'tasks/nuscenes_sam3'
PAGE = TASK / 'web/occ3d_generator.html'
PROCESSING_DEFAULTS = {key: OCC3D_DEFAULTS[key] for key in ('occlusion', 'knn', 'refine')}


def vla_scene_rows(root):
    for name, directory in vla_scenes(root).items():
        count, reason = 0, ''
        try:
            directory = directory.resolve(strict=True)
            if not directory.is_relative_to(root):
                raise ValueError('场景目录超出数据集根目录')
            _, index = scene_index(directory)
            count = len(index['frames'])
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            reason = str(error)
        yield {'name': name, 'frames': count, 'available': count > 0,
               'reason': reason, 'description': '', 'split': 'vla'}


def discover_datasets(parent, dataset_dir=None, vla_dataset_dir=None):
    """Probe immediate children only. A CLI override replaces discovery for that format."""
    children = sorted(parent.iterdir()) if parent.is_dir() else []
    sources, roots = {}, {}
    for kind, override in (('nuscenes', dataset_dir), ('vla', vla_dataset_dir)):
        candidates = children if override is None else [Path(override)]
        for entry in candidates:
            try:
                root = entry.resolve(strict=True)
                if not root.is_dir() or root in roots.values():
                    continue
                if kind == 'nuscenes':
                    versions = installed_versions(root)
                    if not versions or not all((root / 'samples' / channel).is_dir() for channel in (*CAMERAS, 'LIDAR_TOP')):
                        continue
                else:
                    if not any(row['available'] for row in vla_scene_rows(root)):
                        continue
                    versions = ['vla']
            except (OSError, ValueError, RuntimeError):
                # Broken WSL links and unrelated datasets are not selectable.
                continue
            # Keep legacy settings usable, and distinguish other roots of the same format.
            legacy = 'nuscenes' if kind == 'nuscenes' else 'VLA_bags'
            key = kind if entry.name == legacy or override is not None else f'{kind}:{entry.name}'
            roots[key] = root
            sources[key] = {'id': key, 'label': entry.name, 'versions': versions, 'version': versions[0]}
    if not sources:
        raise FileNotFoundError(f'未找到符合 nuScenes 或 VLA 结构的数据集，请检查 {parent} 下的目录和链接')
    return sources, roots


class Occ3DGenerator(Generator):
    require_planes = False

    def __init__(self, dataset_dir, classes_file, output_root, export_root, vla_dataset_dir=None,
                 *, datasets_dir=ROOT / 'datasets'):
        self.sources, self.dataset_roots = discover_datasets(Path(datasets_dir), dataset_dir, vla_dataset_dir)
        default = 'nuscenes' if 'nuscenes' in self.sources else next(iter(self.sources))
        root = self.dataset_roots[default]
        versions = self.sources[default]['versions']
        super().__init__(root, classes_file, output_root, occ3d_dataset_root=export_root, versions=versions,
                         scenes=list(vla_scene_rows(root)) if versions == ['vla'] else None)
        self.bootstrap['dataset_id'] = default
        self.bootstrap['datasets'] = list(self.sources.values())
        self.bootstrap['generator_kind'] = 'occ3d'
        self.bootstrap['sam3_selected_prompts'] = True
        self.bootstrap['sam3_semantic_tracking'] = True
        self.bootstrap['tracking_defaults'] = TRACK_DEFAULTS
        self.bootstrap['defaults_grid'] = grid_config()
        self.bootstrap['grid_limits'] = {'axis': MAX_AXIS, 'voxels': MAX_VOXELS}
        self.bootstrap['occ3d_defaults'] = {**PROCESSING_DEFAULTS, **MODULE_DEFAULTS}
        self.bootstrap['defaults'] = {**BOX_DEFAULTS, **PROCESSING_DEFAULTS, **MODULE_DEFAULTS, 'device': 'cuda',
                                      'samples': 0, 'start_index': 0, 'vla_side_projection': False,
                                      'road_instances': False, 'road_classes': 'driveable_surface',
                                      'sam3_tracking': False, 'sam3_track_classes': DEFAULT_TRACK_CLASSES,
                                      'min_depth': VLA_MIN_DEPTH}

    def occ3d_exports(self):
        rows = []
        if not self.occ3d_dataset_root.is_dir():
            return rows
        for directory in sorted(self.occ3d_dataset_root.iterdir(), key=lambda path: path.name, reverse=True):
            if not directory.is_dir() or directory.is_symlink() or directory.resolve() != directory:
                continue
            try:
                report_path, annotations_path = directory / 'report.json', directory / 'annotations.json'
                if (report_path.is_symlink() or annotations_path.is_symlink() or
                        not report_path.is_file() or not annotations_path.is_file()):
                    continue
                report = json.loads(report_path.read_text(encoding='utf-8'))
                if not isinstance(report, dict):
                    continue
                kind = report.get('dataset_id')
                # Exports record the format; the corresponding job identifies the exact input root.
                job = self.runs.get(directory.name, {})
                dataset_id = job.get('config', {}).get('dataset_id', kind)
                if (report.get('format') not in EXPORT_FORMATS or EXPORT_FORMATS[report['format']] != kind
                        or dataset_id not in self.dataset_roots or dataset_id.partition(':')[0] != kind
                        or type(report.get('frame_count')) is not int
                        or type(report.get('scene_count')) is not int or report['frame_count'] < 1
                        or report['scene_count'] < 1):
                    continue
                rows.append({'id': directory.name, 'dataset_id': dataset_id,
                             'frames': report['frame_count'], 'scenes': report['scene_count']})
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return rows

    def package_occ3d(self, raw):
        if not isinstance(raw, dict):
            raise ValueError('配置必须是 JSON 对象 / Configuration must be an object')
        source_id = raw.get('source_dataset_id')
        with self.lock:
            self._ensure_idle()
            choices = {row['id']: row for row in self.occ3d_exports()}
            if not isinstance(source_id, str) or source_id not in choices:
                raise ValueError('请选择有效的已导出 Occ3D 数据集 / Select a valid exported Occ3D dataset')
            source = self.occ3d_dataset_root / source_id
            info = choices[source_id]
            scenes = json.loads((source / 'annotations.json').read_text(encoding='utf-8'))['scene_infos']
            media_root = self.dataset_roots[info['dataset_id']]
            return self._schedule_occ3d('package', source_id, source,
                                        {'scenes': list(scenes), 'dataset_id': info['dataset_id']},
                                        info['frames'], ('--media-root', str(media_root)))

    def scenes_for(self, version, *, dataset_id=None):
        if dataset_id is None:
            dataset_id = self.bootstrap['dataset_id']
        if not isinstance(dataset_id, str) or dataset_id not in self.sources or version not in self.sources[dataset_id]['versions']:
            raise ValueError('请选择有效的数据集及版本')
        root = self.dataset_roots[dataset_id]
        if version != 'vla':
            return {'dataset_id': dataset_id, **self._cached_scenes(root, version)}
        return {'dataset_id': dataset_id, 'version': version, 'scenes': list(vla_scene_rows(root))}

    def start(self, raw):
        if not isinstance(raw, dict):
            raise ValueError('配置必须是 JSON 对象')
        # Model paths come from local configuration, not request arguments.
        fields = ('version', 'scenes', 'classes', 'samples', 'start_index', 'device')
        if not raw.get('disable_bevfusion', False):
            fields += ('box_score_threshold', 'box_backend')
        request = {key: raw[key] for key in fields if key in raw}
        request.setdefault('classes', self.bootstrap['classes'])
        request.setdefault('samples', 0)
        dataset_id = raw.get('dataset_id', self.bootstrap['dataset_id'])
        if not isinstance(dataset_id, str) or dataset_id not in self.sources:
            raise ValueError('请选择有效的数据集')
        source = self.sources[dataset_id]
        version = request.setdefault('version', source['version'])
        listing = self.scenes_for(version, dataset_id=dataset_id)
        config, frame_count = validated_config(request, listing['scenes'], require_planes=False, versions=source['versions'])
        module = ('tasks.nuscenes_sam3.python.occ3d_vla_pipeline' if version == 'vla'
                  else 'tasks.nuscenes_sam3.python.occ3d_pipeline')
        config['dataset_id'] = dataset_id
        options = {key: raw.get(key, default) for key, default in PROCESSING_DEFAULTS.items()}
        if any(type(options[key]) is not bool for key in ('occlusion', 'knn', 'refine')):
            raise ValueError('遮挡、KNN 和细化选项必须为布尔值')
        if options['refine'] and not options['occlusion']:
            raise ValueError('图像细化需要开启遮挡处理')
        modules = module_config(raw)
        track = raw.get('sam3_tracking', False)
        if type(track) is not bool:
            raise ValueError('SAM 3 跟踪必须为布尔值')
        if modules['motion_smoothing'] and modules['disable_bevfusion'] and not track:
            raise ValueError('KF/EKF + RTS 需要开启 BEVFusion 或 SAM 3 跟踪')
        roads = raw.get('road_instances', False)
        if type(roads) is not bool:
            raise ValueError('道路表面实例必须为布尔值')
        if track or roads:
            if config['device'] != 'cuda':
                raise ValueError('SAM 3 跨帧跟踪需要 CUDA 设备')
            names = {i: row['name'] for i, row in enumerate(config['classes'], 1)}
        if roads:
            selected = road_classes(raw.get('road_classes', 'driveable_surface'), names)
            modules.update(road_instances=True, road_classes=','.join(selected.values()))
        if track:
            video_classes = tracking_classes(raw.get('sam3_track_classes', DEFAULT_TRACK_CLASSES), names)
            modules.update(sam3_tracking=True, sam3_track_classes=','.join(video_classes.values()))
            modules['sam3_track_profiles'] = tracking_profiles(video_classes, raw.get('sam3_track_profiles', {}))
        side_projection = raw.get('vla_side_projection', False)
        if type(side_projection) is not bool:
            raise ValueError('前后 LiDAR 补投侧相机选项必须为布尔值')
        if version == 'vla':
            modules['vla_side_projection'] = side_projection
            modules['min_depth'] = validate_min_depth(raw.get('min_depth', VLA_MIN_DEPTH))
        elif side_projection:
            raise ValueError('前后 LiDAR 补投侧相机仅适用于 VLA 数据集')
        config.update(options, **modules)
        config['grid'] = grid_config(raw.get('grid_lower', LOWER), raw.get('grid_upper', UPPER),
                                     raw.get('voxel_size', RESOLUTION))

        with self.lock:
            self._ensure_idle()
            identifier = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + secrets.token_hex(2)
            directory = self.output_root / identifier
            directory.mkdir()
            classes_file = directory / 'classes.txt'
            classes = config['classes']
            classes_file.write_text(''.join(f"{row['name']} = {row['prompts']}\n" for row in classes), encoding='utf-8')
            save_json(classes_file.with_suffix('.display_names.json'), {row['name']: row['display_name'] for row in classes})
            save_json(classes_file.with_suffix('.colors.json'), {row['name']: row['color'] for row in classes})
            output = directory / 'output'
            command = [sys.executable, '-u', '-m', module,
                       '--dataset-dir', str(self.dataset_roots[dataset_id]), '--version', config['version'],
                       '--scenes', *config['scenes'], '--samples', str(frame_count),
                       '--start-index', str(config['start_index']), '--classes-file', str(classes_file),
                       '--device', config['device'],
                       '--output-dir', str(output), '--work-dir', str(directory / 'work')]
            grid = config['grid']
            command.extend(('--grid-lower', *map(str, grid['lower']), '--grid-upper', *map(str, grid['upper']),
                            '--voxel-size', str(grid['resolution'])))
            if not modules['disable_bevfusion']:
                for key in BOX_DEFAULTS:
                    command.extend(('--' + key.replace('_', '-'), str(config[key])))
            if not config['occlusion']:
                command.append('--no-occlusion')
            for key, value in modules.items():
                flag = '--' + key.replace('_', '-')
                if key == 'sam3_track_profiles':
                    command.extend((flag, json.dumps(value, separators=(',', ':'))))
                elif type(value) is not bool:
                    command.extend((flag, str(value)))
                elif key == 'dynamic_densification' and not value:
                    command.append('--no-dynamic-densification')
                elif value:
                    command.append(flag)
            if config['knn']:
                command.append('--knn')
            if config['refine']:
                command.append('--refine')
            return self._schedule({
                'id': identifier, 'kind': 'occ3d_preview', 'status': 'starting',
                'directory': str(directory), 'output_dir': str(output), 'created_at': utcnow(),
                'scenes': config['scenes'], 'estimated_frames': frame_count, 'config': config,
                'command': shlex.join(command), 'progress': {'current': 0, 'total': frame_count, 'unit': 'frames'},
                'exit_code': None, 'result_url': None,
            }, command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets-dir', type=Path, default=ROOT / 'datasets', help='自动识别此目录下的 nuScenes 和 VLA 数据集')
    parser.add_argument('--dataset-dir', type=Path, help='指定单个 nuScenes 根目录，替代该类型的自动发现')
    parser.add_argument('--vla-dataset-dir', type=Path, help='指定单个 VLA 根目录，替代该类型的自动发现')
    parser.add_argument('--classes-file', type=Path, default=TASK / 'config/occ3d_classes.txt')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs/occ3d_generator')
    parser.add_argument('--export-root', type=Path, default=ROOT / 'output/occ3d_dataset')
    parser.add_argument('--port', type=int, default=8767)
    args = parser.parse_args(argv)
    ensure_environment()
    generator = Occ3DGenerator(args.dataset_dir, args.classes_file, args.output_root, args.export_root,
                               args.vla_dataset_dir, datasets_dir=args.datasets_dir)
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler_class(generator, page=PAGE, occ3d_only=True)) as server:
        print(f'Occ3D 生成器: http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            for run in generator.runs.values():
                if run['status'] in ('running', 'stopping'):
                    generator.stop(run['id'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
