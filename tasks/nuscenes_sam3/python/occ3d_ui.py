"""Local standalone web service for raw nuScenes to Occ3D generation."""
from __future__ import annotations

import argparse
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
import secrets
import shlex
import sys

from shared.python.runtime import ROOT, ensure_environment, save_json
from tasks.nuscenes_sam3.python.generator_ui import (
    BOX_DEFAULTS, OCC3D_DEFAULTS, Generator, handler_class, utcnow,
)


from tasks.nuscenes_sam3.python.occ3d_grid import LOWER, MAX_AXIS, MAX_VOXELS, RESOLUTION, UPPER, grid_config


TASK = ROOT / 'tasks/nuscenes_sam3'
PAGE = TASK / 'web/occ3d_generator.html'
PROCESSING_DEFAULTS = {key: OCC3D_DEFAULTS[key] for key in ('occlusion', 'knn', 'refine')}


class Occ3DGenerator(Generator):
    require_planes = False

    def __init__(self, dataset_dir, classes_file, output_root, export_root):
        super().__init__(dataset_dir, classes_file, output_root, occ3d_dataset_root=export_root)
        self.bootstrap['generator_kind'] = 'occ3d'
        self.bootstrap['defaults_grid'] = grid_config()
        self.bootstrap['grid_limits'] = {'axis': MAX_AXIS, 'voxels': MAX_VOXELS}
        self.bootstrap['occ3d_defaults'] = dict(PROCESSING_DEFAULTS)
        self.bootstrap['defaults'] = {**BOX_DEFAULTS, **PROCESSING_DEFAULTS, 'device': 'cuda',
                                      'samples': 0, 'start_index': 0}

    def start(self, raw):
        if not isinstance(raw, dict):
            raise ValueError('配置必须是 JSON 对象')
        # Model paths come from local configuration, not request arguments.
        fields = ('version', 'scenes', 'classes', 'samples', 'start_index', 'device',
                  'box_score_threshold', 'box_backend')
        request = {key: raw[key] for key in fields if key in raw}
        request.setdefault('classes', self.bootstrap['classes'])
        request.setdefault('samples', 0)
        config, frame_count = self.validate_run(request)
        options = {key: raw.get(key, default) for key, default in PROCESSING_DEFAULTS.items()}
        if any(type(options[key]) is not bool for key in ('occlusion', 'knn', 'refine')):
            raise ValueError('遮挡、KNN 和细化选项必须为布尔值')
        if options['refine'] and not options['occlusion']:
            raise ValueError('图像细化需要开启遮挡处理')
        config.update(options)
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
            command = [sys.executable, '-u', '-m', 'tasks.nuscenes_sam3.python.occ3d_pipeline',
                       '--dataset-dir', str(self.dataset_dir), '--version', config['version'],
                       '--scenes', *config['scenes'], '--samples', str(frame_count),
                       '--start-index', str(config['start_index']), '--classes-file', str(classes_file),
                       '--device', config['device'],
                       '--output-dir', str(output), '--work-dir', str(directory / 'work')]
            grid = config['grid']
            command.extend(('--grid-lower', *map(str, grid['lower']), '--grid-upper', *map(str, grid['upper']),
                            '--voxel-size', str(grid['resolution'])))
            for key in BOX_DEFAULTS:
                command.extend(('--' + key.replace('_', '-'), str(config[key])))
            if not config['occlusion']:
                command.append('--no-occlusion')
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
    parser.add_argument('--dataset-dir', type=Path, default=ROOT / 'datasets/nuscenes')
    parser.add_argument('--classes-file', type=Path, default=TASK / 'config/occ3d_classes.txt')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs/occ3d_generator')
    parser.add_argument('--export-root', type=Path, default=ROOT / 'output/occ3d_dataset')
    parser.add_argument('--port', type=int, default=8767)
    args = parser.parse_args(argv)
    ensure_environment()
    generator = Occ3DGenerator(args.dataset_dir, args.classes_file, args.output_root, args.export_root)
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
