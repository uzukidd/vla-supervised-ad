#!/usr/bin/env python
"""Local nuScenes generator UI: configuration, scene selection and managed inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from math import isfinite
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
from time import monotonic
from urllib.parse import urlsplit,unquote,parse_qs
from collections import defaultdict
from zipfile import BadZipFile, ZipFile

from shared.python.runtime import ROOT,ensure_environment,save_json
from shared.python.sam3 import parse_class_file
from tasks.flat_ground.python.project_semantics import CameraFrames
from tasks.nuscenes_sam3.python.semantic_schema import ZH,palette_for,normalize_colors
from tasks.nuscenes_sam3.python.instance_filter import validate_filter
from tasks.nuscenes_sam3.python.temporal_semantics import validate_temporal


def utcnow():return datetime.now(timezone.utc).isoformat()


def elapsed_seconds(run):
    start = run.get('_started_monotonic')
    if start is not None and run['status'] in ('starting', 'running', 'stopping'):
        return round(max(0.0, monotonic() - start), 3)
    recorded = run.get('elapsed_seconds')
    if type(recorded) in (float, int) and 0 <= recorded < float('inf'):
        return recorded
    try:
        created, finished = (datetime.fromisoformat(run[key]) for key in ('created_at', 'finished_at'))
        return round(max(0.0, (finished - created).total_seconds()), 3)
    except (KeyError, TypeError, ValueError):
        return None


DATASET_VERSIONS=('v1.0-mini','v1.0-trainval')
LABEL_SOURCES=('occupancy_flat_fused','elevation_fill_flat_fused')
OCC3D_DEFAULTS={'static_scope':'all_static','occlusion':True,'knn':False,'refine':False}
OCC3D_MODULE='tasks.nuscenes_sam3.python.occ3d_generator'
OCC3D_RESULTS={'occ3d_preview':'index.html','occ3d_export':'report.json','occ3d_package':'package.zip'}
SCENE_NAME=re.compile(r'scene-[A-Za-z0-9_-]+')
JOB_ID=re.compile(r'[A-Za-z0-9_-]+')
BOX_DEFAULTS={'box_model_root':'/mnt/d/Workplace/bevfusion_pytorch',
              'box_checkpoint':'/mnt/d/Workplace/bevfusion_pytorch/data/checkpoints/bevfusion-det.pth',
              'box_config':'/mnt/d/Workplace/bevfusion_pytorch/config/convfuser.yaml',
              'box_score_threshold':.3,'box_backend':'auto'}
BOX_BACKENDS=('auto','reference','cuda','compatible')
REQUIRED_TABLES=('scene','sample','sample_data','sensor','calibrated_sensor','ego_pose')


def installed_versions(root):
    root=Path(root)
    return [version for version in DATASET_VERSIONS if all((root/version/f'{table}.json').is_file() for table in REQUIRED_TABLES)]


def dataset_scenes(dataset_dir,version='v1.0-mini'):
    if version not in DATASET_VERSIONS:raise ValueError('不支持的数据版本 / Unsupported dataset version')
    dataset=CameraFrames(dataset_dir,version=version)
    train={row['scene_name'] for row in dataset.frames('mini_train')} if version=='v1.0-mini' else set()
    lidars={}
    for record in dataset.tables['sample_data'].values():
        calibration=dataset.tables['calibrated_sensor'][record['calibrated_sensor_token']]
        if record['is_key_frame'] and dataset.tables['sensor'][calibration['sensor_token']]['channel']=='LIDAR_TOP':
            lidars[record['sample_token']]=record
    samples_by_scene=defaultdict(list)
    for sample in dataset.tables['sample'].values():samples_by_scene[sample['scene_token']].append(sample)
    # Enumerate each media channel once. This avoids thousands of slow per-file
    # metadata calls through a Windows-mounted dataset during trainval discovery.
    filenames={}
    def exists(filename):
        relative=Path(filename);parent=relative.parent
        if parent not in filenames:
            directory=dataset.root/parent
            filenames[parent]={entry.name for entry in os.scandir(directory) if entry.is_file()} if directory.is_dir() else set()
        return relative.name in filenames[parent]
    scenes=[]
    for scene in sorted(dataset.tables['scene'].values(),key=lambda row:row['name']):
        samples=samples_by_scene[scene['token']]
        available=bool(samples);reason='' if samples else '没有关键帧 / No keyframes'
        for sample in samples:
            channels=dataset.channels.get(sample['token'],{})
            if len(channels)!=6 or any(not exists(record['filename']) for record in channels.values()):
                available=False;reason='缺少相机关键帧或图像 / Missing camera keyframes';break
            lidar=lidars.get(sample['token'])
            if lidar is None or not exists(lidar['filename']):
                available=False;reason='缺少LiDAR关键帧 / Missing LiDAR keyframes';break
        scenes.append({'name':scene['name'],'description':scene.get('description',''),'frames':len(samples),
                       'split':('mini_train' if scene['name'] in train else 'mini_val') if version=='v1.0-mini' else 'trainval',
                       'available':available,'reason':reason})
    return scenes


def initial_config(dataset_dir,classes_file,version='v1.0-mini',*,scenes=None):
    if scenes is None:scenes=dataset_scenes(dataset_dir,version)
    return {'version':version,'classes':[{'name':name,'display_name':ZH.get(name,name),'prompts':' | '.join(prompts),'plane':name in ('sidewalk','road')} for name,prompts in parse_class_file(classes_file)],
            'scenes':scenes,'defaults':{**BOX_DEFAULTS,'samples':1,'start_index':0,'map_resolution':.2,'bev_resolution':.2,'bev_roi_size':100.,'max_edge':6.,'compute_polygon':False,'compute_grid_projection':False,'grid_projection_samples':3,'grid_projection_max_distance':80.,'compute_elevation_fill':False,'elevation_fill_radius':2,'elevation_fill_max_distance':80.,'occupancy_resolution':.5,'device':'cuda','point_filter':validate_filter(None),'temporal_relabel':validate_temporal(None)}}


def validated_classes(rows, *, require_planes=True):
    if not isinstance(rows,list) or not 1<=len(rows)<=254:raise ValueError('请设置1至254个类别')
    normalized=[];seen=set()
    for row in rows:
        if not isinstance(row,dict):raise ValueError('类别格式不正确')
        name=str(row.get('name','')).strip();prompts=str(row.get('prompts','')).strip()
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]{0,63}',name) or name.lower() in ('unassigned','unlabeled','ignore'):
            raise ValueError('类别名请使用英文字母开头的字母/数字/下划线，不能使用保留类别名')
        if name.casefold() in seen:raise ValueError(f'类别名重复：{name}')
        parts=[part.strip() for part in prompts.split('|')]
        if not all(parts) or len(prompts)>4000 or any(c in prompts for c in ('\n','\r','#','=')):
            raise ValueError(f'{name} 的提示词不能为空，多个提示词用 | 分隔，不能包含换行/#/=')
        if require_planes and not isinstance(row.get('plane',False),bool):raise ValueError('平面选择必须是勾选值')
        display_name=row.get('display_name',ZH.get(name,name))
        if not isinstance(display_name,str):raise ValueError(f'{name} 的显示名必须是文本')
        display_name=display_name.strip() or ZH.get(name,name)
        if len(display_name)>128 or any(ord(char)<32 for char in display_name):
            raise ValueError(f'{name} 的显示名不能超过128个字符或包含控制字符')
        default_rgb=palette_for({len(normalized)+1:name})[len(normalized)+1]
        default_color='#'+''.join(f'{int(value):02x}' for value in default_rgb)
        color=normalize_colors({name:row.get('color',default_color)})[name]
        validated={'name':name,'display_name':display_name,'color':color,'prompts':' | '.join(dict.fromkeys(parts))}
        if require_planes:validated['plane']=row.get('plane',False)
        normalized.append(validated)
        seen.add(name.casefold())
    if require_planes and not any(row['plane'] for row in normalized):raise ValueError('请至少勾选一个生成平面的类别')
    return normalized


def validated_config(raw,available,*,require_planes=True,versions=DATASET_VERSIONS):
    if not isinstance(raw,dict):raise ValueError('配置应为JSON对象')
    normalized=validated_classes(raw.get('classes'),require_planes=require_planes)
    scenes=raw.get('scenes')
    options={row['name']:row for row in available}
    if not isinstance(scenes,list) or not scenes or len(set(scenes))!=len(scenes):raise ValueError('请勾选至少一个场景，且不要重复')
    if any(not isinstance(name,str) or name not in options or not options[name]['available'] for name in scenes):raise ValueError('所选场景不存在或数据不完整')
    def integer(name,default,minimum):
        value=raw.get(name,default)
        if isinstance(value,bool) or not isinstance(value,int) or value<minimum:raise ValueError(f'{name} 必须是大于等于{minimum}的整数')
        return value
    count=integer('samples',1,0);start=integer('start_index',0,0)
    total=sum(options[name]['frames'] for name in scenes)
    if start>=total:raise ValueError('起始帧超出了所选场景总帧数')
    version=raw.get('version','v1.0-mini')
    if version not in versions:raise ValueError('不支持的数据版本 / Unsupported dataset version')
    config={'version':version,'classes':normalized,'scenes':sorted(scenes),'samples':count,'start_index':start}
    for name,default,positive in (('map_resolution',.2,True),('bev_resolution',.2,True),('bev_roi_size',100.,True),('max_edge',6.,True),('occupancy_resolution',.5,True)):
        value=raw.get(name,default)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not -1e8<float(value)<1e8 or positive and value<=0:raise ValueError(f'{name} 数值无效')
        config[name]=float(value)
    cells=config['bev_roi_size']/config['bev_resolution']
    if abs(cells-round(cells))>1e-8 or cells*cells>16000000:
        raise ValueError('平面范围 / 分辨率必须为整数，且不能超过1600万格')
    if config['map_resolution']<.02:raise ValueError('地图分辨率最小0.02米/格')
    config['compute_polygon']=raw.get('compute_polygon',False)
    if not isinstance(config['compute_polygon'],bool):raise ValueError('多边形计算必须是勾选值')
    config['compute_grid_projection']=raw.get('compute_grid_projection',False)
    if not isinstance(config['compute_grid_projection'],bool):raise ValueError('栅格投影计算必须是勾选值')
    config['grid_projection_samples']=integer('grid_projection_samples',3,1)
    if config['grid_projection_samples']>8:raise ValueError('每轴采样数须为1至8的整数')
    distance=raw.get('grid_projection_max_distance',80.)
    if isinstance(distance,bool) or not isinstance(distance,(int,float)) or not 0<float(distance)<1e8:
        raise ValueError('栅格投影最大距离必须是有限正数')
    config['grid_projection_max_distance']=float(distance)
    config['compute_elevation_fill']=raw.get('compute_elevation_fill',False)
    if not isinstance(config['compute_elevation_fill'],bool):raise ValueError('高程邻域填充必须是勾选值')
    radius=integer('elevation_fill_radius',2,1)
    if radius>64:raise ValueError('高程填充邻居半径须为1至64格的整数')
    config['elevation_fill_radius']=radius
    fill_distance=raw.get('elevation_fill_max_distance',80.)
    if isinstance(fill_distance,bool) or not isinstance(fill_distance,(int,float)):
        raise ValueError('高程填充最大投影距离必须是有限正数')
    try:fill_distance=float(fill_distance)
    except OverflowError:raise ValueError('高程填充最大投影距离必须是有限正数') from None
    if not isfinite(fill_distance) or fill_distance<=0:raise ValueError('高程填充最大投影距离必须是有限正数')
    config['elevation_fill_max_distance']=fill_distance
    config['device']=raw.get('device','cuda')
    if config['device'] not in ('cuda','cpu'):raise ValueError('device只能为cuda或cpu')
    for name in ('box_model_root','box_checkpoint','box_config'):
        value=raw.get(name,BOX_DEFAULTS[name])
        if not isinstance(value,str) or not value.strip() or any(ord(char)<32 or 127<=ord(char)<=159 for char in value):
            raise ValueError(f'{name} 必须是非空路径文本且不能包含控制字符 / Must be a nonempty path without control characters')
        config[name]=value.strip()
    score=raw.get('box_score_threshold',BOX_DEFAULTS['box_score_threshold'])
    if isinstance(score,bool) or not isinstance(score,(int,float)):
        raise ValueError('box_score_threshold 必须是0至1的有限数值 / Must be a finite number from 0 to 1')
    try:score=float(score)
    except OverflowError:raise ValueError('box_score_threshold 必须是0至1的有限数值 / Must be a finite number from 0 to 1') from None
    if not isfinite(score) or not 0<=score<=1:
        raise ValueError('box_score_threshold 必须是0至1的有限数值 / Must be a finite number from 0 to 1')
    config['box_score_threshold']=score
    config['box_backend']=raw.get('box_backend',BOX_DEFAULTS['box_backend'])
    if config['box_backend'] not in BOX_BACKENDS:
        raise ValueError('box_backend 必须为 auto/reference/cuda/compatible / Unsupported detector backend')
    config['point_filter']=validate_filter(raw.get('point_filter'))
    config['temporal_relabel']=validate_temporal(raw.get('temporal_relabel'))
    estimate=total-start if count==0 else min(count,total-start)
    return config,estimate


def command_for(config,dataset_dir,classes_file,output):
    point_filter=validate_filter(config.get('point_filter'))
    filter_args=[argument for key in ('sor_k','sor_std','dbscan_eps','dbscan_min_samples','cluster_policy','min_cluster_size','cluster_ratio')
                 for argument in ('--'+key.replace('_','-'),str(point_filter[key]))]
    polygon_args=['--compute-polygon'] if config.get('compute_polygon',False) else []
    projection_args=(['--compute-grid-projection','--grid-projection-samples',str(config.get('grid_projection_samples',3)),
                      '--grid-projection-max-distance',str(config.get('grid_projection_max_distance',80.))]
                     if config.get('compute_grid_projection',False) else [])
    elevation_fill_args=(['--compute-elevation-fill','--elevation-fill-radius',str(config.get('elevation_fill_radius',2)),
                          '--elevation-fill-max-distance',str(config.get('elevation_fill_max_distance',80.))]
                         if config.get('compute_elevation_fill',False) else [])
    temporal=validate_temporal(config.get('temporal_relabel'))
    temporal_args=(['--temporal-relabel',*[argument for key in ('max_time_gap','depth_tolerance','depth_relative','pixel_radius','min_votes')
                    for argument in ('--temporal-'+key.replace('_','-'),str(temporal[key]))]] if temporal['enabled'] else [])
    box_args=[argument for key in BOX_DEFAULTS for argument in ('--'+key.replace('_','-'),str(config.get(key,BOX_DEFAULTS[key])))]
    return [sys.executable,'-u','-m','tasks.nuscenes_sam3.python.scene_export',
            '--dataset-dir',str(dataset_dir),'--version',config.get('version','v1.0-mini'),'--classes-file',str(classes_file),'--split','all',
            '--scenes',*config['scenes'],'--samples',str(config['samples']),'--start-index',str(config['start_index']),
            '--plane-classes',*[row['name'] for row in config['classes'] if row['plane']],
            '--map-resolution',str(config['map_resolution']),'--bev-resolution',str(config['bev_resolution']),
            '--bev-roi-size',str(config['bev_roi_size']),'--max-edge',str(config['max_edge']),'--occupancy-resolution',str(config['occupancy_resolution']),
            '--device',config['device'],'--output-dir',str(output),
            '--point-filter',point_filter['algorithm'],*filter_args,*polygon_args,*projection_args,*elevation_fill_args,*temporal_args,*box_args]


class Generator:
    require_planes = True

    def __init__(self,dataset_dir,classes_file,output_root,bev_dataset_root=None,occ3d_dataset_root=None,
                 *,versions=None,scenes=None):
        self.dataset_dir=Path(dataset_dir).resolve();self.classes_file=Path(classes_file).resolve()
        self.bev_dataset_root=Path(bev_dataset_root if bev_dataset_root is not None else ROOT/'output/bev_dataset').resolve()
        self.occ3d_dataset_root=Path(occ3d_dataset_root if occ3d_dataset_root is not None else ROOT/'output/occ3d_dataset').resolve()
        if versions is None:versions=installed_versions(self.dataset_dir)
        if not versions:raise FileNotFoundError(f'没有可用的nuScenes元数据版本 / No supported nuScenes metadata under {self.dataset_dir}')
        bootstrap_version='v1.0-mini' if 'v1.0-mini' in versions else versions[0]
        self.output_root=Path(output_root).resolve();self.bootstrap=dict(initial_config(self.dataset_dir,self.classes_file,bootstrap_version,scenes=scenes))
        self.bootstrap['versions']=versions
        self.bootstrap['classes']=validated_classes(self.bootstrap['classes'],require_planes=self.require_planes)
        self.bootstrap['bev_dataset_root']=str(self.bev_dataset_root)
        self.bootstrap['occ3d_dataset_root']=str(self.occ3d_dataset_root)
        self.bootstrap['occ3d_defaults']=dict(OCC3D_DEFAULTS)
        self.bootstrap['capabilities']={'class_persistence':True,'class_display_names':True,'class_colors':True,'grid_projection':True,'bev_dataset_export':True,'temporal_relabel':True,'occ3d_preview':True,'occ3d_dataset_export':True}
        self.token=secrets.token_urlsafe(32);self.runs={};self.lock=threading.RLock()
        self.scene_lock=threading.RLock()
        self.scene_cache={(self.dataset_dir,bootstrap_version):self.bootstrap['scenes']}
        self.output_root.mkdir(parents=True,exist_ok=True)
        self.classes_path=self.output_root/'semantic_classes.json'
        self.bootstrap['classes_path']=str(self.classes_path)
        if self.classes_path.is_file():
            try:self.bootstrap['classes']=validated_classes(json.loads(self.classes_path.read_text(encoding='utf-8'))['classes'],require_planes=self.require_planes)
            except (ValueError,KeyError,TypeError,OSError) as error:
                self.bootstrap['classes_error']=f'本地类别读取失败 / Cannot load saved classes: {error}'
        for path in self.output_root.glob('*/job.json'):
            try:
                run=json.loads(path.read_text());identifier=run['id']
                if isinstance(identifier,str) and JOB_ID.fullmatch(identifier):
                    run['directory']=str(path.parent.resolve())
                    if run.get('status') in ('running','stopping','starting'):run['status']='interrupted'
                    self.runs[identifier]=run
            except (ValueError,KeyError,OSError):continue

    def scenes_for(self,version):
        if version not in self.bootstrap['versions']:raise ValueError('所选数据版本未安装或元数据不完整 / Dataset version is not installed')
        return self._cached_scenes(self.dataset_dir,version)

    def _cached_scenes(self,root,version):
        key=(root,version)
        with self.scene_lock:
            if key not in self.scene_cache:self.scene_cache[key]=dataset_scenes(root,version)
            return {'version':version,'scenes':self.scene_cache[key]}

    def validate_run(self,raw):
        if not isinstance(raw,dict):raise ValueError('配置应为JSON对象')
        version=raw.get('version',self.bootstrap.get('version','v1.0-mini'))
        return validated_config({**raw,'version':version},self.scenes_for(version)['scenes'],require_planes=self.require_planes)

    def save_classes(self,raw):
        if not isinstance(raw,dict):raise ValueError('配置应为JSON对象')
        classes=validated_classes(raw.get('classes'),require_planes=self.require_planes)
        with self.lock:
            temporary=self.classes_path.with_suffix('.json.tmp')
            save_json(temporary,{'classes':classes})
            os.replace(temporary,self.classes_path)
            self.bootstrap['classes']=classes
            self.bootstrap.pop('classes_error',None)
        return {'classes':classes,'classes_path':str(self.classes_path)}

    def snapshot(self,run):
        data={key:value for key,value in run.items() if not key.startswith('_')}
        data['elapsed_seconds']=elapsed_seconds(run)
        log=Path(run['directory'])/'run.log'
        if log.is_file():
            with log.open('rb') as stream:
                stream.seek(0,2);end=stream.tell();stream.seek(max(0,end-48000));data['log_tail']=stream.read().decode('utf-8',errors='replace')
        else:data['log_tail']=''
        return data

    def list_runs(self):
        with self.lock:return [self.snapshot(run) for run in sorted(self.runs.values(),key=lambda row:row['created_at'],reverse=True)]

    def preview(self,raw):
        config,estimated=self.validate_run(raw)
        command=command_for(config,self.dataset_dir,Path('<本次类别配置.txt>'),Path('<自动创建的新输出目录>'))
        return {'command':shlex.join(command),'estimated_frames':estimated,'total_images':estimated*6,
                'selected_scenes':config['scenes'],'config':config}

    def persist(self,run):save_json(Path(run['directory'])/'job.json',{key:value for key,value in run.items() if not key.startswith('_')})

    def _ensure_idle(self):
        if any(row['status'] in ('starting','running','stopping') for row in self.runs.values()):raise ValueError('已有任务运行中，请等待完成或停止后再生成')

    def _schedule(self,run,command):
        run['_started_monotonic']=monotonic()
        self.runs[run['id']]=run;self.persist(run)
        worker=threading.Thread(target=self._worker,args=(run,command),daemon=True);run['_thread']=worker;worker.start()
        return self.snapshot(run)

    def start(self,raw):
        config,estimate=self.validate_run(raw)
        with self.lock:
            self._ensure_idle()
            identifier=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+secrets.token_hex(2)
            directory=self.output_root/identifier;directory.mkdir()
            classes=directory/'classes.txt';classes.write_text('\n'.join(f"{row['name']} = {row['prompts']}" for row in config['classes'])+'\n',encoding='utf-8')
            save_json(classes.with_suffix('.display_names.json'),{row['name']:row['display_name'] for row in config['classes']})
            save_json(classes.with_suffix('.colors.json'),{row['name']:row['color'] for row in config['classes']})
            save_json(directory/'ui_config.json',config)
            output=directory/'output';command=command_for(config,self.dataset_dir,classes,output)
            run={'id':identifier,'directory':str(directory),'output_dir':str(output),'created_at':utcnow(),
                 'status':'starting','scenes':config['scenes'],'config':config,'command':shlex.join(command),
                 'progress':{'current':0,'total':estimate*6,'unit':'camera_images'},'estimated_frames':estimate,
                 'result_url':None,'exit_code':None}
            return self._schedule(run,command)

    def _completed_generation(self,identifier):
        if not isinstance(identifier,str) or identifier not in self.runs:
            raise ValueError('未知的源生成任务 / Unknown source generation')
        source=self.runs[identifier]
        if source.get('status')!='completed' or source.get('kind') not in (None,'generation'):
            raise ValueError('源任务必须是已完成的生成任务 / Source must be a completed generation')
        config=source.get('config',{})
        if not isinstance(config,dict):raise ValueError('源任务配置无效 / Invalid source configuration')
        return source,config.get('version') or source.get('version') or 'v1.0-mini'

    def _export_source(self,identifier):
        source,version=self._completed_generation(identifier)
        output_dir=source.get('output_dir')
        if not isinstance(output_dir,str):raise ValueError('源输出目录无效 / Invalid source output directory')
        scene_root=Path(output_dir).resolve()/'scenes'
        if scene_root.is_symlink():raise ValueError('源场景目录无效 / Invalid source scenes directory')
        return source,version,scene_root

    def _saved_output(self,run,export=False):
        """Only authorize the artifact directory assigned to this recorded job."""
        identifier=run.get('id')
        if not isinstance(identifier,str) or not JOB_ID.fullmatch(identifier):
            raise ValueError('无效的任务 ID / Invalid job ID')
        directory=self.output_root/identifier
        expected=self.occ3d_dataset_root/identifier if export else directory/'output'
        stored=run.get('output_dir')
        try:
            if (run.get('directory')!=str(directory) or not isinstance(stored,str) or Path(stored)!=expected or
                    directory.resolve()!=directory or expected.resolve()!=expected or not expected.is_dir()):
                raise ValueError('任务输出目录无效 / Invalid saved job output directory')
        except (OSError,RuntimeError) as error:
            raise ValueError('任务输出目录无效 / Invalid saved job output directory') from error
        return expected

    @staticmethod
    def _saved_scene_manifest(scene_root,name):
        directory=scene_root/name
        path=directory/'manifest.json'
        if directory.is_symlink() or path.is_symlink() or not path.is_file() or path.resolve()!=path:
            raise ValueError(f'源场景清单缺失 / Missing source scene manifest: {name}')
        try:
            manifest=json.loads(path.read_text(encoding='utf-8'))
        except (ValueError,OSError) as error:
            raise ValueError(f'源场景清单无效 / Invalid source scene manifest: {name}') from error
        if (not isinstance(manifest,dict) or manifest.get('scene')!=name or
                not isinstance(manifest.get('frames'),list) or not manifest['frames']):
            raise ValueError(f'源场景不完整 / Incomplete source scene: {name}')
        return manifest

    @staticmethod
    def _saved_scene_names(source,scene_root):
        requested=source.get('scenes',[])
        names={name for name in requested if isinstance(name,str) and SCENE_NAME.fullmatch(name)} if isinstance(requested,list) else set()
        if scene_root.is_dir():
            names.update(path.name for path in scene_root.iterdir() if SCENE_NAME.fullmatch(path.name) and path.is_dir())
        return sorted(names)

    @staticmethod
    def _export_scene(scene_root,name,label_source='occupancy_flat_fused'):
        row={'name':name,'frames':0,'dataset_frames':None,'complete_scene':None,'available':False,'reason':''}
        try:
            if label_source not in LABEL_SOURCES:raise ValueError('标签来源无效 / Invalid label source')
            directory=scene_root/name
            manifest=Generator._saved_scene_manifest(scene_root,name)
            row['frames']=len(manifest['frames'])
            metadata=manifest.get('metadata',{})
            if not isinstance(metadata,dict):raise ValueError(f'源场景元数据无效 / Invalid source scene metadata: {name}')
            total=metadata.get('dataset_scene_frames')
            complete=metadata.get('complete_scene')
            if (total is not None and (isinstance(total,bool) or not isinstance(total,int) or total<row['frames']) or
                    complete is not None and not isinstance(complete,bool)):
                raise ValueError(f'源场景元数据无效 / Invalid source scene metadata: {name}')
            row['dataset_frames']=total
            row['complete_scene']=complete if complete is not None else row['frames']==total if total is not None else None
            occupancy=manifest.get('occupancy_flat',{})
            if not isinstance(occupancy,dict):raise ValueError(f'源平面占用信息无效 / Invalid source occupancy: {name}')
            artifacts={}
            for key,default in (('metadata_file','occupancy_flat.json'),('npz','occupancy_flat.npz')):
                filename=occupancy.get(key,default)
                if not isinstance(filename,str):raise ValueError(f'源平面占用路径无效 / Invalid source occupancy path: {name}')
                artifact=directory/filename
                if artifact.is_symlink() or not artifact.resolve().is_relative_to(directory.resolve()) or not artifact.is_file():
                    raise ValueError(f'源平面占用文件缺失 / Missing source occupancy file: {name}')
                artifacts[key]=artifact
            try:
                flat=json.loads(artifacts['metadata_file'].read_text(encoding='utf-8'))
                if not isinstance(flat,dict):raise ValueError('Metadata must be an object')
            except (ValueError,OSError) as error:raise ValueError(f'源平面占用元数据无效 / Invalid source occupancy metadata: {name}') from error
            try:
                with ZipFile(artifacts['npz']) as archive:
                    if not {'fused_indices.npy','fused_class_ids.npy','fused_point_counts.npy'}<=set(archive.namelist()):
                        raise ValueError(f'源场景缺少全帧融合占用 / Missing fused scene occupancy: {name}')
            except (BadZipFile,OSError) as error:raise ValueError(f'源平面占用文件无效 / Invalid source occupancy archive: {name}') from error
            if label_source=='elevation_fill_flat_fused':
                map_dir=directory/'bev_map';aligned=map_dir/'elevation_fill_aligned_fused.npz'
                if (map_dir.is_symlink() or aligned.is_symlink() or
                        not aligned.resolve().is_relative_to(directory.resolve()) or not aligned.is_file()):
                    raise ValueError(f'缺少补洞后融合输出，请在源生成任务启用高程补洞 / Missing post-fill fused output; enable elevation filling in source generation: {name}')
                try:
                    with ZipFile(aligned) as archive:
                        required={'indices.npy','class_ids.npy','observation_count.npy','inferred_mask.npy','resolution.npy','origin.npy'}
                        if not required<=set(archive.namelist()):
                            raise ValueError(f'补洞后融合输出缺少稀疏数组 / Post-fill fused output is missing sparse arrays: {name}')
                except (BadZipFile,OSError) as error:
                    raise ValueError(f'补洞后融合输出无效 / Invalid post-fill fused archive: {name}') from error
            row['available']=True
        except (ValueError,OSError) as error:row['reason']=str(error)
        return row

    def exportable_scenes(self,identifier,label_source='occupancy_flat_fused'):
        if label_source not in LABEL_SOURCES:raise ValueError('标签来源无效 / Invalid label source')
        with self.lock:
            source,version,scene_root=self._export_source(identifier)
            names=self._saved_scene_names(source,scene_root)
            return {'source_run_id':identifier,'version':version,'label_source':label_source,
                    'scenes':[self._export_scene(scene_root,name,label_source) for name in names],
                    'output_root':str(self.bev_dataset_root)}

    def export_dataset(self,raw):
        if not isinstance(raw,dict):raise ValueError('配置应为JSON对象 / Configuration must be an object')
        with self.lock:
            self._ensure_idle()
            source_id=raw.get('source_run_id')
            source,source_version,scene_root=self._export_source(source_id)
            version=raw.get('version',source_version)
            if version not in self.bootstrap['versions'] or version!=source_version:
                raise ValueError('数据版本必须与源生成任务一致 / Dataset version must match the source generation')
            scenes=raw.get('scenes')
            if (not isinstance(scenes,list) or not scenes or
                    any(not isinstance(name,str) or not re.fullmatch(r'scene-[A-Za-z0-9_-]+',name) for name in scenes) or
                    len(set(scenes))!=len(scenes)):
                raise ValueError('请勾选有效且不重复的源场景 / Select nonempty unique source scenes')
            label_source=raw.get('label_source','occupancy_flat_fused')
            if label_source not in LABEL_SOURCES:raise ValueError('标签来源无效 / Invalid label source')
            config={'version':version,'scenes':sorted(scenes),'label_source':label_source}
            for name,default in (('bev_resolution',.2),('bev_roi_size',100.)):
                value=raw.get(name,default)
                if isinstance(value,bool) or not isinstance(value,(int,float)) or not 0<value<1e8:
                    raise ValueError(f'{name} 必须是有限正数 / Must be a finite positive number')
                config[name]=float(value)
            cells=config['bev_roi_size']/config['bev_resolution']
            if not 1<=cells<=4000 or abs(cells-round(cells))>1e-8:
                raise ValueError('平面范围 / 分辨率必须为整数，且不能超过1600万格 / Grid must have an integer side and at most 16 million cells')
            estimate=0
            for name in config['scenes']:
                scene=self._export_scene(scene_root,name,label_source)
                if not scene['available']:raise ValueError(scene['reason'])
                estimate+=scene['frames']
            identifier=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+secrets.token_hex(2)
            directory=self.output_root/identifier;directory.mkdir()
            output=self.bev_dataset_root/identifier
            command=[sys.executable,'-u','-m','tasks.nuscenes_sam3.python.bev_dataset',
                     '--input-dir',str(scene_root),'--output-dir',str(output),'--dataset-dir',str(self.dataset_dir),
                     '--version',version,'--label-source',label_source,'--scenes',*config['scenes'],
                     '--resolution',str(config['bev_resolution']),'--roi-size',str(config['bev_roi_size'])]
            run={'id':identifier,'kind':'bev_dataset','source_run_id':source_id,'directory':str(directory),
                 'output_dir':str(output),'created_at':utcnow(),'status':'starting','scenes':config['scenes'],
                 'config':config,'command':shlex.join(command),'progress':{'current':0,'total':estimate,'unit':'frames'},
                 'estimated_frames':estimate,'result_url':None,'exit_code':None}
            return self._schedule(run,command)

    def occ3d_scenes(self,identifier):
        with self.lock:
            source,version=self._completed_generation(identifier)
            if version not in self.bootstrap['versions']:
                raise ValueError('源任务数据版本未安装 / Source dataset version is not installed')
            scene_root=self._saved_output(source)/'scenes'
            if not scene_root.is_dir() or scene_root.resolve()!=scene_root:
                raise ValueError('源场景目录无效 / Invalid saved scenes directory')
            scenes=[]
            for name in self._saved_scene_names(source,scene_root):
                try:
                    manifest=self._saved_scene_manifest(scene_root,name)
                    scenes.append({'name':name,'frames':len(manifest['frames']),'available':True,'reason':''})
                except (ValueError,OSError,RuntimeError) as error:
                    scenes.append({'name':name,'frames':0,'available':False,'reason':str(error)})
            return {'source_run_id':identifier,'version':version,'scenes':scenes}

    def preview_occ3d(self,raw):
        if not isinstance(raw,dict):raise ValueError('配置应为JSON对象 / Configuration must be an object')
        source_id=raw.get('source_run_id')
        config={key:raw.get(key,default) for key,default in OCC3D_DEFAULTS.items()}
        if config['static_scope'] not in ('all_static','surfaces'):
            raise ValueError('静态语义范围无效 / Invalid Occ3D static scope')
        for key in ('occlusion','knn','refine'):
            if not isinstance(config[key],bool):raise ValueError(f'{key} 必须是勾选值 / Must be a boolean')
        if config['refine'] and not config['occlusion']:
            raise ValueError('图像细化需要开启遮挡推理 / Image refinement requires occlusion reasoning')
        with self.lock:
            self._ensure_idle()
            listing=self.occ3d_scenes(source_id)
            version=listing['version']
            if raw.get('version',version)!=version:
                raise ValueError('数据版本必须与源生成任务一致 / Dataset version must match the source generation')
            available={scene['name']:scene['frames'] for scene in listing['scenes'] if scene['available']}
            scenes=raw.get('scenes',list(available))
            if (not isinstance(scenes,list) or not scenes or
                    any(not isinstance(name,str) or name not in available for name in scenes) or len(set(scenes))!=len(scenes)):
                raise ValueError('请选择至少一个有效且不重复的源场景 / Select at least one unique saved source scene')
            scenes=sorted(scenes)
            config.update(version=version,scenes=scenes)
            scene_root=self._saved_output(self.runs[source_id])/'scenes'
            flags=['--dataset-dir',str(self.dataset_dir),'--version',version,'--scenes',*scenes,
                   '--static-scope',config['static_scope']]
            for key,flag,enabled in (('occlusion','--no-occlusion',False),('knn','--knn',True),('refine','--refine',True)):
                if config[key] is enabled:flags.append(flag)
            return self._schedule_occ3d('preview',source_id,scene_root,config,sum(available[name] for name in scenes),flags)

    def _occ3d_preview_manifest(self,output,source_id=None):
        try:
            path=output/'manifest.json'
            if path.resolve()!=path or not path.is_file():raise ValueError('Missing preview manifest')
            manifest=json.loads(path.read_text(encoding='utf-8'))
            if (not isinstance(manifest,dict) or manifest.get('format')!='occ3d-preview-v1' or
                    manifest.get('status')!='completed' or not isinstance(manifest.get('frames'),list) or not manifest['frames']):
                raise ValueError('Incomplete Occ3D preview manifest')
        except (ValueError,OSError,RuntimeError) as error:
            raise ValueError('Occ3D 预览清单不完整 / Missing or invalid completed Occ3D preview manifest') from error
        dataset_root=manifest.get('dataset_root')
        dataset_id=manifest.get('dataset_id','nuscenes')
        roots=getattr(self,'dataset_roots',{'nuscenes':self.dataset_dir})
        if source_id is None:source_id=dataset_id
        expected=roots.get(source_id) if isinstance(source_id,str) else None
        if (expected is None or source_id.partition(':')[0]!=dataset_id or
                not isinstance(dataset_root,str) or Path(dataset_root)!=expected):
            raise ValueError('Occ3D 预览数据路径必须与生成器配置一致 / Occ3D preview dataset path must match the generator')
        return manifest

    def export_occ3d(self,raw):
        if not isinstance(raw,dict):raise ValueError('配置应为JSON对象 / Configuration must be an object')
        source_id=raw.get('source_run_id')
        with self.lock:
            self._ensure_idle()
            source=self.runs.get(source_id) if isinstance(source_id,str) else None
            if not source or source.get('status')!='completed' or source.get('kind')!='occ3d_preview':
                raise ValueError('请选择已完成的 Occ3D 预览 / Select a completed Occ3D preview')
            output=self._saved_output(source)
            self._occ3d_result(source,output)
            manifest=self._occ3d_preview_manifest(output,source['config'].get('dataset_id'))
            return self._schedule_occ3d('export',source_id,output,source['config'],len(manifest['frames']))

    def _schedule_occ3d(self,stage,source_id,source_path,config,estimate,flags=()):
        identifier=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+secrets.token_hex(2)
        directory=self.output_root/identifier
        output=directory/'output' if stage in ('preview','package') else self.occ3d_dataset_root/identifier
        package_file=output/'package.zip'
        if output.resolve()!=output or output.exists():
            raise ValueError('任务输出目录无效 / Invalid job output directory')
        directory.mkdir()
        command=[sys.executable,'-u','-m',OCC3D_MODULE,stage,'--input-dir',str(source_path),
                 '--output-dir',str(package_file if stage=='package' else output),*flags]
        unit='frames'
        run={'id':identifier,'kind':'occ3d_'+stage,'source_run_id':source_id,'directory':str(directory),
             'output_dir':str(output),'created_at':utcnow(),'status':'starting','scenes':config['scenes'],
             'config':config,'command':shlex.join(command),'progress':{'current':0,'total':estimate,'unit':unit},
             'estimated_frames':estimate,'result_url':None,'exit_code':None}
        return self._schedule(run,command)

    @staticmethod
    def _occ3d_result(run,output):
        result=output/OCC3D_RESULTS[run['kind']]
        if result.resolve()!=result or not result.is_file():
            raise ValueError(f'缺少任务结果 / Missing job result: {result.name}')
        return result

    def _worker(self,run,command):
        directory=Path(run['directory'])
        kind=run.get('kind')
        pattern={
            'bev_dataset':r'^BEV_DATASET_FRAME(?:\s|$)',
            'occ3d_preview':r'^OCC3D_FRAME(?:\s|$)',
            'occ3d_export':r'^OCC3D_FRAME(?:\s|$)',
            'occ3d_package':r'^OCC3D_PACK_FRAME(?:\s|$)',
        }.get(kind,r'^CAM_[A-Z_]+: (?:six-class|configured).*instances=')
        try:
            env=dict(os.environ,PYTHONUNBUFFERED='1')
            with (directory/'run.log').open('w',encoding='utf-8',buffering=1) as log:
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                         encoding='utf-8',errors='replace',bufsize=1,start_new_session=True)
                with self.lock:
                    run['_process']=process;run['status']='running';run['pid']=process.pid;self.persist(run)
                with process.stdout:
                    for line in process.stdout:
                        log.write(line)
                        if re.search(pattern,line):
                            with self.lock:run['progress']['current']=min(run['progress']['total'],run['progress']['current']+1)
                code=process.wait()
            with self.lock:
                cancelled=run['status']=='stopping'
                final_status='stopped' if cancelled else 'completed' if code==0 else 'failed'
                if final_status=='completed' and kind in OCC3D_RESULTS:
                    try:
                        output=self._saved_output(run,export=kind=='occ3d_export')
                        result=self._occ3d_result(run,output)
                        if kind=='occ3d_preview':self._occ3d_preview_manifest(output,run['config'].get('dataset_id'))
                    except (ValueError,OSError,RuntimeError) as error:
                        final_status='failed'
                        run['error']=str(error)
                    else:
                        run['result_url']=f"/results/{run['id']}/{result.name}"
                        run['progress']['current']=run['progress']['total']
                elif final_status=='completed' and kind=='bev_dataset':
                    run['result_url']=None;run['progress']['current']=run['progress']['total']
                elif final_status=='completed' and (Path(run['output_dir'])/'scenes/index.html').is_file():
                    run['result_url']=f"/results/{run['id']}/scenes/index.html";run['progress']['current']=run['progress']['total']
                run.update(status=final_status,exit_code=code,finished_at=utcnow(),elapsed_seconds=elapsed_seconds(run))
                self.persist(run)
        except BaseException as error:
            with self.lock:
                run.update(status='failed',error=str(error),finished_at=utcnow(),elapsed_seconds=elapsed_seconds(run))
                self.persist(run)

    def stop(self,identifier):
        with self.lock:
            if identifier not in self.runs:raise KeyError(identifier)
            run=self.runs[identifier];process=run.get('_process')
            if run['status']=='starting' and process is None:raise ValueError('任务正在启动，请稍后停止')
            if process is not None and process.poll() is None:
                run['status']='stopping';self.persist(run)
                os.killpg(process.pid,signal.SIGTERM)
                threading.Thread(target=self._finish_stop,args=(process,),daemon=True).start()
            return self.snapshot(run)

    @staticmethod
    def _finish_stop(process):
        try:process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass

    def result_path(self,identifier,relative):
        if identifier not in self.runs:raise FileNotFoundError('未知任务')
        run=self.runs[identifier]
        kind=run.get('kind')
        if kind in OCC3D_RESULTS:
            if run['status']!='completed' or kind in ('occ3d_export','occ3d_package') and relative!=OCC3D_RESULTS[kind]:
                raise FileNotFoundError('结果文件不存在')
            try:base=self._saved_output(run,export=kind=='occ3d_export')
            except ValueError as error:raise FileNotFoundError('结果目录不存在') from error
        else:
            base=Path(run['output_dir']).resolve()
        target=(base/relative).resolve()
        if not target.is_relative_to(base) or not target.is_file():raise FileNotFoundError('结果文件不存在')
        return target


def handler_class(generator, *, page=None, occ3d_only=False):
    page = ROOT/'tasks/nuscenes_sam3/web/generator.html' if page is None else page
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def json(self,value,status=200):
            body=json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=unquote(urlsplit(self.path).path)
            try:
                if path=='/api/config':return self.json({**generator.bootstrap,'token':generator.token,'runs':generator.list_runs()})
                if occ3d_only and path=='/api/occ3d-exports':
                    return self.json(generator.occ3d_exports())
                if path=='/api/scenes':
                    version=parse_qs(urlsplit(self.path).query).get('version',[generator.bootstrap.get('version','v1.0-mini')])[0]
                    if occ3d_only:
                        dataset_id=parse_qs(urlsplit(self.path).query).get('dataset_id',[generator.bootstrap.get('dataset_id','nuscenes')])[0]
                        return self.json(generator.scenes_for(version, dataset_id=dataset_id))
                    return self.json(generator.scenes_for(version))
                if path=='/api/state':return self.json({'runs':generator.list_runs()})
                match=re.fullmatch(r'/api/runs/([A-Za-z0-9_-]+)/bev-scenes',path)
                if not occ3d_only and match:
                    label_source=parse_qs(urlsplit(self.path).query,keep_blank_values=True).get('label_source',['occupancy_flat_fused'])[0]
                    return self.json(generator.exportable_scenes(match.group(1),label_source))
                match=re.fullmatch(r'/api/runs/([A-Za-z0-9_-]+)/occ3d-scenes',path)
                if not occ3d_only and match:return self.json(generator.occ3d_scenes(match.group(1)))
                if path.startswith('/api/runs/'):
                    identifier=path.split('/')[-1]
                    with generator.lock:
                        if identifier not in generator.runs:raise FileNotFoundError('未知任务')
                        return self.json(generator.snapshot(generator.runs[identifier]))
                refresh_preview=False
                if path in ('/','/index.html'):target=page
                elif path.startswith('/results/'):
                    parts=path.split('/',3)
                    if len(parts)!=4:raise FileNotFoundError('结果路径无效')
                    _, _, identifier, relative=parts
                    target=generator.result_path(identifier,relative)
                    refresh_preview=relative=='index.html' and generator.runs[identifier].get('kind')=='occ3d_preview'
                else:raise FileNotFoundError('未找到页面')
                if target.suffix.lower()=='.zip':
                    content=mimetypes.guess_type(target.name)[0] or 'application/zip'
                    self.send_response(200)
                    self.send_header('Content-Type',content)
                    self.send_header('Content-Disposition',f'attachment; filename="{target.name}"')
                    self.send_header('Content-Length',str(target.stat().st_size))
                    self.end_headers()
                    try:
                        with target.open('rb') as stream:
                            shutil.copyfileobj(stream,self.wfile,length=1024*1024)
                    except (BrokenPipeError,ConnectionResetError):
                        return
                    return
                body=target.read_bytes()
                if refresh_preview:
                    from tasks.nuscenes_sam3.python.occ3d_preview_html import refresh_saved_viewer

                    body=refresh_saved_viewer(body.decode('utf-8')).encode('utf-8')
                self.send_response(200)
                content=mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
                self.send_header('Content-Type',content+('; charset=utf-8' if content.startswith('text/') else ''))
                self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except (KeyError,FileNotFoundError) as error:self.json({'error':str(error)},404)
            except (ValueError,OSError) as error:self.json({'error':str(error)},400)
        def do_POST(self):
            if self.headers.get('X-Generator-Token')!=generator.token:return self.json({'error':'请求令牌无效，请刷新页面'},403)
            try:
                length=int(self.headers.get('Content-Length','0'))
                if length<0 or length>200000:raise ValueError('配置过大')
                raw=json.loads(self.rfile.read(length) or b'{}');path=urlsplit(self.path).path
                if occ3d_only and path not in ('/api/start','/api/export-occ3d-dataset','/api/package-occ3d-dataset') and not re.fullmatch(r'/api/runs/([A-Za-z0-9_-]+)/stop',path):
                    return self.json({'error':'未找到接口'},404)
                if path=='/api/classes':return self.json(generator.save_classes(raw))
                if path=='/api/preview':return self.json(generator.preview(raw))
                if path=='/api/start':return self.json(generator.start(raw),201)
                if path=='/api/export-bev-dataset':return self.json(generator.export_dataset(raw),201)
                if path=='/api/preview-occ3d':return self.json(generator.preview_occ3d(raw),201)
                if path=='/api/export-occ3d-dataset':return self.json(generator.export_occ3d(raw),201)
                if path=='/api/package-occ3d-dataset':return self.json(generator.package_occ3d(raw),201)
                match=re.fullmatch(r'/api/runs/([A-Za-z0-9_-]+)/stop',path)
                if match:return self.json(generator.stop(match.group(1)))
                self.json({'error':'未找到接口'},404)
            except (ValueError,TypeError,KeyError) as error:self.json({'error':str(error)},400)
            except OSError as error:self.json({'error':str(error)},500)
    return Handler


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'datasets/nuscenes')
    p.add_argument('--classes-file',type=Path,default=ROOT/'tasks/nuscenes_sam3/config/six_classes.txt')
    p.add_argument('--output-root',type=Path,default=ROOT/'outputs/nuscenes_generator')
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765)
    args=p.parse_args(argv);ensure_environment()
    generator=Generator(args.dataset_dir,args.classes_file,args.output_root)
    server=ThreadingHTTPServer((args.host,args.port),handler_class(generator))
    print(f'nuScenes 生成器 UI: http://{args.host}:{server.server_port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        for identifier in list(generator.runs):
            if generator.runs[identifier]['status'] in ('running','stopping'):generator.stop(identifier)
        server.server_close()
    return 0


if __name__=='__main__':raise SystemExit(main())
