"""Infer all official validation frames and build an offline interactive viewer.
Uses frozen-backbone caches from raw sensors; labels are evaluation-only.
中文：完整val推理并输出可离线交互页面，复用原始传感器冻结特征。
"""
import argparse
import base64
from datetime import datetime,timezone
import html
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from infer_bevfusion_default import PROJECT,read_json
from train_bevfusion_surface_head import (CLASSES,GRID,FeatureDataset,MetricAccumulator,
    prepare_inputs,make_head,masked_focal_loss,move_batch,require_finite,dump_json,digest_file)

RUN_OUTPUT=None
CLASS_RECORDS=[{'id':1,'name':'sidewalk','zh':'人行道','color':[215,85,180]},
               {'id':2,'name':'road','zh':'道路','color':[65,165,95]},
               {'id':3,'name':'vegetation','zh':'植被','color':[80,130,40]},
               {'id':4,'name':'crosswalk','zh':'人行横道','color':[245,220,75]}]


def b64(array,dtype):
    return base64.b64encode(np.ascontiguousarray(array,dtype=dtype).tobytes()).decode('ascii')


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-root',type=Path,default=PROJECT/'outputs/bevfusion_surface_cache/full_trainval_v1')
    p.add_argument('--head-checkpoint',type=Path,default=PROJECT/'outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/best.pth')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--reference-metrics',type=Path,default=PROJECT/'outputs/bevfusion_surface_training/full_716train_320val_6epochs_v1/evaluation_best/metrics.json')
    p.add_argument('--template',type=Path,default=PROJECT/'templates/bevfusion_val_viewer.html')
    p.add_argument('--device',default='cuda')
    p.add_argument('--num-workers',type=int,default=2)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--export-root',type=Path)
    p.add_argument('--split-audit',type=Path)
    args=p.parse_args()
    args.max_train_samples=None
    args.max_val_samples=None
    torch.set_num_threads(8)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if args.output_dir.exists(): raise FileExistsError('Choose a new viewer output directory')
    groups,provenance=prepare_inputs(args)
    payload=torch.load(args.head_checkpoint,map_location='cpu',weights_only=True)
    if payload.get('format')!='bevfusion-surface-head-v1' or tuple(payload['classes'])!=CLASSES or payload['model_grid']!=GRID:
        raise ValueError('Unsupported adapted head')
    if payload['frozen_checkpoint_sha256']!=provenance['checkpoint_sha256']:
        raise ValueError('Head/cache base checkpoint hashes differ')
    training=set(payload['train_split_identity']['selected_sample_tokens']['train'])
    validation={entry['sample_token'] for entry in groups['val']}
    if training&validation: raise ValueError('Validation samples entered head optimization')
    cache_limit=provenance['cache_settings'].get('max_per_split')
    if cache_limit is not None: raise ValueError('Full validation viewer requires a complete cache, not a limited smoke cache')
    template=args.template.read_text(encoding='utf-8')
    if template.count('__BEV_MANIFEST_JSON__')!=1: raise ValueError('Expected one manifest placeholder')
    root=Path(provenance['export_root'])
    entries=sorted(groups['val'],key=lambda entry:(entry['scene'],entry['row']['timestamp_us'],entry['sample_token']))
    dataset=FeatureDataset(entries,root)
    loader=DataLoader(dataset,batch_size=1,num_workers=args.num_workers,pin_memory=args.device.startswith('cuda'))
    head,_=make_head()
    head.load_state_dict(payload['head_state_dict'],strict=True)
    head.to(args.device).eval()
    alpha=float(payload['run_config']['loss']['alpha'])
    out=args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    global RUN_OUTPUT
    RUN_OUTPUT=out
    for directory in ('data','predictions','cameras'):(out/directory).mkdir()
    status={'status':'running','frame_count':0,'expected_frames':len(entries),'head_checkpoint':str(args.head_checkpoint.resolve())}
    dump_json(out/'generation.json',status)
    aggregate=MetricAccumulator()
    scenes={}
    counts={}
    records=[]
    start=time.perf_counter()
    for index,batch in enumerate(loader):
        entry=entries[index]
        token=entry['sample_token']
        scene=entry['scene']
        frame=read_json(root/entry['row']['frame'])
        features,target,valid,labels=move_batch(batch,args.device)
        logits=head(features,return_logits=True)
        require_finite(logits,'val logits')
        loss=masked_focal_loss(logits,target,valid,alpha)
        aggregate.update(logits,target,valid,labels,loss)
        if scene not in scenes: scenes[scene]=MetricAccumulator();counts[scene]=0
        scenes[scene].update(logits,target,valid,labels,loss)
        meter=MetricAccumulator()
        meter.update(logits,target,valid,labels,loss)
        probability=logits.float().sigmoid()[0].cpu().numpy()
        labels_np=labels[0].cpu().numpy().astype(np.uint8)
        valid_np=valid[0].cpu().numpy().astype(np.uint8)
        probability=probability.astype('<f4',copy=False)
        npz=f'predictions/{token}.npz'
        np.savez_compressed(out/npz,probabilities=probability,labels=labels_np,valid=valid_np,
                            classes=np.asarray(CLASSES),sample_token=np.asarray(token),scene=np.asarray(scene),
                            threshold=np.asarray(.5),grid_json=np.asarray(json.dumps(GRID)))
        data={'sample_token':token,'probabilities_b64':b64(probability,'<f4'),
              'labels_b64':b64(labels_np,'u1'),'valid_b64':b64(valid_np,'u1'),'npz':npz}
        data_json=json.dumps(data,separators=(',',':'),ensure_ascii=True)
        (out/'data'/f'{token}.js').write_text('window.__BEV_FRAME_STORE__=window.__BEV_FRAME_STORE__||{};\n'
            +f'window.__BEV_FRAME_STORE__[{json.dumps(token)}]={data_json};\n',encoding='utf-8')
        cameras=[]
        for camera in frame['cameras']:
            image=Image.open(root/camera['path']).convert('RGB')
            image.thumbnail((480,270),Image.Resampling.LANCZOS)
            relative=f'cameras/{token}_{camera["channel"]}.jpg'
            image.save(out/relative,quality=82,optimize=True)
            cameras.append({'name':camera['channel'],'path':relative})
        records.append({'sample_token':token,'scene':scene,'timestamp_us':frame['timestamp_us'],
                        'index_in_scene':counts[scene],'payload':f'data/{token}.js',
                        'cameras':cameras,'metrics':meter.result(),'npz':npz})
        counts[scene]+=1
        if (index+1)%20==0 or index+1==len(entries):
            status['frame_count']=index+1
            dump_json(out/'generation.json',status)
            print(f'VAL_VIEWER {index+1}/{len(entries)} scene={scene} elapsed={time.perf_counter()-start:.1f}s',flush=True)
    summary=aggregate.result()
    parity={'checked':False}
    if args.reference_metrics and args.reference_metrics.is_file():
        reference=read_json(args.reference_metrics)
        if reference['head_sha256']!=digest_file(args.head_checkpoint): raise ValueError('Reference metrics use a different head')
        for name in CLASSES:
            for key in ('tp','fp','fn','support'):
                if summary['per_class'][name][key]!=reference['overall']['per_class'][name][key]:
                    raise ValueError(f'Predictions disagree with saved evaluation {name}/{key}')
        parity={'checked':True,'reference':str(args.reference_metrics.resolve()),'all_class_counts_equal':True}
    manifest={'format':'bevfusion-val-interactive-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
              'classes':CLASS_RECORDS,'frames':records,'scenes':[{'name':scene,'count':counts[scene]} for scene in sorted(scenes)],
              'summary':summary,'per_scene':{scene:{'sample_count':counts[scene],**meter.result()} for scene,meter in sorted(scenes.items())},
              'checkpoint':{'path':str(args.head_checkpoint.resolve()),'epoch':payload['epoch'],
                            'sha256':digest_file(args.head_checkpoint),'frozen_checkpoint_sha256':provenance['checkpoint_sha256']},
              'grid':{'shape':[200,200],'bounds':[-50,50,-50,50],'resolution':.5,'axis_order':['X','Y']},
              'inference':{'mode':'frozen raw-sensor backbone cache + trained four-class head',
                           'input_sweeps':provenance['cache_settings']['input_sweeps'],'probability_storage':'float32 little endian, exact',
                           'teacher_labels_used_as_input':False,'all_frames_official_val':True,'validation_used_for_checkpoint_selection':True},
              'evaluation_parity':parity,
              'limitations':{'en':['Metrics compare scene-fused teacher labels on known valid cells, not independent human GT.',
                                   'Validation also selected the checkpoint; this is not untouched test performance.',
                                   'Unknown-area predictions are unverified; road probabilities do not establish free space.',
                                   'Interactive threshold metrics differ from the fixed 0.5 baseline and do not update whole-set results.',
                                   'Cached reference-backend features reuse current-frame sensors; no future sensor input.'],
                             'zh':['指标只在有效格子对比整场景融合教师标签，不是独立人工真值。',
                                   '本验证集也用于挑选权重，不是未触碰的最终test。',
                                   '未知区预测未验证，道路概率不代表无障碍空间。',
                                   '交互阈值仅改变当前帧预览指标，全集基线仍固定0.5。',
                                   '推理复用当前帧原始传感器的冻结特征缓存，不输入未来帧。']},
              'elapsed_seconds':time.perf_counter()-start}
    dump_json(out/'manifest.json',manifest)
    safe_json=json.dumps(manifest,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    (out/'index.html').write_text(template.replace('__BEV_MANIFEST_JSON__',safe_json),encoding='utf-8')
    status.update(status='completed',frame_count=len(entries),scene_count=len(scenes),macro_iou=summary['macro_iou'],
                  elapsed_seconds=time.perf_counter()-start)
    dump_json(out/'generation.json',status)
    print(json.dumps(status,ensure_ascii=False,indent=2),flush=True)
    print('VIEWER',out/'index.html',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        if RUN_OUTPUT is not None:
            status=read_json(RUN_OUTPUT/'generation.json')
            status.update(status='failed',error=f'{type(error).__name__}: {error}')
            dump_json(RUN_OUTPUT/'generation.json',status)
        raise
