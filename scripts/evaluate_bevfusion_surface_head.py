"""Evaluate a trained surface head on the official-val cached features.
No optimization or threshold selection. 输出固定阈值验证及逐场景指标，不训练。
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from train_bevfusion_surface_head import (CLASSES,GRID,FeatureDataset,MetricAccumulator,
    prepare_inputs,make_head,masked_focal_loss,move_batch,require_finite,dump_json,digest_file)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-root',type=Path,required=True)
    p.add_argument('--head-checkpoint',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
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
    if args.output_dir.exists(): raise FileExistsError('Choose a new evaluation output directory')
    groups,provenance=prepare_inputs(args)
    payload=torch.load(args.head_checkpoint,map_location='cpu',weights_only=True)
    if payload.get('format')!='bevfusion-surface-head-v1' or tuple(payload['classes'])!=CLASSES or payload['model_grid']!=GRID:
        raise ValueError('Unsupported trained head')
    if payload['frozen_checkpoint_sha256']!=provenance['checkpoint_sha256']:
        raise ValueError('Head/cache backbone hash differs')
    training_tokens=set(payload['train_split_identity']['selected_sample_tokens']['train'])
    validation_tokens={entry['sample_token'] for entry in groups['val']}
    if training_tokens&validation_tokens: raise ValueError('Validation samples entered this head training')
    head,_=make_head()
    head.load_state_dict(payload['head_state_dict'],strict=True)
    head=head.to(args.device).eval()
    ds=FeatureDataset(groups['val'],provenance['export_root'])
    loader=DataLoader(ds,batch_size=1,num_workers=args.num_workers,pin_memory=args.device.startswith('cuda'))
    alpha=float(payload['run_config']['loss']['alpha'])
    overall=MetricAccumulator()
    per_scene={}
    counts={}
    for index,batch in enumerate(loader,1):
        features,target,valid,labels=move_batch(batch,args.device)
        logits=head(features,return_logits=True)
        require_finite(logits,'evaluation logits')
        loss=masked_focal_loss(logits,target,valid,alpha)
        overall.update(logits,target,valid,labels,loss)
        scene=batch['scene'][0]
        if scene not in per_scene: per_scene[scene]=MetricAccumulator()
        per_scene[scene].update(logits,target,valid,labels,loss)
        counts[scene]=counts.get(scene,0)+1
        if index==1 or index%100==0 or index==len(ds): print(f'EVAL {index}/{len(ds)}',flush=True)
    result={'format':'bevfusion-surface-evaluation-v1','classes':CLASSES,'sample_count':len(ds),
            'head_checkpoint':str(args.head_checkpoint.resolve()),'head_sha256':digest_file(args.head_checkpoint),
            'head_epoch':payload['epoch'],'checkpoint_selected_using_val':True,
            'threshold':.5,'overall':overall.result(),
            'per_scene':{scene:{'sample_count':counts[scene],**meter.result()} for scene,meter in sorted(per_scene.items())},
            'provenance':provenance,
            'limitations':['Official validation, also used for checkpoint selection; not untouched test.',
                           'Metrics measured against scene-fused teacher labels on valid cells, not independent human GT.',
                           'No predictions outside valid surface evidence are evaluated.']}
    args.output_dir.mkdir(parents=True,exist_ok=False)
    dump_json(args.output_dir/'metrics.json',result)
    print(json.dumps({'samples':len(ds),'macro_iou':result['overall']['macro_iou'],
                      'per_class':result['overall']['per_class'],'output':str(args.output_dir/'metrics.json')},indent=2),flush=True)


if __name__=='__main__':
    main()
