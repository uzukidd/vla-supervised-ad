"""Cache frozen pretrained BEVFusion decoder features for custom-head training.
Labels are not passed into feature extraction. Current LiDAR only; no future input.
English/Chinese usage: docs/bevfusion-surface-training.md.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from bevfusion_native_camera import NativeBEVFusionSeg
from bevfusion_native_lidar import ReferenceSparseEncoder,hard_voxel_mean
from infer_bevfusion_default import DEFAULT_EXPORT,PROJECT,prepare_images,load_sweeps,read_json
from bevfusion_surface_data import load_split_rows,load_native_target

FORMAT='bevfusion-decoder-cache-v1'


def file_hash(path):
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def save_json_atomic(path,document):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(document,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(temp,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-root',type=Path,default=DEFAULT_EXPORT)
    parser.add_argument('--checkpoint',type=Path,default=PROJECT/'models/bevfusion_checkpoints/bevfusion-seg.pth')
    parser.add_argument('--split-audit',type=Path,default=PROJECT/'outputs/bevfusion_split_audit/official_verified/split_audit.json')
    parser.add_argument('--cache-root',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--max-per-split',type=int)
    args=parser.parse_args()
    if args.max_per_split is not None and args.max_per_split<1: parser.error('max-per-split must be positive')
    torch.set_num_threads(8)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    root=args.export_root.resolve(strict=True)
    checkpoint=args.checkpoint.resolve(strict=True)
    audit=args.split_audit.resolve(strict=True)
    cache=args.cache_root.resolve()
    splits=load_split_rows(root,audit)
    selected={key:rows[:args.max_per_split] if args.max_per_split else rows for key,rows in splits.items()}
    settings={'input_sweeps':0,'image_size':[256,704],'image_resize':.48,
              'feature_shape':[512,128,128],'feature_dtype':'float16','native_axes':['X','Y'],
              'backbone_training':False,'tf32':False,'label_used_in_feature_extraction':False,
              'camera_order':'export frame cameras order','max_per_split':args.max_per_split}
    manifest={'format':FORMAT,'checkpoint':str(checkpoint),'checkpoint_sha256':file_hash(checkpoint),
              'export_root':str(root),'split_audit':str(audit),'split_audit_sha256':file_hash(audit),
              'export_dataset_sha256':file_hash(root/'dataset.json'),
              'export_classes_sha256':file_hash(root/'classes.json'),
              'settings':settings,'entries':[],'status':'running',
              'created_at_utc':datetime.now(timezone.utc).isoformat(),
              'environment':{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu'},
              'backend':'checkpoint-compatible reference PyTorch; original compiled end-to-end parity not established'}
    identity_keys=['format','checkpoint_sha256','export_root','split_audit_sha256','export_dataset_sha256','export_classes_sha256','settings']
    mpath=cache/'manifest.json'
    if cache.exists():
        if not args.resume or not mpath.is_file(): raise FileExistsError('Choose a new cache-root or use --resume with a valid manifest')
        previous=read_json(mpath)
        for key in identity_keys:
            if previous.get(key)!=manifest.get(key): raise ValueError(f'Cannot resume cache: {key} differs')
        manifest=previous
        manifest['status']='running'
        manifest.pop('error',None)
    else:
        (cache/'features').mkdir(parents=True)
    existing={item['sample_token']:item for item in manifest['entries']}
    all_selected={row['sample_token']:split for split,rows in selected.items() for row in rows}
    if not set(existing).issubset(all_selected): raise ValueError('Existing cache has extra samples')
    save_json_atomic(mpath,manifest)
    try:
        weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
        state=weights.get('state_dict',weights)
        model=NativeBEVFusionSeg(camera_batch_size=1,pool_depth_chunk=16)
        manifest['dense_load']=model.load_checkpoint(state)
        lidar=ReferenceSparseEncoder()
        prefix='encoders.lidar.backbone.'
        lidar_state={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
        lidar.load_state_dict(lidar_state,strict=True)
        if len(state)!=manifest['dense_load']['loaded_tensors']+len(lidar_state):
            raise ValueError('Unconsumed checkpoint tensor')
        manifest['loaded_tensor_count']=len(state)
        model.requires_grad_(False).eval().to(args.device)
        lidar.requires_grad_(False).eval().to(args.device)
        del weights,state,lidar_state
        start=time.perf_counter()
        done=0
        total=sum(map(len,selected.values()))
        for split,rows in selected.items():
            for row in rows:
                token=row['sample_token']
                if token in existing:
                    item=existing[token]
                    if item['scene']!=row['scene'] or item['split']!=split: raise ValueError('Cache sample identity differs')
                    feature_path=cache/item['feature_path']
                    if not feature_path.is_file(): raise FileNotFoundError(feature_path)
                    done+=1
                    continue
                frame=read_json(root/row['frame'])
                target=load_native_target(root,row)
                images,c2l,intrinsics,aug,_=prepare_images(root,frame,args.device)
                points,_,details=load_sweeps(root,frame,Path('/mnt/d/datasets/nuscenes'),0)
                voxels,coords=hard_voxel_mean(points)
                with torch.inference_mode():
                    lfeat=lidar(torch.as_tensor(voxels,dtype=torch.float32,device=args.device),
                                torch.as_tensor(coords,dtype=torch.long,device=args.device),verbose=False)
                    cfeat=model.extract_camera_features(images,c2l,intrinsics,aug,torch.eye(4,device=args.device)[None])
                    fused=model.fuser(torch.cat((cfeat,lfeat),1))
                    feat=model.decoder['neck'](model.decoder['backbone'](fused))[0]
                    if tuple(feat.shape)!=(1,512,128,128) or not torch.isfinite(feat).all():
                        raise ValueError(f'Invalid decoder feature for {token}')
                    storage=feat[0].to(device='cpu',dtype=torch.float16).clone()
                relative=f'features/{token}.pt'
                path=cache/relative
                if path.exists(): raise FileExistsError(f'Unindexed cache file exists: {path}')
                torch.save({'features':storage,'sample_token':token,'scene':row['scene'],'split':split},path)
                entry={'sample_token':token,'scene':row['scene'],'split':split,'feature_path':relative,
                       'valid_cells':int(target['valid'].sum()),'frame_sha256':file_hash(root/row['frame']),
                       'labels_sha256':file_hash(root/row['labels']),
                       'point_count':len(points),'voxel_count':len(coords)}
                manifest['entries'].append(entry)
                save_json_atomic(mpath,manifest)
                done+=1
                if done%10==0 or done==total:
                    elapsed=time.perf_counter()-start
                    print(f'CACHE {done}/{total} split={split} scene={row["scene"]} elapsed={elapsed:.1f}s',flush=True)
                del images,c2l,intrinsics,aug,lfeat,cfeat,fused,feat,storage
        manifest.update(status='completed',completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        sample_counts={split:len(rows) for split,rows in selected.items()},
                        elapsed_seconds=time.perf_counter()-start)
        save_json_atomic(mpath,manifest)
        print(json.dumps({key:manifest[key] for key in ['status','sample_counts','loaded_tensor_count','elapsed_seconds']},indent=2),flush=True)
    except BaseException as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        save_json_atomic(mpath,manifest)
        raise


if __name__=='__main__':
    main()
