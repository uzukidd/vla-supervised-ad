"""Default BEVFusion checkpoint inference on an exported nuScenes frame.
No training. Uses checkpoint-compatible PyTorch reference operators.
See generated bilingual report for execution differences and limitations.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

from bevfusion_native_camera import NativeBEVFusionSeg, MAP_CLASSES
from bevfusion_native_lidar import ReferenceSparseEncoder, hard_voxel_mean, test_reference

PROJECT=Path(__file__).resolve().parents[1]
RUN_OUTPUT=None
DEFAULT_EXPORT=PROJECT/'output/bev_dataset/20261026_095449_949291_60a8'
COLORS=np.array([[65,165,95],[245,220,75],[215,85,180],[245,100,80],[90,155,240],[240,240,240]],dtype=np.uint8)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pose(record):
    q=np.asarray(record['rotation'],dtype=np.float64)
    q=q/np.linalg.norm(q)
    w,x,y,z=q
    rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    result=np.eye(4)
    result[:3,:3]=rotation
    result[:3,3]=record['translation']
    return result


def prepare_images(root,frame,device):
    images=[]
    transforms=[]
    intrinsics=[]
    camera_to_lidar=[]
    originals=[]
    lidar_inverse=np.linalg.inv(np.array(frame['lidar_to_global']))
    for camera in frame['cameras']:
        image=Image.open(root/camera['path']).convert('RGB')
        originals.append((camera['channel'],image.copy()))
        width,height=image.size
        resized=(int(width*.48),int(height*.48))
        left=int(max(0,resized[0]-704)/2)
        top=resized[1]-256
        image=image.resize(resized).crop((left,top,left+704,top+256))
        array=np.asarray(image,dtype=np.float32)/255.
        array=(array-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        images.append(torch.from_numpy(array.transpose(2,0,1).copy()))
        augmentation=np.eye(4,dtype=np.float32)
        augmentation[0,0]=augmentation[1,1]=.48
        augmentation[0,3]=-left
        augmentation[1,3]=-top
        transforms.append(augmentation)
        intrinsics.append(camera['K'])
        camera_to_lidar.append(lidar_inverse@np.array(camera['camera_to_global']))
    return (torch.stack(images).unsqueeze(0).to(device),
            torch.tensor(np.asarray(camera_to_lidar),dtype=torch.float32,device=device).unsqueeze(0),
            torch.tensor(np.asarray(intrinsics),dtype=torch.float32,device=device).unsqueeze(0),
            torch.tensor(np.asarray(transforms),dtype=torch.float32,device=device).unsqueeze(0), originals)


def load_sweeps(root,frame,dataset_root,count):
    current=np.fromfile(root/frame['paths']['lidar'],dtype=np.float32).reshape(-1,5).copy()
    current[:,4]=0.
    arrays=[current]
    details=[]
    if count:
        version=read_json(root/'dataset.json')['version']
        metadata=dataset_root/version
        tables={name:{item['token']:item for item in read_json(metadata/(name+'.json'))}
                for name in ['sample_data','ego_pose','calibrated_sensor']}
        record=tables['sample_data'][frame['lidar_sample_data_token']]
        previous=record.get('prev','')
        if not previous:
            keep=~((np.abs(current[:,0])<1)&(np.abs(current[:,1])<1))
            arrays.extend([current[keep]]*count)
            details.append({'padded_current_sweeps':count})
        else:
            to_current=np.linalg.inv(np.array(frame['lidar_to_global']))
            for _ in range(count):
                if not previous: break
                item=tables['sample_data'][previous]
                points=np.fromfile(dataset_root/item['filename'],dtype=np.float32).reshape(-1,5).copy()
                keep=~((np.abs(points[:,0])<1)&(np.abs(points[:,1])<1))
                points=points[keep]
                sensor_to_global=pose(tables['ego_pose'][item['ego_pose_token']])@pose(tables['calibrated_sensor'][item['calibrated_sensor_token']])
                transform=to_current@sensor_to_global
                points[:,:3]=points[:,:3]@transform[:3,:3].T+transform[:3,3]
                points[:,4]=(frame['timestamp_us']-item['timestamp'])/1e6
                arrays.append(points)
                details.append({'token':previous,'timestamp_us':item['timestamp'],'time_lag_s':(frame['timestamp_us']-item['timestamp'])/1e6})
                previous=item.get('prev','')
    all_points=np.concatenate(arrays)
    bounds=np.array([-51.2,-51.2,-5,51.2,51.2,3],np.float32)
    keep=((all_points[:,:3]>=bounds[:3])&(all_points[:,:3]<bounds[3:])).all(1)
    return all_points[keep],current,details


def resample_to_export(probabilities,frame):
    height,width=frame['shape']
    resolution=frame['resolution_m']
    bounds=frame['bounds']
    x=bounds['x_min']+(np.arange(width)+.5)*resolution
    y=bounds['y_max']-(np.arange(height)+.5)*resolution
    xx,yy=np.meshgrid(x,y)
    points=np.stack((xx,yy,np.zeros_like(xx),np.ones_like(xx)),-1)
    transform=np.linalg.inv(np.asarray(frame['lidar_to_global']))@np.asarray(frame['grid_to_global'])
    lidar=points@transform.T
    # Native output tensor spatial axes: X then Y. grid_sample expects last-axis then first-axis.
    sample=np.stack((lidar[...,1]/50.,lidar[...,0]/50.),-1).astype(np.float32)
    grid=torch.from_numpy(sample)[None].to(probabilities.device)
    output=F.grid_sample(probabilities,grid,mode='bilinear',align_corners=False)[0].cpu().numpy()
    valid=(np.abs(lidar[...,0])<50)&(np.abs(lidar[...,1])<50)
    return output,valid


def font(size):
    paths=['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/mnt/c/Windows/Fonts/arial.ttf']
    for path in paths:
        if Path(path).is_file(): return ImageFont.truetype(path,size)
    return ImageFont.load_default()


def panel(array,title,size=600):
    image=Image.fromarray(np.rot90(array).copy()).resize((size,size),Image.Resampling.NEAREST)
    canvas=Image.new('RGB',(size,size+65),'#10151c')
    canvas.paste(image,(0,65))
    draw=ImageDraw.Draw(canvas)
    draw.text((15,10),title,font=font(20),fill='white')
    draw.text((15,37),'100m x 100m | Ego front UP, left LEFT',font=font(14),fill='#bfc9d4')
    draw.line((size//2,size//2+65+12,size//2,size//2+65-12),fill='white',width=3)
    draw.polygon([(size//2,size//2+65-15),(size//2-5,size//2+65-5),(size//2+5,size//2+65-5)],fill='white')
    return canvas


def make_outputs(output,root,frame,probabilities,originals,current_points,report,threshold):
    remapped,inside=resample_to_export(probabilities,frame)
    native=probabilities[0].cpu().numpy()
    np.savez_compressed(output/'prediction.npz',probabilities=native.astype(np.float32),
                        masks=(native>=threshold),classes=np.array(MAP_CLASSES),
                        export_probabilities=remapped.astype(np.float32),export_valid_mask=inside)
    bg=np.array([24,30,38],np.float32)
    road=remapped[0]
    road_rgb=(bg[None,None,:]*(1-road[...,None])+COLORS[0]*road[...,None]).clip(0,255).astype(np.uint8)
    road_rgb[~inside]=[12,14,18]
    road_binary=np.tile(bg.astype(np.uint8),(road.shape[0],road.shape[1],1))
    road_binary[(road>=threshold)&inside]=COLORS[0]
    montage=Image.new('RGB',(1200,665))
    montage.paste(panel(road_rgb,'Default drivable_area probability'),(0,0))
    montage.paste(panel(road_binary,f'Default drivable_area >= {threshold}'),(600,0))
    montage.save(output/'drivable_bev.png')
    layers=Image.new('RGB',(1800,1330))
    stats={}
    for index,name in enumerate(MAP_CLASSES):
        layer=np.tile(bg.astype(np.uint8),(road.shape[0],road.shape[1],1))
        positive=(remapped[index]>=threshold)&inside
        layer[positive]=COLORS[index]
        layers.paste(panel(layer,name),(index%3*600,index//3*665))
        stats[name]={'min_probability':float(native[index].min()),'max_probability':float(native[index].max()),
                     'mean_probability':float(native[index].mean()),'native_positive_cells':int((native[index]>=threshold).sum())}
    layers.save(output/'all_map_layers.png')
    with np.load(root/frame['paths']['labels']) as labels:
        target=labels['labels']
        valid=labels['valid_mask']
    target_rgb=np.tile(bg.astype(np.uint8),(road.shape[0],road.shape[1],1))
    for class_id,color in [(1,[215,85,180]),(2,[65,165,95]),(3,[80,130,40]),(4,[245,220,75])]:
        target_rgb[(target==class_id)&valid]=color
    overlay=road_binary.copy()
    local=(np.linalg.inv(np.array(frame['grid_to_global']))@np.array(frame['lidar_to_global']))
    cloud=current_points[:,:3]@local[:3,:3].T+local[:3,3]
    col=np.floor((cloud[:,0]-frame['bounds']['x_min'])/frame['resolution_m']).astype(int)
    row=np.floor((frame['bounds']['y_max']-cloud[:,1])/frame['resolution_m']).astype(int)
    keep=(row>=0)&(row<len(overlay))&(col>=0)&(col<overlay.shape[1])
    overlay[row[keep],col[keep]]=[180,190,200]
    comparison=Image.new('RGB',(1800,665))
    comparison.paste(panel(target_rgb,'Your scene-fused surface labels'),(0,0))
    comparison.paste(panel(road_binary,'Default model: drivable_area'),(600,0))
    comparison.paste(panel(overlay,'Prediction + current LiDAR returns'),(1200,0))
    comparison.save(output/'comparison.png')
    camera_canvas=Image.new('RGB',(1200,520),'#10151c')
    draw=ImageDraw.Draw(camera_canvas)
    for i,(name,image) in enumerate(originals):
        image=image.resize((400,225))
        x,y=i%3*400,i//3*260
        camera_canvas.paste(image,(x,y+30))
        draw.text((x+8,y+5),name,font=font(15),fill='white')
    camera_canvas.save(output/'cameras.png')
    report['prediction_statistics']=stats
    report['threshold']=threshold
    report['output_grid']={'frame':'native reference LiDAR XY','shape':[6,200,200],
                           'axis_order':['class','increasing_x','increasing_y'],
                           'bounds_m':[-50,50,-50,50],'resolution_m':.5}
    report['display_grid']={'frame':'export ego-yaw grid','resolution_m':frame['resolution_m'],
                            'display_rotation':'90 degrees counterclockwise: ego front up',
                            'probability_resampling':'bilinear; outside model ROI unknown'}
    report['limitations']=[
        'Original pretrained weights, no fine-tuning; six official map classes differ from custom four classes.',
        'Reference PyTorch operator implementation; no end-to-end numerical comparison to the legacy compiled backend.',
        'Sparse convolution operators checked independently against dense PyTorch convolution; not a real-time benchmark.',
        'Your teacher labels are used only for visualization, never as model input; no accuracy metric against incompatible taxonomy.',
        'Threshold 0.5 is a preview choice, not calibrated or selected for this dataset.',
        'Camera timestamp transforms and deterministic nearest nine past sweeps used where available; native test pipeline may sample sweeps randomly when more are indexed.',
        'Static map drivable_area does not mean currently obstacle-free.'
    ]
    (output/'run.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    text=html.escape(json.dumps(report,ensure_ascii=False,indent=2))
    document=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>BEVFusion default checkpoint preview</title>
<style>body{{background:#10151c;color:#e4eaf0;font:16px/1.65 sans-serif;max-width:1500px;margin:25px auto;padding:0 20px}}a{{color:#80c5ff}}img{{width:100%;height:auto;border:1px solid #405060}}pre{{white-space:pre-wrap;word-break:break-word;background:#18212c;padding:16px}}section{{margin:35px 0}}</style>
<h1>BEVFusion default checkpoint inference</h1><p><a href="#zh">中文版 / Chinese below</a> · <a href="run.json">Execution details</a> · <a href="prediction.npz">Probability arrays</a></p>
<p>Sample: {frame['sample_token']} · {frame['scene']}. Loaded the original six-class segmentation checkpoint without training. Pure PyTorch reference operators provide compatibility with the current GPU; this is not a runtime or official benchmark reproduction.</p>
<p>All maps use the same ego-yaw display with front up. Ground-truth-like teacher labels are comparison only and are not network inputs. Drivable map area is not collision-free space.</p>
<section><h2>Drivable area</h2><img src="drivable_bev.png" alt="Probability and thresholded drivable BEV"></section>
<section><h2>Six independent default map layers</h2><img src="all_map_layers.png" alt="Default six classes"></section>
<section><h2>Custom-label comparison (different taxonomy)</h2><img src="comparison.png" alt="Labels, prediction, LiDAR overlay"></section>
<section><h2>Input cameras</h2><img src="cameras.png" alt="Six original input images"></section>
<section id="zh" lang="zh-CN"><h2>中文说明</h2><p>本次直接读取官方六类分割权重，没有训练或替换分类头。使用与当前 GPU 兼容的纯 PyTorch 参考算子推理；稀疏卷积做了独立数值验证，但尚未与原版编译后端进行完整逐层对照，不作为官方精度/速度复现。</p>
<p>上图均重投影到同一个自车 yaw 参考系，车头向上。自定义标签仅作可视化对照，不参与模型输入；其四类定义与官方六类不完全一致，因此没有据此计算准确率。0.5 阈值仅用于预览。模型的可行驶地图区域不表示当前无障碍空间。</p>
<p>绿：可行驶；黄：人行横道；粉：步道；红：停止线；蓝：停车区；白：分隔线。不同层可以重叠。深色区域也可能是模型范围之外或低置信度，不能直接视为已确认不可通行。</p></section>
<details><summary>Full execution report / 完整执行记录</summary><pre>{text}</pre></details></html>'''
    (output/'index.html').write_text(document,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-root',type=Path,default=DEFAULT_EXPORT)
    parser.add_argument('--checkpoint',type=Path,default=PROJECT/'models/bevfusion_checkpoints/bevfusion-seg.pth')
    parser.add_argument('--dataset-root',type=Path,default=Path('/mnt/d/datasets/nuscenes'))
    parser.add_argument('--scene',help='Scene name, e.g. scene-0003 / 指定场景名')
    parser.add_argument('--sample-token')
    parser.add_argument('--sample-index',type=int,default=0,
                        help='Zero-based frame index within --scene, otherwise export order / 场景内从0开始的帧序号')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--sweeps',type=int,default=9)
    parser.add_argument('--threshold',type=float,default=.5)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    start=time.perf_counter()
    torch.set_num_threads(8)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    root=args.export_root.resolve(strict=True)
    dataset=read_json(root/'dataset.json')
    rows=[json.loads(line) for line in (root/dataset['sample_index']).read_text(encoding='utf-8').splitlines() if line.strip()]
    if args.scene:
        available=sorted({item['scene'] for item in rows})
        rows=sorted((item for item in rows if item['scene']==args.scene),
                    key=lambda item:(item['timestamp_us'],item['sample_token']))
        if not rows:
            parser.error(f'Scene {args.scene!r} is not in this export. Available scenes: {", ".join(available)}')
    if args.sample_token:
        matches=[item for item in rows if item['sample_token']==args.sample_token]
        if not matches:
            parser.error('Sample token is not in the selected scene/export')
        row=matches[0]
    else:
        if not 0 <= args.sample_index < len(rows):
            parser.error(f'--sample-index must be between 0 and {len(rows)-1} for the selected scene/export')
        row=rows[args.sample_index]
    print('SELECTED',row['scene'],row['sample_token'],flush=True)
    frame=read_json(root/row['frame'])
    output=args.output_dir or PROJECT/'outputs/bevfusion_default'/time.strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True,exist_ok=False)
    global RUN_OUTPUT
    RUN_OUTPUT=output
    report={'status':'running','checkpoint':str(args.checkpoint.resolve()),'export_root':str(root),
            'sample_token':frame['sample_token'],'scene':frame['scene'],'device':args.device,
            'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0) if args.device=='cuda' else None,
            'backend':'PyTorch reference sparse convolutions + scatter BEV pooling'}
    (output/'run.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('OUTPUT',output,flush=True)
    if args.self_check:
        report['sparse_operator_checks']=test_reference(args.device)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    state=checkpoint.get('state_dict',checkpoint)
    model=NativeBEVFusionSeg(camera_batch_size=1,pool_depth_chunk=16)
    report['dense_load']=model.load_checkpoint(state)
    lidar=ReferenceSparseEncoder()
    prefix='encoders.lidar.backbone.'
    lidar_state={key[len(prefix):]:value for key,value in state.items() if key.startswith(prefix)}
    lidar.load_state_dict(lidar_state,strict=True)
    dense_keys={key for key in state if not key.startswith('encoders.lidar.')}
    if len(dense_keys)+len(lidar_state)!=len(state): raise AssertionError('Unconsumed checkpoint tensor')
    report['loaded_tensor_count']=len(state)
    report['lidar_loaded_tensor_count']=len(lidar_state)
    report['checkpoint_sha256']=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    del checkpoint,state,lidar_state
    model=model.to(args.device).eval()
    lidar=lidar.to(args.device).eval()
    if args.self_check:
        from bevfusion_native_camera import _validate_torchvision_swin, _validate_lss
        with torch.inference_mode():
            report['swin_operator_checks']=_validate_torchvision_swin(model,args.device)
            report['lss_operator_checks']=_validate_lss(model,args.device)
    images,camera2lidar,intrinsics,augmentation,originals=prepare_images(root,frame,args.device)
    points,current,sweep_details=load_sweeps(root,frame,args.dataset_root,args.sweeps)
    report['sweeps_requested']=args.sweeps
    report['sweep_details']=sweep_details
    report['point_count']=len(points)
    print('INPUT',len(points),'points',len(originals),'cameras',flush=True)
    features,coords=hard_voxel_mean(points)
    report['voxel_count']=len(coords)
    with torch.inference_mode():
        print('LIDAR START',len(coords),flush=True)
        begin=time.perf_counter()
        lidar_features=lidar(torch.tensor(features,dtype=torch.float32,device=args.device),
                             torch.tensor(coords,dtype=torch.long,device=args.device))
        if args.device=='cuda': torch.cuda.synchronize()
        report['lidar_seconds']=time.perf_counter()-begin
        print('LIDAR DONE',tuple(lidar_features.shape),report['lidar_seconds'],flush=True)
        del lidar
        begin=time.perf_counter()
        print('CAMERA START',flush=True)
        camera_features=model.extract_camera_features(images,camera2lidar,intrinsics,augmentation,
                                                       torch.eye(4,device=args.device)[None])
        if args.device=='cuda': torch.cuda.synchronize()
        report['camera_seconds']=time.perf_counter()-begin
        print('CAMERA DONE',tuple(camera_features.shape),report['camera_seconds'],flush=True)
        probabilities=model.fuse_and_decode(camera_features,lidar_features)
        if not torch.isfinite(probabilities).all(): raise ValueError('Nonfinite prediction')
        report['status']='completed'
        report['elapsed_seconds_before_render']=time.perf_counter()-start
        if args.device=='cuda': report['peak_gpu_memory_gib']=torch.cuda.max_memory_allocated()/1024**3
        make_outputs(output,root,frame,probabilities,originals,current,report,args.threshold)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    print('REPORT',output/'index.html',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        if RUN_OUTPUT is not None:
            report_path=RUN_OUTPUT/'run.json'
            failed=read_json(report_path) if report_path.exists() else {}
            failed.update(status='failed',error=f'{type(error).__name__}: {error}')
            report_path.write_text(json.dumps(failed,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise
