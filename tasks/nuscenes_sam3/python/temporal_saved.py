"""Saved-neighbor image evidence for optional temporal point relabeling.
中文：读取同场景直接前后关键帧的图像语义，邻帧点云只作为深度证据。
"""
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tasks.flat_ground.python.geometry import pose_matrix
from tasks.nuscenes_sam3.python.semantic_schema import saved_schema
from tasks.nuscenes_sam3.python.temporal_semantics import fill_unassigned_from_images,validate_temporal


class SavedTemporalRelabeler:
    def __init__(self,dataset,lidars,sources,names,config,input_dir):
        self.dataset=dataset
        self.lidars=lidars
        self.sources={row['sample']['token']:Path(row['path']) for row in sources}
        self.names=names
        self.config=validate_temporal(config)
        self.input_dir=Path(input_dir)
        self.cache=OrderedDict()

    def _neighbor(self,token):
        if token in self.cache:
            value=self.cache.pop(token);self.cache[token]=value
            return value
        sample=self.dataset.tables['sample'][token]
        source=self.sources.get(token,self.input_dir/'temporal_context'/token)
        if not source.is_dir():return None,'missing_saved_neighbor_masks'
        names,_=saved_schema(source,allow_legacy=False)
        if names!=self.names:raise ValueError('Temporal neighbor taxonomy mismatch')
        scan=self.lidars.get(token)
        if scan is None:return None,'missing_neighbor_lidar_record'
        lidar_path=self.dataset.root/scan['filename']
        if not lidar_path.is_file():return None,'missing_neighbor_lidar_file'
        calibration=self.dataset.tables['calibrated_sensor'][scan['calibrated_sensor_token']]
        ego=self.dataset.tables['ego_pose'][scan['ego_pose_token']]
        transform=pose_matrix(ego)@pose_matrix(calibration)
        raw=np.fromfile(lidar_path,dtype=np.float32)
        if raw.size%5:raise ValueError('Neighbor LiDAR file does not contain five float32 fields')
        xyz=raw.reshape(-1,5)[:,:3].astype(np.float64)
        world=xyz@transform[:3,:3].T+transform[:3,3]
        camera_rows=[]
        skipped=[]
        channels=self.dataset.channels.get(token,{})
        for name,record in channels.items():
            image_path=self.dataset.root/record['filename']
            mask_path=source/'cameras'/f'{name}_class_ids.png'
            meta_path=source/'cameras'/f'{name}_source.json'
            if not image_path.is_file() or not mask_path.is_file() or not meta_path.is_file():
                skipped.append({'camera':name,'reason':'missing_image_or_saved_mask'});continue
            meta=json.loads(meta_path.read_text(encoding='utf-8'))
            if meta.get('sample_token')!=token or meta.get('camera_token')!=record['token']:
                raise ValueError('Temporal saved image/mask identity mismatch')
            with Image.open(mask_path) as image:mask=np.asarray(image).copy()
            with Image.open(image_path) as image:size=image.size
            if mask.dtype!=np.uint8 or mask.shape!=(size[1],size[0]) or not np.isin(mask,list(self.names)).all():
                raise ValueError('Temporal mask shape/type/taxonomy mismatch')
            cam_cal=self.dataset.tables['calibrated_sensor'][record['calibrated_sensor_token']]
            cam_ego=self.dataset.tables['ego_pose'][record['ego_pose_token']]
            camera_rows.append({'camera':name,'camera_token':record['token'],'timestamp':int(record['timestamp']),
                                'camera_to_global':pose_matrix(cam_ego)@pose_matrix(cam_cal),
                                'intrinsic':np.asarray(cam_cal['camera_intrinsic'],np.float64),'mask':mask,
                                'mask_path':str(mask_path),'image_path':str(image_path)})
        value=({'sample_token':token,'scene_token':sample['scene_token'],'timestamp':int(scan['timestamp']),
                'xyz_global':world,'cameras':camera_rows,'skipped_cameras':skipped},None)
        self.cache[token]=value
        while len(self.cache)>3:self.cache.popitem(last=False)
        return value

    def fill(self,sample,xyz,prediction,lidar_to_global,timestamp):
        neighbors=[]
        skipped=[]
        for direction,offset in (('prev',-1),('next',1)):
            token=sample.get(direction,'')
            if not token:
                skipped.append({'direction':direction,'reason':'scene_boundary'});continue
            other=self.dataset.tables['sample'].get(token)
            if other is None or other['scene_token']!=sample['scene_token']:
                skipped.append({'direction':direction,'sample_token':token,'reason':'not_same_scene'});continue
            if abs(int(other['timestamp'])-int(timestamp))>self.config['max_time_gap']*1e6:
                skipped.append({'direction':direction,'sample_token':token,'reason':'time_gap'});continue
            neighbor,reason=self._neighbor(token)
            if neighbor is None:
                skipped.append({'direction':direction,'sample_token':token,'reason':reason});continue
            neighbors.append({**neighbor,'offset':offset})
        result=fill_unassigned_from_images(xyz,prediction,lidar_to_global,int(timestamp),neighbors,len(self.names),self.config)
        result['metadata']['skipped_neighbors']=skipped
        result['metadata']['requested_directions']=['prev','next']
        result['metadata']['instance_policy']='Semantic evidence only; no current-frame instance or tracking IDs fabricated.'
        result['metadata']['mask_policy']='Only original saved neighbor image masks; no recursive temporal propagation.'
        return result


def save_temporal_result(output,result,original,xyz=None,names=None):
    from shared.python.runtime import save_json
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    arrays={key:value for key,value in result.items() if isinstance(value,np.ndarray)}
    arrays['original_prediction']=np.asarray(original).copy()
    np.savez_compressed(output/'temporal_relabel.npz',**arrays)
    save_json(output/'temporal_relabel.json',{'metadata':result['metadata'],'sources':result['sources']})
    if xyz is not None and names is not None:
        from PIL import ImageDraw
        from tasks.nuscenes_sam3.python.semantic_schema import palette_for
        xyz=np.asarray(xyz)
        before=np.asarray(original)
        after=result['prediction']
        palette=palette_for(names)
        size=600
        canvas=Image.new('RGB',(size*3,size+80),(18,25,35))
        draw=ImageDraw.Draw(canvas)
        pixels=np.column_stack((np.floor((xyz[:,0]+50)*6),np.floor((50-xyz[:,1])*6))).astype(int)
        inside=((pixels>=0)&(pixels<size)).all(1)
        titles=['Original assignments','After adjacent-image relabeling','New labels only (+Y front UP)']
        for panel,title in enumerate(titles):
            draw.text((panel*size+10,12),title,fill='white')
            for index in np.flatnonzero(inside):
                x,y=pixels[index]
                if panel==2:
                    rgb=tuple(int(v) for v in palette[after[index]]) if result['filled_mask'][index] else (55,65,80)
                else:
                    label=before[index] if panel==0 else after[index]
                    rgb=tuple(int(v) for v in palette[label]) if label else (80,90,105)
                draw.point((int(x)+panel*size,int(y)+40),fill=rgb)
        draw.text((10,size+53),f"Newly assigned: {int(result['filled_mask'].sum())}; conflicts left unknown: {int(result['conflict_mask'].sum())}; original assigned labels unchanged",fill='white')
        canvas.save(output/'comparison.png')
        (output/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Temporal image relabeling</title><style>body{background:#121923;color:#eef;font:16px/1.6 sans-serif;margin:25px}img{width:100%}a{color:#8cf}</style><h1>Adjacent-image semantic relabeling</h1><a href="#zh">中文说明</a><p>Only originally unassigned current-frame points receive labels sampled from adjacent camera images. Original positions and assigned semantics are unchanged. Neighbor LiDAR supplies depth checks only.</p><img src="comparison.png"><p><a href="temporal_relabel.json">Source and statistics</a> · <a href="temporal_relabel.npz">Point-aligned arrays</a></p><section id="zh"><h2>邻帧图像语义补标</h2><p>从左至右：原标签、补标后、仅新增标签。+Y车头朝上。只补原始未分配点；邻帧原始LiDAR仅作深度检查，语义来自邻帧相机分割。类别冲突保持未知；动态物体未作运动补偿。</p></section></html>',encoding='utf-8')
