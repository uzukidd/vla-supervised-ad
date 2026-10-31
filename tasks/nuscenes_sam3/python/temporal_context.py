"""Generate only missing adjacent-camera masks for offline temporal relabeling.
No extra target frames are exported and no neighbor semantics are recursively filled.
中文：只补生成直接前后关键帧的图像语义，独立context目录，不扩展输出帧数。
"""
from pathlib import Path

from PIL import Image

from shared.python.runtime import save_json
from tasks.flat_ground.python.project_semantics import CameraFrames
from tasks.nuscenes_sam3.python.temporal_semantics import validate_temporal


def generate_temporal_context(dataset_dir,version,selected_tokens,completed,output,segmenter,categories,names,config,dataset=None):
    config=validate_temporal(config)
    if not config['enabled']:return {'enabled':False,'generated_samples':0}
    from tasks.nuscenes_sam3.python.six_class import RiderMask
    if dataset is None:
        dataset=CameraFrames(dataset_dir,version)
    elif hasattr(dataset,'_tables'):
        dataset=CameraFrames.from_dataset(dataset)
    output=Path(output)
    selected=set(selected_tokens)
    needed={}
    report={'enabled':True,'generated_samples':0,'generated_cameras':0,'neighbors':[],
            'note':'Adjacent-image masks are context only; target frame selection is unchanged.'}
    for token in selected_tokens:
        sample=dataset.tables['sample'][token]
        for direction in ('prev','next'):
            adjacent=sample.get(direction,'')
            if not adjacent or adjacent in selected:continue
            other=dataset.tables['sample'].get(adjacent)
            if other is None or other['scene_token']!=sample['scene_token']:continue
            if abs(int(other['timestamp'])-int(sample['timestamp']))>config['max_time_gap']*1e6:continue
            needed[adjacent]=other
    for token,sample in sorted(needed.items(),key=lambda item:(item[1]['scene_token'],item[1]['timestamp'])):
        destination=output/'temporal_context'/token
        camera_dir=destination/'cameras'
        row={'sample_token':token,'generated_cameras':[],'skipped_cameras':[]}
        channels=dataset.channels.get(token,{})
        for name,record in channels.items():
            path=dataset.root/record['filename']
            if not path.is_file():
                row['skipped_cameras'].append({'camera':name,'reason':'missing_image'});continue
            camera_dir.mkdir(parents=True,exist_ok=True)
            with Image.open(path) as source:image=source.convert('RGB')
            rider=RiderMask((image.height,image.width),names)
            prediction,instances=segmenter.predict(image,categories,instance_callback=rider)
            prediction=rider.apply(prediction)
            Image.fromarray(prediction).save(camera_dir/f'{name}_class_ids.png')
            save_json(camera_dir/f'{name}_source.json',{'sample_token':token,'camera_token':record['token'],
                                                     'image_path':str(path),'context_only':True})
            save_json(camera_dir/f'{name}_instances.json',instances)
            row['generated_cameras'].append(name)
            report['generated_cameras']+=1
            print(f'TEMPORAL_CONTEXT {token} {name}',flush=True)
        if row['generated_cameras']:
            save_json(destination/'classes.json',[{'id':cid,'name':name} for cid,name in names.items()])
            report['generated_samples']+=1
        report['neighbors'].append(row)
    save_json(output/'temporal_context.json',report)
    return report
