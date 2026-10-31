import importlib.util
from pathlib import Path
import torch
p=Path('/mnt/d/model_zoo/bevfusion/bevfusion-seg.pth')
c=torch.load(p,map_location='cpu',weights_only=False)
print('TOP',list(c))
print('META',c.get('meta'))
s=c.get('state_dict',c)
for k,v in s.items():
    print(k,tuple(v.shape) if hasattr(v,'shape') else type(v))
print('RUNTIME',torch.__version__,torch.cuda.get_device_name(0))
for k in ['torchvision','spconv','cumm','mmcv','mmdet','timm','yaml','scipy','PIL']:
    print('PACKAGE',k,importlib.util.find_spec(k) is not None)
