"""Inference-only sparse convolution reference backend for the legacy checkpoint.
Uses PyTorch CUDA gather/GEMM and preserves legacy [kx,ky,kz,in,out] weights.
No third-party sparse extensions, and no modification of upstream sources.
"""
from dataclasses import dataclass, field
from itertools import product
import time
import torch
from torch import nn
from torch.nn import functional as F


def triple(value):
    return (value,) * 3 if isinstance(value, int) else tuple(value)


def keys(coords, shape):
    return (coords[:, 0] * shape[1] + coords[:, 1]) * shape[2] + coords[:, 2]


@dataclass
class SparseState:
    features: torch.Tensor
    coords: torch.Tensor
    shape: tuple
    cache: dict = field(default_factory=dict)

    def replace(self, values):
        return SparseState(values, self.coords, self.shape, self.cache)


class ReferenceSparseConv(nn.Module):
    def __init__(self, cin, cout, kernel=3, stride=1, padding=0, subm=False):
        super().__init__()
        self.kernel, self.stride, self.padding = triple(kernel), triple(stride), triple(padding)
        self.subm = subm
        self.weight = nn.Parameter(torch.empty(*self.kernel, cin, cout))

    def forward(self, state):
        device = state.features.device
        stride = torch.tensor(self.stride, device=device)
        # Legacy submanifold conv fixes the centre at kernel//2, independent of declared padding.
        pad_tuple = tuple(k // 2 for k in self.kernel) if self.subm else self.padding
        padding = torch.tensor(pad_tuple, device=device)
        offsets = list(product(*(range(k) for k in self.kernel)))
        cache_key = (self.kernel, self.stride, pad_tuple, self.subm)
        if self.subm and cache_key in state.cache:
            out_coords, out_shape, pairs = state.cache[cache_key]
        else:
            in_shape = state.shape
            if self.subm:
                out_coords, out_shape = state.coords, in_shape
            else:
                out_shape = tuple((s + 2*p - k)//st + 1 for s,p,k,st in zip(in_shape,self.padding,self.kernel,self.stride))
                candidates = []
                shape_tensor = torch.tensor(out_shape,device=device)
                for offset in offsets:
                    numerator = state.coords + padding - torch.tensor(offset,device=device)
                    valid = (numerator.remainder(stride) == 0).all(1)
                    co = numerator.div(stride, rounding_mode='floor')
                    valid &= ((co >= 0) & (co < shape_tensor)).all(1)
                    candidates.append(co[valid])
                joined = torch.cat(candidates)
                unique_keys = torch.unique(keys(joined,out_shape), sorted=True)
                x = unique_keys // (out_shape[1]*out_shape[2])
                y = unique_keys // out_shape[2] % out_shape[1]
                z = unique_keys % out_shape[2]
                out_coords = torch.stack((x,y,z),1)
            in_keys = keys(state.coords,in_shape)
            sorted_keys, permutation = in_keys.sort()
            pairs=[]
            in_bounds = torch.tensor(in_shape,device=device)
            for offset in offsets:
                query = out_coords * stride - padding + torch.tensor(offset,device=device)
                valid = ((query >= 0) & (query < in_bounds)).all(1)
                query_keys = keys(query,in_shape)
                index = torch.searchsorted(sorted_keys,query_keys).clamp_max(len(sorted_keys)-1)
                valid &= sorted_keys[index] == query_keys
                out_index = valid.nonzero().flatten()
                in_index = permutation[index[valid]]
                pairs.append((out_index,in_index))
            if self.subm:
                state.cache[cache_key] = (out_coords,out_shape,pairs)
        result = torch.zeros((len(out_coords),self.weight.shape[-1]),device=device,dtype=state.features.dtype)
        for offset,(out_index,in_index) in zip(offsets,pairs):
            result[out_index] += state.features[in_index] @ self.weight[offset]
        return SparseState(result,out_coords,out_shape,state.cache if self.subm else {})


class SparseSequence(nn.Sequential):
    def forward(self,state):
        for module in self:
            if isinstance(module,(ReferenceSparseConv,SparseBlock,SparseSequence)):
                state=module(state)
            else:
                state=state.replace(module(state.features))
        return state


class SparseBlock(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.conv1=ReferenceSparseConv(channels,channels,3,padding=1,subm=True)
        self.bn1=nn.BatchNorm1d(channels,eps=1e-3,momentum=0.01)
        self.conv2=ReferenceSparseConv(channels,channels,3,padding=1,subm=True)
        self.bn2=nn.BatchNorm1d(channels,eps=1e-3,momentum=0.01)

    def forward(self,state):
        x=self.conv1(state)
        x=x.replace(F.relu(self.bn1(x.features)))
        x=self.conv2(x)
        return x.replace(F.relu(self.bn2(x.features)+state.features))


def convmodule(cin,cout,kernel=3,stride=1,padding=0,subm=False):
    return SparseSequence(ReferenceSparseConv(cin,cout,kernel,stride,padding,subm),
                          nn.BatchNorm1d(cout,eps=1e-3,momentum=0.01), nn.ReLU())


class ReferenceSparseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_input=convmodule(5,16,padding=1,subm=True)
        self.encoder_layers=SparseSequence()
        for index,channels in enumerate((16,32,64,128)):
            blocks=[SparseBlock(channels),SparseBlock(channels)]
            if index<3:
                blocks.append(convmodule(channels,channels*2,stride=2,padding=(1,1,0) if index==2 else 1))
            self.encoder_layers.add_module(f'encoder_layer{index+1}',SparseSequence(*blocks))
        self.conv_out=convmodule(128,128,kernel=(1,1,3),stride=(1,1,2))

    def forward(self,features,coords,verbose=True):
        state=SparseState(features,coords.long(),(1024,1024,41))
        start=time.perf_counter()
        state=self.conv_input(state)
        if verbose: print('SPARSE input',len(state.coords),flush=True)
        for name,layer in self.encoder_layers.named_children():
            state=layer(state)
            if verbose: print('SPARSE',name,len(state.coords),state.shape,round(time.perf_counter()-start,2),flush=True)
        state=self.conv_out(state)
        flat=keys(state.coords,state.shape)
        dense=state.features.new_zeros((state.shape[0]*state.shape[1]*state.shape[2],128))
        dense[flat]=state.features
        dense=dense.view(*state.shape,128).permute(3,2,0,1).contiguous()
        return dense.reshape(1,256,state.shape[0],state.shape[1])


def hard_voxel_mean(points,max_points=10,max_voxels=120000):
    """Original point order determines first max_points per voxel; coordinates stay XYZ."""
    import numpy as np
    size=np.array([.1,.1,.2],np.float32)
    lower=np.array([-51.2,-51.2,-5],np.float32)
    shape=np.array([1024,1024,40])
    coord=np.floor((points[:,:3]-lower)/size).astype(np.int64)
    valid=((coord>=0)&(coord<shape)).all(1)
    points,coord=points[valid],coord[valid]
    key=(coord[:,0]*1024+coord[:,1])*41+coord[:,2]
    _,first,inverse=np.unique(key,return_index=True,return_inverse=True)
    # Keep voxels in first-occurrence order, as in deterministic hard voxelization.
    voxel_order=np.argsort(first)[:max_voxels]
    remap=np.full(len(first),-1,np.int64)
    remap[voxel_order]=np.arange(len(voxel_order))
    voxel_id=remap[inverse]
    valid=voxel_id>=0
    points,voxel_id=points[valid],voxel_id[valid]
    order=np.argsort(voxel_id,kind='stable')
    sorted_id=voxel_id[order]
    start=np.r_[0,np.flatnonzero(np.diff(sorted_id))+1]
    rank=np.arange(len(order))-np.repeat(start,np.diff(np.r_[start,len(order)]))
    keep=order[rank<max_points]
    sums=np.zeros((len(voxel_order),5),np.float32)
    counts=np.zeros(len(voxel_order),np.int32)
    np.add.at(sums,voxel_id[keep],points[keep])
    np.add.at(counts,voxel_id[keep],1)
    return sums/counts[:,None],coord[first[voxel_order]]


def test_reference(device='cuda'):
    """Check values and active coordinates against dense PyTorch conv3d."""
    torch.manual_seed(3)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    report=[]
    for subm,kernel,stride,padding in [(True,3,1,0),(False,3,2,1),(False,(1,1,3),(1,1,2),0),(False,3,2,(1,1,0))]:
        shape=(7,8,9)
        coords=torch.cartesian_prod(*(torch.arange(n,device=device) for n in shape))
        coords=coords[torch.rand(len(coords),device=device)<.2]
        feat=torch.randn(len(coords),3,device=device)
        module=ReferenceSparseConv(3,4,kernel,stride,padding,subm).to(device)
        nn.init.normal_(module.weight)
        result=module(SparseState(feat,coords,shape))
        dense=torch.zeros((1,3,*shape),device=device)
        dense[0,:,coords[:,0],coords[:,1],coords[:,2]]=feat.T
        effective_pad=tuple(k//2 for k in triple(kernel)) if subm else padding
        expected=F.conv3d(dense,module.weight.permute(4,3,0,1,2),stride=stride,padding=effective_pad)
        sample=expected[0,:,result.coords[:,0],result.coords[:,1],result.coords[:,2]].T
        error=float((sample-result.features).abs().max().item())
        if not torch.allclose(sample,result.features,rtol=1e-4,atol=2e-5):
            raise AssertionError(f'Sparse/dense mismatch: {error}')
        occupancy=torch.zeros((1,1,*shape),device=device)
        occupancy[0,0,coords[:,0],coords[:,1],coords[:,2]]=1
        if not subm:
            active=F.conv3d(occupancy,torch.ones((1,1,*triple(kernel)),device=device),stride=stride,padding=padding)[0,0]>0
            actual=torch.zeros_like(active)
            actual[result.coords[:,0],result.coords[:,1],result.coords[:,2]]=True
            if not torch.equal(active,actual): raise AssertionError('Active coordinate mismatch')
        report.append({'submanifold':subm,'kernel':kernel,'stride':stride,'padding':padding,'max_abs_error':error,'active_sites':len(result.coords)})
    return report


if __name__=='__main__':
    import json
    print(json.dumps(test_reference(),indent=2))
