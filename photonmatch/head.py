"""Target-end isotropic variance in release-pixel units, predicted from frozen LL fields."""
import torch
from torch import nn
from torch.nn import functional as F


class ScalarRiskHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Linear(35,32)
        self.output=nn.Linear(32,1)
        nn.init.zeros_(self.output.weight)
        nn.init.constant_(self.output.bias,-2.)

    def forward(self,nodes):
        return F.softplus(self.output(F.relu(self.hidden(nodes)))).squeeze(-1)


def run_ll(model,a,b):
    captured=[]
    def capture(_,args):
        z=args[0]
        if z.shape[-2:]==(1280,1280):
            assert z.shape[:2]==(1,32)
            captured.append(z.detach())
    handle=model.refiners['1'].warp_head.register_forward_pre_hook(capture)
    try:
        pred=model.match(a,b)
    finally:
        handle.remove()
    assert len(captured)==2
    return pred,dict(zip(('AB','BA'),captured))


def cell_features(hidden,precision,x,y):
    z=hidden[0].permute(1,2,0)[y,x].float()
    p=precision[0,y,x].reshape(*x.shape,2,2).float()
    px=p[...,0,0].clamp_min(1.e-12)
    py=p[...,1,1].clamp_min(1.e-12)
    cor=(p[...,0,1]/(px*py).sqrt()).clamp(-1,1)
    return torch.cat([z,torch.stack([px.log(),cor,py.log()],dim=-1)],dim=-1)


def gather_features(hidden,precision,queries_norm):
    """Gather four lattice sites and weights, using native bilinear zero padding."""
    h,w=hidden.shape[-2:]
    assert queries_norm.ndim==2 and queries_norm.shape[1]==2 and precision.shape[1:3]==(h,w)
    u,v=queries_norm.float().unbind(-1)
    x=((u+1)*w-1)*.5
    y=((v+1)*h-1)*.5
    x0=x.floor().long();y0=y.floor().long()
    a=x-x0;b=y-y0
    xs=torch.stack((x0,x0+1,x0,x0+1),dim=1)
    ys=torch.stack((y0,y0,y0+1,y0+1),dim=1)
    valid=(xs>=0)&(xs<w)&(ys>=0)&(ys<h)
    weights=torch.stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b),dim=1)*valid
    return cell_features(hidden,precision,xs.clamp(0,w-1),ys.clamp(0,h-1)),weights


def predict_nodes(head,nodes,weights):
    return (head(nodes)*weights).sum(-1)


def predict_endpoints(head,pred,hidden,ids):
    """Original native ID selects the exact source cell and target lookup in the other direction."""
    shape=ids.shape
    ids=ids.reshape(-1)
    h,w=pred['warp_AB'].shape[1:3]
    outputs=[torch.empty_like(ids,dtype=torch.float32) for _ in range(2)]
    for direction,reverse,direct_end,mask in [('AB','BA',1,ids<h*w),('BA','AB',0,ids>=h*w)]:
        ix=ids[mask]%(h*w)
        y=ix//w;x=ix%w
        features=cell_features(hidden[direction],pred['precision_'+direction],x,y)
        outputs[direct_end][mask]=head(features)
        uv=pred['warp_'+direction][0,y,x]
        nodes,weights=gather_features(hidden[reverse],pred['precision_'+reverse],uv)
        outputs[1-direct_end][mask]=predict_nodes(head,nodes,weights)
    return tuple(t.reshape(shape) for t in outputs)
