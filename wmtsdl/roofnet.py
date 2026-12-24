"""Paired, direction-shared roof segmentation network. Pure NumPy CPU inference."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .change import blur,light,align

WEIGHTS=Path(__file__).with_name("roofs_v1.npz")


def channels(im):
    y=light(im)
    smooth=blur(im,1).astype(np.int16)
    r,g,b=smooth.transpose(2,0,1)
    z=y.astype(np.int16)
    feats=[z,b-r,g-(b+r)//2]
    grad=np.zeros_like(z)
    grad[:,1:-1]=abs(z[:,2:]-z[:,:-2])
    grad[1:-1]=np.maximum(grad[1:-1],abs(z[2:]-z[:-2]))
    edge=grad.astype(np.uint8)
    shadow=(y<103).astype(np.uint8)*255
    for radius in (2,7,17):
        mean=blur(y,radius).astype(np.int16)
        feats.extend((mean,z-mean,blur(edge,radius),blur(shadow,radius)))
    # Direction-independent contrast on opposite sides, from narrow sheds
    # through large warehouses. No wrapping at a frame edge.
    for d in (4,13):
        u=blur(y,d//3).astype(np.int16)
        pad=np.pad(u,d,mode="edge")
        around=np.stack([pad[d:-d,:-2*d],pad[d:-d,2*d:],pad[:-2*d,d:-d],pad[2*d:,d:-d]])
        feats.extend((u-around.min(0),u-around.max(0)))
    return np.stack(feats,axis=2).astype(np.float32)


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-22,22)))


@lru_cache(maxsize=1)
def model():
    try:
        with np.load(WEIGHTS,allow_pickle=False) as f:
            args=tuple(f[key] for key in ('mean','scale','w1','b1','w2','b2','w3','b3'))
        if tuple(t.shape for t in args)!=((38,),(38,),(38,36),(36,),(36,16),(16,),(16,2),(2,)):
            raise ValueError('shape')
        if not all(np.isfinite(t).all() for t in args):raise ValueError('weights')
        return args
    except (ValueError,KeyError,OSError) as exc:
        raise ValueError("实例分割模型无法读取，请检查程序目录中的 roofs_v1.npz") from exc


def predict(a,b):
    mean,scale,w1,b1,w2,b2,w3,b3=model()
    x=np.concatenate((a,b),axis=1)
    x-=mean
    x*=scale
    np.clip(x,-5,5,out=x)
    z=x@w1+b1
    np.maximum(z,0,out=z)
    z=z@w2+b2
    np.maximum(z,0,out=z)
    return sigmoid(z@w3+b3)


def probabilities(x,y,valid):
    out=np.zeros((*valid.shape,2),np.uint8)
    if valid.any() and not np.array_equal(x,y):
        a0,b0=channels(x),channels(y)
        delta=abs(a0[:,:,:3]-b0[:,:,:3]).max(2)
        signal=blur(np.minimum(delta,255).astype(np.uint8),3)
        use=valid&(signal>=9)
        if not valid.all():use&=blur(valid.astype(np.uint8)*255,4)==255
        A=a0[use];B=b0[use]
        for k,(before,after) in enumerate(((A,B),(B,A))):
            values=np.empty(len(A),np.uint8)
            for start in range(0,len(A),32768):
                sl=slice(start,start+32768)
                # One head learns the full mask, the other its eroded core.
                prob=predict(before[sl],after[sl])
                values[sl]=np.rint((.56*prob[:,0]+.44*prob[:,1])*254).astype(np.uint8)
            out[:,:,k][use]=values
    out[~valid]=255
    return out
