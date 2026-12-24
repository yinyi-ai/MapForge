"""Train the small paired model on local polygon labels. No downloads."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from wmtsdl.roofnet import channels,align,blur,sigmoid

rng=np.random.default_rng(306)


def sample(a,b,labels,full=False):
    x,y,valid=align(a,b)
    fx,fy=channels(x),channels(y)
    groups=[]
    for tag,F,G in [(1,fx,fy),(2,fy,fx)]:
        mask=labels==tag
        inside=blur(mask.astype(np.uint8)*255,2)>242
        nearby=blur(mask.astype(np.uint8)*255,6)>0
        def take(zone,n,weight):
            ix=np.flatnonzero(zone&valid)
            if not len(ix):return
            chosen=rng.choice(ix,min(len(ix),n),replace=False)
            i,j=np.unravel_index(chosen,mask.shape)
            groups.append((np.column_stack([F[i,j],G[i,j]]),np.column_stack((mask[i,j],inside[i,j])),np.full(len(i),weight)))
        take(mask,550 if full else 6500,1.)
        take((labels==3)|(labels==3-tag),650 if full else 5500,1.)
        take((labels==0)&nearby,450 if full else 3500,1 if full else .45)
        # Manual scenes are incomplete. Sample weak background separately.
        take((labels==0)&~nearby,800 if full else 12500,.85 if full else .38)
    return groups


def synthetic(a):
    h,w=a.shape[:2]
    x,y=rng.integers([0,0],[w-150,h-150])
    ref=a[y:y+150,x:x+150].copy()
    labels=np.zeros((150,150),np.uint8)
    new=ref.copy()
    angle=rng.uniform(-1.55,1.55)
    v,u=np.mgrid[-75:75,-75:75]
    X=u*np.cos(angle)-v*np.sin(angle)
    Y=v*np.cos(angle)+u*np.sin(angle)
    L=rng.uniform(18,60);W=rng.uniform(6,min(L,37))
    roof=(abs(X)<L)&(abs(Y)<W)
    shade=np.roll(roof,(rng.integers(-11,-3),rng.integers(-6,6)),axis=(0,1))&~roof
    new[shade,:3]=new[shade,:3]*rng.uniform(.4,.72)
    base=rng.choice([[206,211,212],[119,143,162],[214,222,235],[165,134,126],[167,180,194],[246,250,250],[90,134,180]])
    tone=np.array(base)+rng.uniform(-15,15)
    new[roof,:3]=np.clip(tone+rng.normal(0,6,(roof.sum(),1))+np.sign(Y[roof,None])*rng.uniform(2,19),0,255)
    labels[roof]=1
    new[:,:,:3]=np.clip(new[:,:,:3].astype(float)*rng.uniform(.93,1.07,3)+rng.uniform(-7,7),0,255)
    return ref,new,labels


def train(root,exclude,dst,epochs):
    def read(f):return json.loads(f.read_text("utf-8-sig"))
    files=sorted(root.glob("*/labels.json"),key=lambda f:read(f)["updated"])
    rows=[]
    for i,f in enumerate(files,1):
        if i in exclude:continue
        data=read(f)
        a,b=(np.asarray(Image.open(f.parent/(key+'.png')).convert("RGBA")) for key in "AB")
        if min(a.shape[:2])<151:continue
        mask=Image.new('L',a.shape[1::-1])
        draw=ImageDraw.Draw(mask)
        for box in data['boxes']:
            cls={'gain':1,'loss':2,'unchanged':3,'ignore':4}[box['class']]
            if 'polygon' in box:draw.polygon(list(map(tuple,box['polygon'])),fill=cls)
            else:draw.rectangle(box['xyxy'],fill=cls)
        rows.extend(sample(a,b,np.array(mask)))
        for _ in range(9):rows.extend(sample(*synthetic(a),full=True))
        print('scene',i,len(data['boxes']),flush=True)
    if not rows:raise ValueError("未找到有效训练面")
    x,y,weights=[np.concatenate(t).astype(np.float32) for t in zip(*rows)]
    mu=x.mean(0);scale=1/np.maximum(x.std(0),5)
    x=np.clip((x-mu)*scale,-5,5)
    p=[]
    for m,n in [(x.shape[1],36),(36,16),(16,2)]:
        p.extend([rng.normal(0,np.sqrt(2/m),(m,n)).astype(np.float32),np.zeros(n,np.float32)])
    m1=[np.zeros_like(w) for w in p];m2=[np.zeros_like(w) for w in p]
    w1,b1,w2,b2,w3,b3=p
    it=0
    for epoch in range(epochs):
        ids=rng.permutation(len(x))
        for start in range(0,len(ids),1024):
            ix=ids[start:start+1024]
            z=x[ix]
            h1=np.maximum(0,z@w1+b1)
            h2=np.maximum(0,h1@w2+b2)
            out=sigmoid(h2@w3+b3)
            d=(out-y[ix])*weights[ix,None]/len(ix)
            d2=(d@w3.T)*(h2>0)
            d1=(d2@w2.T)*(h1>0)
            it+=1
            for k,g in enumerate((z.T@d1,d1.sum(0),h1.T@d2,d2.sum(0),h2.T@d,d.sum(0))):
                m1[k]=.9*m1[k]+.1*g
                m2[k]=.999*m2[k]+.001*g*g
                rate=.003 if epoch<epochs*.7 else .001
                p[k]-=rate*(m1[k]/(1-.9**it))/(np.sqrt(m2[k]/(1-.999**it))+1e-7)
    np.savez(dst,mean=mu,scale=scale,w1=w1,b1=b1,w2=w2,b2=b2,w3=w3,b3=b3)
    print('pixels',len(x),'epochs',epochs,'saved',dst)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('samples',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--exclude',type=int,nargs='*',default=[])
    parser.add_argument('--epochs',type=int,default=23)
    args=parser.parse_args()
    train(args.samples,args.exclude,args.output,args.epochs)
