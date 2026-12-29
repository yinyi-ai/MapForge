"""Remove repeated translucent light marks without copying neighbouring objects."""
from dataclasses import dataclass
import numpy as np


def locate(folded, drop=8., box_size=(128,128)):
    # A peak near a period boundary can belong to both ends of the folded
    # array. Find a dense cluster before measuring its circular extent.
    H,W=folded.shape
    w,h=box_size
    if W<w or H<h:
        raise ValueError("水印周期小于检测窗口")
    bg=np.median(folded)
    threshold=max(float(drop),bg+3.,np.percentile(folded,min(99.94,100-4800/(W*H))))
    yy,xx=np.nonzero(folded>=threshold)
    if len(xx)<16 or len(xx)>W*H*.1:
        raise RuntimeError("缺少稳定的重复亮笔画")
    def delta(v,center,period):
        return (v-center+period//2)%period-period//2
    indices=np.linspace(0,len(xx)-1,min(128,len(xx)),dtype=int)
    density=[np.count_nonzero((abs(delta(xx,xx[i],W))<=w//2)&
                              (abs(delta(yy,yy[i],H))<=h//2)) for i in indices]
    i=indices[np.argmax(density)]
    u,v=delta(xx,xx[i],W),delta(yy,yy[i],H)
    keep=(abs(u)<w*.7)&(abs(v)<h*.7)
    if keep.sum()<16:
        raise RuntimeError("未找到集中分布的水印笔画")
    def origin(points,anchor,period,size):
        low,high=np.percentile(points[keep],[1,99])
        center=round(anchor+(low+high)/2)%period
        start=center-size//2
        if start+size>period:
            start-=period
        if -5<=start<0:
            start=0
        if -size<start<=-size+5:
            start=period-size
        return int(start)
    x=origin(u,xx[i],W,w)
    y=origin(v,yy[i],H,h)
    return x,y,w,h,(x+w//2,y+h//2,int(keep.sum()))


def smooth(a,r):
    p=np.pad(a,[(0,0)]*(a.ndim-2)+[(r,r),(r,r)],mode='reflect')
    k=2*r+1
    for axis in (-1,-2):
        c=np.cumsum(p,axis=axis,dtype=np.float32)
        q=np.moveaxis(c,axis,-1)
        q=np.concatenate([np.zeros_like(q[...,:1]),q],axis=-1)
        p=np.moveaxis((q[...,k:]-q[...,:-k])/k,-1,axis)
    return p


def luma(a):
    return a[...,0]*.299+a[...,1]*.587+a[...,2]*.114


def _record_review(diagnostics, reason, location):
    if diagnostics is None:
        return
    counts=diagnostics.setdefault("counts",{})
    counts[reason]=counts.get(reason,0)+1
    samples=diagnostics.setdefault("samples",[])
    if location is not None and len(samples)<8:
        samples.append((int(location[0]),int(location[1]),reason))


REASONS = {
    "weak_signal": "响应偏弱",
    "template_mismatch": "模板不匹配",
    "occluded": "疑似不透明覆盖",
}


def review_message(diagnostics):
    """Return a short warning for cells whose watermark match was uncertain."""
    if not diagnostics:
        return ""
    counts=diagnostics.get("counts",{})
    details=["%s %d 处"%(label,counts[key]) for key,label in REASONS.items() if counts.get(key)]
    if not details:
        return ""
    samples=diagnostics.get("samples",[])[:5]
    positions="；像素位置 %s"%"、".join("(%d,%d)"%(x,y) for x,y,_ in samples) if samples else ""
    return "[水印] %s，已保留原像素，建议抽查%s"%("，".join(details),positions)


@dataclass
class Model:
    alpha: np.ndarray
    phase: int
    count: int

    def apply(self, rgb, ox=0, oy=0, diagnostics=None, location=None):
        """Only change pixels supported by the template and the local image."""
        outcome=self._correct(rgb,ox,oy)
        if outcome in REASONS:
            _record_review(diagnostics,outcome,location)
        return outcome=="corrected"

    def _correct(self, rgb, ox, oy, visible=None):
        """Return None for a clipped window without enough template pixels."""
        h,w=rgb.shape[:2]
        alpha=self.alpha[oy:oy+h,ox:ox+w]
        core=alpha>.055
        if visible is not None:
            core &= visible
        if min(h,w)<5 or np.count_nonzero(core)<10:
            return None
        a=rgb.astype(np.float32)
        y=luma(a)
        base=smooth(y,3)
        # Require the expected high-frequency strokes on this particular tile.
        # Unmarked areas, white voids and wholly covered cells are left alone.
        target=(alpha-smooth(alpha,3))*np.maximum(255-base,0)
        if visible is not None:
            target[~visible]=0
        vv=np.sum(target*target)
        if vv<150:
            return "weak_signal"
        # A clipped white stroke on darker ground has no recoverable colour.
        # Do not amplify its edges when the rest of the template still fits.
        if np.mean(y[core]>=254.5)>.20 and np.mean(y>=254.5)<.15:
            return "occluded"
        strength=float(np.sum(target*(y-base))/vv)
        if strength<.43 or strength>1.85:
            return "template_mismatch"
        strength=np.clip(.6+.4*strength,.82,1.18)
        opacity=alpha*strength
        restored_y=255-(255-y)/(1-opacity)
        # JPEG chroma is commonly subsampled. Invert it with a softer
        # footprint to avoid tracing the letters in saturated blue or green.
        chroma=a-y[...,None]
        chroma_alpha=.25*opacity+.75*smooth(opacity,1)
        restored=restored_y[...,None]+chroma/(1-chroma_alpha[...,None])
        active=(alpha>0)&(y<254.5)&(y>1)
        if visible is not None:
            active &= visible
        if not active.any():
            return "weak_signal"
        # Damp JPEG ringing only on smooth ground. Edge/texture pixels retain
        # their own observations, including roads crossing the lettering.
        gray=luma(restored)
        local=smooth(gray,3)
        dev=np.sqrt(np.maximum(0,smooth(gray*gray,3)-local*local))
        mix=np.clip((10-dev)/6,0,1)*.8
        restored+=((local-gray)*mix)[...,None]
        color=restored-gray[...,None]
        nearby=np.moveaxis(smooth(np.moveaxis(color,-1,0),2),0,-1)
        restored+=(nearby-color)*mix[...,None]
        corrected=np.rint(restored[active]).clip(0,255).astype(rgb.dtype)
        if np.array_equal(corrected,rgb[active].astype(np.uint8)):
            return "weak_signal"
        rgb[active]=corrected
        return "corrected"


def estimate(samples,thr=None,grow=1,log=print):
    """Estimate opacity from repeated observations rather than a single tile."""
    from .watermark_auto import tophat, _dilate, _hyst
    scores=[]
    for group in samples:
        if len(group)<6:
            scores.append(None)
            continue
        a=np.stack(group).astype(np.float32)
        high=np.mean([tophat(q) for q in a],axis=0)
        scores.append((float(np.percentile(high,99.85)-np.median(high)),a,high))
    phase=int(np.argmax([s[0] if s else -1 for s in scores]))
    if scores[phase] is None:
        raise RuntimeError("有效样本不足 6 处，保留原图")
    peak,a,high=scores[phase]
    weak=scores[1-phase][0] if scores[1-phase] else 0
    if peak<10 or peak<weak*1.7:
        raise RuntimeError("重复笔画不可靠，保留原图")
    bg=np.median(high)
    mask=_hyst(high,bg+.10*peak,bg+.39*peak) if thr is None else high>thr
    support=_dilate(mask,2+max(0,min(3,grow)))
    if not mask.any() or mask.mean()>.34:
        raise RuntimeError("笔画范围异常，保留原图")
    # Use a trimmed population of low-texture samples. Iteration estimates
    # the unmarked local background even between closely spaced strokes.
    rough=np.mean(abs(a-smooth(a,2))[:,~support],axis=1)
    use=rough.argsort()[:min(36,max(8,len(a)//2))]
    a=a[use]
    alpha=np.zeros(a.shape[1:],np.float32)
    for radius in (8,5,4,4):
        local=smooth(255-(255-a)/(1-alpha),radius)
        ratios=(a-local)/np.maximum(255-local,50)
        mid=np.median(ratios,axis=0)
        # Thick strokes can have a flat centre invisible to a 3x3 top-hat.
        if radius==8:
            common=(mid>.052)&((ratios>.028).mean(axis=0)>.76)
            support|=_dilate(common,1)
        alpha=np.clip(mid,0,.55)*support
    noise=np.median(np.abs(ratios-alpha),axis=0)
    floor=np.maximum(.009,noise*1.8/np.sqrt(len(a)))
    alpha*=np.clip((alpha-floor)/.014,0,1)
    if np.count_nonzero(alpha>.065)<20 or (alpha>.04).mean()>.30:
        raise RuntimeError("未能确认半透明字迹，保留原图")
    log("[水印] %d 处有效样本，采用 %d 处估计透明度，笔画像素 %d"%(len(samples[phase]),len(a),np.count_nonzero(alpha)))
    return Model(alpha.astype(np.float32),phase,len(samples[phase]))

def train(read,W,H,dx=512,dy=1024,drop=8.,thr=None,grow=1,
          log=print,cancel=None,progress=None):
    """Read only full sample rows; the same template serves both output paths."""
    from .watermark_auto import tophat, fold
    if W<dx or H<dy:
        raise RuntimeError("影像小于一个水印周期")
    rows=H//dy
    n=min(rows,max(10,(32+W//dx-1)//(W//dx)))
    bands=np.linspace(0,rows-1,n,dtype=int)
    def tick(i):
        if cancel is not None and cancel.is_set():
            raise InterruptedError()
        if progress:
            progress(i,2*n)
    folded=np.zeros((dy,dx),np.float32)
    for j,b in enumerate(bands):
        tick(j)
        start=int(b)*dy
        a=read(start,start+dy)
        # Limit float temporaries on wide rasters to a slice of the RGB band.
        gray=np.empty((dy,W),np.float32)
        step=max(1,500000//W)
        for row in range(0,dy,step):
            gray[row:row+step]=luma(a[row:row+step].astype(np.float32,copy=False))
        del a
        folded+=fold(tophat(gray),dx,dy)
        del gray
    folded/=n
    x,y,w,h,_=locate(folded,drop)
    log("[水印] 定位 (%d,%d)，窗口 %d×%d"%(x,y,w,h))
    groups=[[],[]]
    stride=max(1,(W//dx+15)//16)
    for j,b in enumerate(bands):
        tick(n+j)
        top=int(b)*dy+y
        if top<0 or top+h>H:
            continue
        strip=read(top,top+h)
        # Sample both parities even when subsampling a wide raster.
        for k in range(0,(W-x-w)//dx+1):
            left=x+k*dx
            if left<0 or (k//2)%stride:
                continue
            rgb=strip[:,left:left+w]
            sample=luma(rgb.astype(np.float32,copy=False))
            if np.mean((sample>1)&(sample<254))>.90:
                groups[(k+b)%2].append(sample)
    tick(2*n)
    return (x,y,dx,dy,estimate(groups,thr,grow,log)),folded


def restore_strip(arr,top,cfg,cancel=None,progress=None,count_range=None,diagnostics=None,
                  observe=None,visible=None):
    """Clip each grid cell to this output strip, including wrapped edge cells."""
    x,y,dx,dy,model=cfg
    H,W=arr.shape[:2]
    h,w=model.alpha.shape
    first=max(0,(top-y-h)//dy+1)
    last=(top+H-1-y)//dy
    lo,hi=count_range or (top,top+H)
    count=0
    for j in range(first,last+1):
        Y=y+j*dy-top
        for i in range((j+model.phase)%2,(W-x-1)//dx+1,2):
            if cancel is not None and cancel.is_set():
                raise InterruptedError()
            X=x+i*dx
            q=arr[max(0,Y):min(H,Y+h),max(0,X):min(W,X+w)]
            counted=lo<=max(0,Y+top)<hi
            ox,oy=max(0,-X),max(0,-Y)
            height,width=q.shape[:2]
            mask=None
            if visible is not None:
                left,start=max(0,X),max(0,Y)
                mask=visible[start:start+height,left:left+width]
                if not mask.any():
                    continue
            # Empty mosaic tiles are already covered by the tile quality report.
            if count_range is not None and np.all((q if mask is None else q[mask])==255):
                continue
            before=q.astype(np.uint8) if counted and observe is not None else None
            outcome=model._correct(q,ox,oy,mask)
            if not counted or outcome is None:
                continue
            location=(max(0,X),max(0,Y+top))
            if outcome=="corrected":
                count+=1
            else:
                _record_review(diagnostics,outcome,location)
            if observe is not None:
                observe(location,outcome,before,q,mask)
        if progress:
            progress(j-first+1,last-first+1)
    return count
