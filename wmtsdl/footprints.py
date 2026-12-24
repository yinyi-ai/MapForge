"""Fit roof footprints from paired imagery, using accepted changes as seeds."""
import numpy as np


def luminance(data, k):
    hi=data[:,:,k].astype(np.int16)
    lo=data[:,:,k+1].astype(np.int16)
    return (3*(hi&248)+6*(((hi&7)<<5)|((lo>>3)&28))+(lo&31)*8)//10


def angles(x,y):
    # A minimum-area frame gives a fallback even on a low-contrast roof.
    a=np.deg2rad(np.arange(0,90,2,dtype=np.float32))[:,None]
    u=np.cos(a)*x+np.sin(a)*y
    v=np.cos(a)*y-np.sin(a)*x
    area=(np.ptp(u,axis=1)+1)*(np.ptp(v,axis=1)+1)
    k=np.argmin(area)
    return a[k,0],area[k]


def side_scores(now,old,x,y,dx,dy,length,reach):
    """Measure support for parallel edges at offsets from a seed side.
    Sample across the edge on both dates. Reward continuous, new lines,
    including dark-on-light edges; a lone shadow pixel gives little support.
    """
    offsets=np.arange(-min(6,max(1,int(reach*.8))),reach+1,dtype=np.float32)
    t=np.linspace(-.43,.43,min(64,max(6,int(np.median(length)))),dtype=np.float32)
    X=x[:,None,None]+dx[:,None,None]*offsets[None,:,None]-dy[:,None,None]*(length[:,None,None]*t)
    Y=y[:,None,None]+dy[:,None,None]*offsets[None,:,None]+dx[:,None,None]*(length[:,None,None]*t)
    def sample(d):
        xx=np.rint(X+d*dx[:,None,None]).astype(np.int32)
        yy=np.rint(Y+d*dy[:,None,None]).astype(np.int32)
        np.clip(xx,0,now.shape[1]-1,out=xx)
        np.clip(yy,0,now.shape[0]-1,out=yy)
        return now[yy,xx],old[yy,xx]
    inner,prev=sample(-1.6)
    outer,prior=sample(1.6)
    jump=inner-outer
    weight=np.minimum(abs(jump),76)*.7+np.minimum(np.maximum(abs(jump)-abs(prev-prior),0),60)*.3
    score=.72*weight.mean(axis=2)+.28*np.minimum(abs(jump.mean(axis=2)),64)
    return offsets,score


def fit(seed,now,old,x,y):
    cy,cx=y.mean(),x.mean()
    x=x-cx
    y=y-cy
    # Use the contour for the angle, all projections for final bounds.
    m=seed[1:-1,1:-1]
    inner=m&seed[:-2,1:-1]&seed[2:,1:-1]&seed[1:-1,:-2]&seed[1:-1,2:]
    oy,ox=np.nonzero(m&~inner)
    oy=oy+1-cy
    ox=ox+1-cx
    every=max(1,len(ox)//1500)
    theta,area=angles(ox[::every],oy[::every])
    if area>1.62*len(x):return
    # Search around the component for aligned pairs of straight edges.
    ang=theta+np.deg2rad(np.arange(-15,16,1 if area>=600 else 2,dtype=np.float32))
    ang=np.unique(np.append(ang,theta))
    c,s=np.cos(ang),np.sin(ang)
    u=c[:,None]*ox[::every]+s[:,None]*oy[::every]
    v=c[:,None]*oy[::every]-s[:,None]*ox[::every]
    if len(x)>=4500:
        # Estimate four support lines without thin protrusions.
        sample=max(1,len(x)//3000)
        def bounds(z):
            lo,hi=np.percentile(z,[1.6,98.4],axis=1)
            margin=.5+(hi-lo)*.016
            return lo-margin,hi+margin
        l,r=bounds(c[:,None]*x[::sample]+s[:,None]*y[::sample])
        t,b=bounds(c[:,None]*y[::sample]-s[:,None]*x[::sample])
    else:
        l,r=u.min(axis=1)-.5,u.max(axis=1)+.5
        t,b=v.min(axis=1)-.5,v.max(axis=1)+.5
    w,h=r-l,b-t
    mx=cx+(l+r)*.5*c-(t+b)*.5*s
    my=cy+(l+r)*.5*s+(t+b)*.5*c
    scores=[]
    shifts=[]
    for dx,dy,span,length in ((-c,-s,w,h),(c,s,w,h),(s,-c,h,w),(-s,c,h,w)):
        reach=int(min(5,max(1,np.median(span)*.055)))
        offsets,values=side_scores(now,old,mx+dx*span*.5,my+dy*span*.5,dx,dy,length,reach)
        penalty=abs(offsets)/np.maximum(8,span[:,None])
        weighted=values-penalty*22-abs(offsets)*2
        best=weighted.argmax(axis=1)
        score=weighted[np.arange(len(ang)),best]
        shifts.append(np.where(score>19,offsets[best],0))
        scores.append(np.maximum(0,score))
    scores=np.array(scores)
    quality=scores.mean(axis=0)-22*(w*h/area-1)
    k=int(quality.argmax())
    if quality[k]<18 or (scores[:,k]>17).sum()<3:
        k=int(np.argmin(w*h))
        shift=np.zeros(4)
    else:
        shift=np.array(shifts)[:,k]
    c,s=c[k],s[k]
    left,right,top,bottom=l[k]-shift[0],r[k]+shift[1],t[k]-shift[2],b[k]+shift[3]
    if (right-left)*(bottom-top)>4.1*len(x):return
    yy,xx=np.ogrid[:seed.shape[0],:seed.shape[1]]
    U=(xx-cx)*c+(yy-cy)*s
    V=(yy-cy)*c-(xx-cx)*s
    rect=(U>=left)&(U<=right)&(V>=top)&(V<=bottom)
    if np.count_nonzero(seed&rect)<.85*len(x):return
    return rect


def refine(labels,context,tag,obj):
    """Return a local footprint. Never overwrite a gap or a competing change."""
    top=min(r[0] for r in obj.runs)
    bottom=max(r[0] for r in obj.runs)+1
    left=min(r[1] for r in obj.runs)
    right=max(r[2] for r in obj.runs)
    h,w=bottom-top,right-left
    if min(w,h)<4 or w*h>800000 or obj.size<24:return
    pad=int(min(115,max(w,h)*1.1+6))
    x0=max(0,left-pad)
    y0=max(0,top-pad)
    roi=np.s_[y0:bottom+pad,x0:right+pad]
    window=labels[roi]
    seed=np.zeros(window.shape,bool)
    for row,l,r in obj.runs:seed[row-y0,l-x0:r-x0]=True
    now=luminance(context[roi],2 if tag==1 else 0)
    old=luminance(context[roi],0 if tag==1 else 2)
    y,x=np.nonzero(seed)
    rect=fit(seed,now,old,x,y)
    if rect is None:return
    if not rect.any():return
    # Avoid filling a genuine recess or an unchanged courtyard.
    missing=rect&~seed
    if len(x)>1500 and len(x)/rect.sum()<.84 and np.mean(now[seed]>224)>.84:
        # Fill a missed interior only when it shares the roof brightness.
        # Genuine setbacks retain the darker material beyond the facade.
        if not missing.any() or np.mean(now[missing]>218)<.80:return
    if missing.sum()>.18*len(x) and (abs(now[missing]-old[missing])<14).mean()>.60:return
    if np.any(rect&(window!=0)&(window!=tag)):return
    other=(window==tag)&~seed
    if other.any():
        # Do not bridge the gap between two already distinct objects.
        block=other.copy()
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                block|=np.roll(other,(dy,dx),axis=(0,1))
        rect &= ~block
    extra=rect&~seed
    if extra.sum()>.45*obj.size:
        if (abs(now[extra]-old[extra])>=20).mean()<.45:return
    return roi,rect,seed

def planes(evidence,tag,mode,blur,channels,cancel):
    """Extra material masks for roofs with several distinct tones.
    Use a halo so no boundary depends on the export strip size.
    """
    k=4 if tag==1 else 2
    rows=max(8,min(512,1800000//evidence.shape[1]))
    for start in range(0,len(evidence),rows):
        if cancel and cancel.is_set():raise InterruptedError
        end=min(len(evidence),start+rows)
        top=max(0,start-18)
        e=evidence[top:end+18]
        r,g,b=channels(e,k)
        R,G,B=channels(e,6-k)
        y=(3*r+6*g+b)//10
        prev=(3*R+6*G+B)//10
        if mode=="bright":
            raw=(y>=238)&(prev<220)&(g<=r+25)&(b>=r-12)
            radius,limit,edge=4,154,125
        elif mode=="steel":
            raw=(y>=114)&(b>=r+32)&(b>=g+4)&(g>=r+8)&(b<=r+72)&(y<=174)
            radius,limit,edge=4,161,125
        elif mode=="mixed":
            raw=(y>=110)&(g<=r+40)&(b>=r-6)&(b>=g-10)&(prev>=124)&(b-r>=B-R+5)
            radius,limit,edge=8,224,75
        else:
            raw=(y>=114)&(g<=r+40)&(b>=r-4)&(b>=g-8)&((b-r>B-R+12)|(y>=210))
            radius,limit,edge=6,155,125
        raw&=e[:,:,0]!=255
        core=blur(raw.astype(np.uint8)*255,radius)>limit
        plane=blur(core.astype(np.uint8)*255,radius)>edge
        evidence[start:end,:,1]=plane[start-top:end-top]


def split_parts(u,v):
    # Separating lanes can be as narrow as a few pixels. Split across a
    # trough with substantial material on both sides, never across a skylight.
    for z in (v,u):
        n=int(np.ptp(z)//5)
        if n<14:continue
        counts,edges=np.histogram(z,bins=n)
        smooth=np.convolve(counts,[.25,.5,.25],mode="same")
        k=int(np.argmin(smooth[5:-5]))+5
        peak=min(smooth[:k].max(),smooth[k+1:].max())
        if smooth[k]<.61*peak and max(smooth[k-1],smooth[k+1])<.79*peak:
            take=z<(edges[k]+edges[k+1])*.5
            return (take,~take)
    return (slice(None),)



def stepped(seed,U,V):
    """Snap stable plateaus along a stepped facade in the rotated frame."""
    cols=np.rint(U-U[seed].min()).astype(np.int32)
    ix=cols[seed]
    n=int(ix.max()+1)
    top=np.full(n,np.inf)
    bottom=np.full(n,-np.inf)
    np.minimum.at(top,ix,V[seed])
    np.maximum.at(bottom,ix,V[seed])
    if n<20 or not np.isfinite(top).all():return seed
    def snap(profile):
        smooth=np.median(np.lib.stride_tricks.sliding_window_view(
            np.pad(profile,3,mode="edge"),7),axis=1)
        jumps=np.flatnonzero(abs(np.diff(smooth))>8)+1
        for piece in np.split(np.arange(n),jumps):
            if len(piece)>6:smooth[piece]=np.median(smooth[piece])
        return smooth
    a,b=snap(top),snap(bottom)
    k=cols.clip(0,n-1)
    mask=(cols>=-1)&(cols<=n)&(V>=a[k]-1)&(V<=b[k]+1)
    if (mask^seed).sum()>.12*seed.sum():return seed
    return mask

def proposals(labels,context,tag,obj,mode,minimum,threshold):
    # Fit separate roof sections before regularising the remaining seeds.
    top=min(r[0] for r in obj.runs)
    bottom=max(r[0] for r in obj.runs)+1
    left=min(r[1] for r in obj.runs)
    right=max(r[2] for r in obj.runs)
    h,w=bottom-top,right-left
    if min(h,w)<11 or max(h,w)>1300 or obj.size<.22*w*h:return
    if min(top,left,len(labels)-bottom,labels.shape[1]-right)<6:return
    roi=np.s_[top-6:bottom+6,left-6:right+6]
    dest=labels[roi]
    seed=np.zeros(dest.shape,bool)
    for row,l,r in obj.runs:seed[row-top+6,l-left+6:r-left+6]=1
    y,x=np.nonzero(seed)
    step=max(1,len(x)//2400)
    theta,area=angles(x[::step],y[::step])
    if area>1.9*len(x):return
    if theta>np.pi/4:theta-=np.pi/2
    c,s=np.cos(theta),np.sin(theta)
    u=x*c+y*s
    v=y*c-x*s
    now=luminance(context[roi],2 if tag==1 else 0)
    old=luminance(context[roi],0 if tag==1 else 2)
    for sel in split_parts(u,v) if mode=="mixed" else (slice(None),):
        a,b=u[sel],v[sel]
        if len(a)<minimum:continue
        l,r=np.percentile(a,[.8,99.2])
        t,d=np.percentile(b,[.8,99.2])
        width,height=r-l+1,d-t+1
        if min(width,height)<10 or max(width,height)>min(width,height)*8:continue
        fill=len(a)/(width*height)
        if fill<(.66 if mode=='bright' else .73):continue
        # A bright roof may have a stepped facade. Keep its setbacks.
        yy,xx=np.ogrid[:seed.shape[0],:seed.shape[1]]
        U=xx*c+yy*s
        V=yy*c-xx*s
        rect=(U>=l-1)&(U<=r+1)&(V>=t-1)&(V<=d+1)
        if mode=='bright' and fill<.9:rect=seed.copy()
        rect[:5]=rect[-5:]=False
        rect[:,:5]=rect[:,-5:]=False
        if np.any(rect&(dest!=0)&(dest!=tag)):continue
        n=int(rect.sum())
        overlap=np.count_nonzero(dest[rect]==tag)
        if overlap>.79*n:continue
        if mode in ('mixed','cool') and overlap<max(60,n*.035):continue
        if mode=='cool' and overlap>.32*n:continue
        A=old[rect]
        B=now[rect]
        if (abs(A-B)>=max(18,threshold*.75)).mean()<.44:continue
        if (A<100).mean()>.19 or (A>222).mean()>.14:continue
        if mode=='steel' and ((A-B>threshold).mean()<.54 or np.std(B)>18):continue
        if mode=='bright' and (B-A>threshold).mean()<.74:continue
        # Paired edge checks around the candidate, using only local normals.
        from .change import blur
        interior=rect.copy()
        interior[1:-1,1:-1]&=rect[:-2,1:-1]&rect[2:,1:-1]&rect[1:-1,:-2]&rect[1:-1,2:]
        iy,ix=np.nonzero(rect&~interior)
        field=blur(rect.astype(np.uint8)*255,2).astype(np.float32)
        dx=field[iy,ix+1]-field[iy,ix-1]
        dy=field[iy+1,ix]-field[iy-1,ix]
        norm=np.maximum(1,np.hypot(dx,dy))
        ix0=ix+np.rint(3*dx/norm).astype(int)
        iy0=iy+np.rint(3*dy/norm).astype(int)
        ix1=ix-np.rint(5*dx/norm).astype(int)
        iy1=iy-np.rint(5*dy/norm).astype(int)
        edge=abs(now[iy0,ix0]-now[iy1,ix1])
        prior=abs(old[iy0,ix0]-old[iy1,ix1])
        fresh=((edge>=32)&(edge>=prior+15)).mean()
        shadow=((now[iy1,ix1]<112)&(old[iy1,ix1]-now[iy1,ix1]>35)).mean()
        if mode in ('bright','steel'):
            if mode=='steel':
                if fresh<.44 or (shadow<.23 and fresh<.65):continue
            elif fresh<.48 or (shadow<.12 and fresh<.54):continue
        elif fresh<.28 or (shadow<.16 and fresh<.5):continue
        if mode=='bright' and fill<.9:
            snapped=stepped(seed,U,V)
            if not np.any(snapped&(dest!=0)&(dest!=tag)):rect=snapped
        # Do not include an adjacent seed that only grazes the new outline.
        existing=dest==tag
        if existing.any():
            fringe=rect.copy()
            for _ in range(2):
                fringe[1:-1,1:-1]&=fringe[:-2,1:-1]&fringe[2:,1:-1]&fringe[1:-1,:-2]&fringe[1:-1,2:]
            exterior=existing&~rect
            for _ in range(3):
                exterior[1:-1,1:-1]|=exterior[:-2,1:-1]|exterior[2:,1:-1]|exterior[1:-1,:-2]|exterior[1:-1,2:]
            rect &= ~exterior|fringe
        dest[rect]=tag
