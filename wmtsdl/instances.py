"""Marker-based instance masks for paired roof changes, with streamed storage."""
import numpy as np
from . import change,footprints,verification


def markers(e,threshold,cancel):
    # Infer the winning direction only once. Keep its score and its core in
    # separate bands. 255 in band zero always means no coverage.
    rows=max(8,min(512,1500000//e.shape[1]))
    total=0
    for start in range(0,len(e),rows):
        if cancel and cancel.is_set():raise InterruptedError
        part=e[start:start+rows]
        a,b=part[:,:,0],part[:,:,1]
        valid=a!=255
        total+=int(np.count_nonzero(valid))
        dominant=np.maximum(a,b).astype(np.int16)
        conf=np.minimum(dominant,abs(a.astype(np.int16)-b)+64)
        b[:]=(conf//2).astype(np.uint8)|((b>a).astype(np.uint8)<<7)
        a[:]=np.where(valid,0,255)
    cut=round(np.clip(80+(threshold-30)*.65,64,114))
    for start in range(0,len(e),rows):
        if cancel and cancel.is_set():raise InterruptedError
        top=max(0,start-3)
        region=e[top:start+rows+3]
        q=region[:,:,1]
        ok=region[:,:,0]!=255
        sl=slice(start-top,start-top+rows)
        for tag in (1,2):
            s=np.where(ok&((q>>7)==tag-1),q&127,0).astype(np.uint8)
            core=(change.blur(s,1)>=cut)&(s>=cut-20)
            region[:,:,0][sl][core[sl]]=tag+10
    return total,cut


def contour(mask,left,top):
    """Follow oriented exposed pixel edges, simplifying collinear steps."""
    y,x=np.nonzero(mask)
    if len(y)<3:return []
    links={}
    for dy,dx,i,j,u,v in ((-1,0,0,0,1,0),(0,1,1,0,1,1),(1,0,1,1,0,1),(0,-1,0,1,0,0)):
        edge=~mask[y+dy,x+dx]
        for a,b in zip(x[edge].tolist(),y[edge].tolist()):
            links.setdefault((a+i,b+j),[]).append((a+u,b+v))
    start=min(links,key=lambda p:(p[1],p[0]))
    pts=[start]
    seen={start}
    while True:
        last=pts[-1]
        choices=links.get(last,[])
        if not choices:break
        if len(choices)>1 and len(pts)>1:
            dx,dy=last[0]-pts[-2][0],last[1]-pts[-2][1]
            nxt=max(choices,key=lambda p:dx*(p[1]-last[1])-dy*(p[0]-last[0]))
        else:nxt=choices[0]
        if nxt in seen:break
        pts.append(nxt);seen.add(nxt)
    if len(pts)<4:return []
    pts=np.asarray(pts,dtype=np.int32)
    # Closed Ramer-Douglas-Peucker, starting on opposite sides.
    def simplify(p,tol):
        todo=[(0,len(p)-1)]
        selected={0,len(p)-1}
        while todo:
            a,b=todo.pop()
            if b-a<2:continue
            dx,dy=p[b]-p[a]
            segment=p[a+1:b]-p[a]
            dist=abs(segment[:,0]*dy-segment[:,1]*dx)
            j=int(np.argmax(dist))
            if dist[j]>tol*np.hypot(dx,dy):
                i=a+1+j
                selected.add(i);todo.extend(((a,i),(i,b)))
        return p[sorted(selected)[:-1]]
    k=int(np.argmax(((pts-pts[0])**2).sum(1)))
    tol=min(2.4,max(.85,np.sqrt(len(x))*.034))
    def check(poly):
        from .samples import vertices
        if not 3<=len(poly)<=512:return
        u,v=poly[:,0],poly[:,1]
        area=abs(int(u@np.roll(v,1)-v@np.roll(u,1)))/2
        if not .70*len(x)<=area<=1.30*len(x):return
        ring=(poly+[left,top]).tolist()
        try:vertices({'polygon':ring},mask.shape[1]+left,mask.shape[0]+top,0)
        except ValueError:return
        return ring
    for limit in (tol,.58,.28):
        p=np.vstack((simplify(pts[:k+1],limit),simplify(np.vstack((pts[k:],pts[0])),limit)))
        ring=check(p)
        if ring:return ring
    # Diagonal pixel contacts sometimes form a pinched path. A convex
    # outline is permitted only when it agrees with the original area.
    rows=np.flatnonzero(mask.any(1))
    points=[]
    for row in rows.tolist():
        col=np.flatnonzero(mask[row])
        a,b=int(col[0]),int(col[-1])+1
        points.extend(((a,row),(a,row+1),(b,row),(b,row+1)))
    def hull(seq):
        p=[]
        for a,b in seq:
            while len(p)>=2:
                u,v=p[-2];r,s=p[-1]
                if (r-u)*(b-v)>(s-v)*(a-u):break
                p.pop()
            p.append((a,b))
        return p[:-1]
    points=sorted(set(points))
    return check(np.asarray(hull(points)+hull(reversed(points)))) or []


def candidate(e,obj,tag,cut,minimum):
    top=min(row for row,l,r in obj.runs)
    bottom=max(row for row,l,r in obj.runs)+1
    left=min(l for row,l,r in obj.runs)
    right=max(r for row,l,r in obj.runs)
    h,w=bottom-top,right-left
    if min(w,h)<3 or w*h>900000 or obj.size<.105*w*h:return
    if min(top,left,len(e)-bottom,e.shape[1]-right)<2:return
    pad=min(18,max(6,min(w,h)//6))
    x0=max(0,left-pad);y0=max(0,top-pad)
    crop=e[y0:bottom+pad,x0:right+pad]
    dest=crop[:,:,0];q=crop[:,:,1]
    seed=np.zeros(dest.shape,bool)
    for row,l,r in obj.runs:seed[row-y0,l-x0:r-x0]=True
    conf=np.where((q>>7)==tag-1,q&127,0)
    if np.mean(conf[seed])<cut+7:return
    # Competing markers, other instances and no-data are hard barriers.
    free=(dest==0)|seed
    raw=seed.copy()
    for i in range(min(6,max(2,min(w,h)//7))):
        around=change.blur(raw.astype(np.uint8)*255,1)
        raw|=free&(((around>=52)&(conf>=cut-36))|(around>=160))
    raw[:1]=raw[-1:]=False
    raw[:,:1]=raw[:,-1:]=False
    y,x=np.nonzero(raw)
    if len(x)<minimum:return
    step=max(1,len(x)//1500)
    theta,area=footprints.angles(x[::step],y[::step])
    c,s=np.cos(theta),np.sin(theta)
    width,height=np.ptp(c*x+s*y)+1,np.ptp(c*y-s*x)+1
    narrow,long=sorted((width,height))
    fill=len(x)/(width*height)
    if narrow<4 or long>narrow*8 or fill<.43:return
    now=footprints.luminance(crop[:,:,2:],2 if tag==1 else 0)
    old=footprints.luminance(crop[:,:,2:],0 if tag==1 else 2)
    # Require a changed perimeter. Suppress repainting, vehicles and thin
    # paths without forcing concave or stepped buildings into rectangles.
    ring=change.blur(raw.astype(np.uint8)*255,2)
    edge=raw&(ring<230)
    if not edge.any() or np.any((dest==255)&(ring>0)):return
    def contrast(im):
        return abs(im-change.blur(im.astype(np.uint8),4))[edge]
    a,b=contrast(now),contrast(old)
    new_edge=np.mean((a>9)&(a>b+4))
    strength=conf[seed].mean()
    if new_edge<.16 or (new_edge<.28 and strength<106):return
    if len(x)<120 or (len(x)<350 and (strength<108 or fill<.61 or new_edge<.38)):return
    if len(x)<700 and new_edge<.30:return
    if strength<101 or fill<.55:return
    if fill<.70 and new_edge<.35:return
    if (dest[raw]!=tag+10).all():return
    occupied=(dest>0)&(dest<4)
    if occupied.any():
        # Preserve neighbouring cores on either side of a weak connection.
        # Trim only their common fringe instead of dropping the second roof.
        margin=change.blur(occupied.astype(np.uint8)*255,1)>0
        if np.count_nonzero(margin&raw)>.16*len(x):return
        free&=~margin
        raw&=free
        y,x=np.nonzero(raw)
        if len(x)<minimum:return
    if fill>.66:
        rect=footprints.fit(raw,now,old,x,y)
        if rect is not None and rect.sum()>=minimum and not np.any(rect&~free):
            extra=rect&~raw
            if extra.sum()<.17*len(x) or (conf[extra]>cut-44).mean()>.52:
                raw=rect
    raw[:1]=raw[-1:]=False
    raw[:,:1]=raw[:,-1:]=False
    if raw.sum()<minimum:return
    return dest,raw,x0,y0


def segment(evidence,cfg,cancel=None,progress=None,boxes=None,instances=None,prior=None):
    e=np.asarray(evidence)
    minimum=cfg["minimum"]
    valid,cut=markers(e,cfg['threshold'],cancel)
    counts=dict.fromkeys(change.NAMES,0)
    stats=dict(removed=0,retained=0,pixels=0,valid=valid,objects=counts,
               block_roofs=0,metal_roofs=0,surface_roofs=0,engine="instance",
               from_geometry=0,from_network=0,filtered=0,filter_reasons={})
    def emit(tag,mask,left,top,origin,support=None):
        reason=verification.rejection(e,mask,left,top,tag,origin,support,prior)
        if reason:
            # Keep rejected footprints occupied until all markers have been
            # visited. A neighbour must not expand back into those pixels.
            e[top:top+len(mask),left:left+mask.shape[1],0][mask]=3
            stats['removed']+=1
            stats['filtered']+=1
            reasons=stats['filter_reasons']
            reasons[reason]=reasons.get(reason,0)+1
            return
        size=int(mask.sum())
        stats['pixels']+=size
        stats['retained']+=1
        stats[origin]+=1
        counts[change.NAMES[tag-1]]+=1
        if boxes is not None and len(boxes)<160:
            y,x=np.nonzero(mask)
            boxes.append((tag,int(x.min())+left,int(y.min())+top,int(x.max())+1+left,int(y.max())+1+top))
        if instances is not None and len(instances)<1500:
            ring=contour(mask,left,top)
            if ring:instances.append(dict(id=stats['retained'],tag=tag,area=size,source=origin,polygon=ring))
    # Keep complete geometric contours instead of cutting at changes of
    # material. For small roofs require corroboration from the paired model.
    if prior is not None:
        for tag in (1,2):
            def keep(obj):
                if obj.size<minimum:return
                top=min(a for a,b,c in obj.runs)-1
                left=min(b for a,b,c in obj.runs)-1
                bottom=max(a for a,b,c in obj.runs)+2
                right=max(c for a,b,c in obj.runs)+1
                if top<0 or left<0 or bottom>len(e) or right>e.shape[1]:return
                tile=e[top:bottom,left:right]
                mask=np.zeros(tile.shape[:2],bool)
                for y,l,r in obj.runs:mask[y-top,l-left:r-left]=1
                q=tile[:,:,1][mask]
                support=np.mean(((q>>7)==tag-1)&((q&127)>=cut-30))
                if obj.size<100 and support<.28:return
                if obj.size<320 and support<.12:return
                tile[:,:,0][mask]=tag
                emit(tag,mask,left,top,'from_geometry',support)
            change.scan(prior,None,0,cancel,None,visit=keep,target=tag)
    for tag in (1,2):
        def commit(obj):
            result=None
            if obj.size>=max(12,minimum//3):
                result=candidate(e,obj,tag,cut,minimum)
            for y,l,r in obj.runs:e[y,l:r,0]=0
            if result is None:
                stats['removed']+=1
                return
            dest,mask,left,top=result
            dest[mask]=tag
            emit(tag,mask,left,top,'from_network')
        def report(y):
            if progress:progress(((tag-1)*len(e)+y)//2)
        change.scan(e[:,:,0],None,0,cancel,report,visit=commit,target=10+tag)
    if stats['filtered']:
        rows=max(1,min(512,1500000//e.shape[1]))
        for start in range(0,len(e),rows):
            if cancel and cancel.is_set():raise InterruptedError
            labels=e[start:start+rows,:,0]
            labels[labels==3]=0
    if progress:progress(len(e))
    return stats
