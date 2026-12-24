"""Bidirectional building-change screening for RGB imagery.

A window produces six bytes of evidence per pixel. Region decisions are made
only after joining spans across *all* windows, including in streamed exports.
Output is 0 (unchanged), 1 (gain), 2 (loss), or 255 (unobserved).
"""
import io
import math
import threading

import numpy as np
from PIL import Image, ImageFilter

CHANNELS = 6  # Two evidence planes plus RGB565 for each date.
HALO = 24
BLOCK = 512
NAMES = ("roof_gain", "roof_loss")
COLORS = np.array([(0,0,0),(230,54,28),(20,124,235)], np.uint8)
PALETTE = np.zeros((256,3), np.uint8)
PALETTE[:3] = COLORS
PALETTE[255] = 255
PREVIEW_LOCK = threading.Lock()
# Flags: roof-like material, visible outline, stronger outline, uncertain edge.
MAT_A, MAT_B, EDGE_A, EDGE_B, NEW_A, NEW_B, GAP = (1,2,4,8,16,32,64)


def options(values=None):
    src = values or {}
    engine=src.get('engine','classic')
    if engine not in ('classic','instance'):raise ValueError('未知识别方式')
    return dict(engine=engine,threshold=max(10,min(90,int(src.get("threshold",30)))),
                minimum=max(12,min(100000,int(src.get("minimum",24)))))


def blur(a, radius):
    return np.asarray(Image.fromarray(a).filter(ImageFilter.BoxBlur(radius)))


def light(rgb):
    return np.asarray(Image.fromarray(rgb).convert('L'))


def shift_for(a,b,valid):
    """Find a well-supported translation of A onto B, never wrap borders.
    Correlate high-pass values at textured points, with a confidence guard
    for flat regions, periodic patterns and unrelated images.
    """
    h,w=valid.shape
    if min(h,w)<32:return 0,0
    def detail(rgb):
        y=light(rgb)
        return np.clip(y.astype(np.int16)-blur(y,3),-48,48).astype(np.float32)
    x,y=detail(a),detail(b)
    if np.array_equal(x,y):return 0,0
    ok=valid if valid.all() else blur(valid.astype(np.uint8)*255,7)==255
    iy,ix=np.nonzero(ok[7:-7:2,7:-7:2] & (np.abs(y[7:-7:2,7:-7:2])>=6))
    if len(iy)<60:return 0,0
    step=max(1,len(iy)//1800)
    iy,ix=iy[::step]*2+7,ix[::step]*2+7
    target=y[iy,ix]
    denom=float(target@target)
    def score(dx,dy):
        z=x[iy+dy,ix+dx]
        return float(z@target)/math.sqrt(max(1.,float(z@z)*denom))
    base=score(0,0)
    if base>.94:return 0,0
    best,dx,dy=max((score(i,j),i,j) for i in range(-5,6) for j in range(-5,6))
    if best<.49 or best<base+.08:return 0,0
    # A lone new / demolished building should not align to an unrelated one.
    match=(x[iy+dy,ix+dx]*target>25)
    if match.sum()<50 or np.mean(match)<.45:return 0,0
    spread=(np.ptp(ix[match]),np.ptp(iy[match]))
    if max(spread)<min(54,max(h,w)*.45):return 0,0
    return dx,dy


def align(a,b):
    valid=(a[:,:,3]>0)&(b[:,:,3]>0)
    x=np.ascontiguousarray(a[:,:,:3])
    y=np.ascontiguousarray(b[:,:,:3])
    dx,dy=shift_for(x,y,valid)
    if dx or dy:
        h,w=valid.shape
        dst=np.s_[max(0,-dy):min(h,h-dy),max(0,-dx):min(w,w-dx)]
        src=np.s_[max(0,dy):min(h,h+dy),max(0,dx):min(w,w+dx)]
        xx=np.zeros_like(x)
        xx[dst]=x[src]
        x=xx
        observed=np.zeros_like(valid)
        observed[dst]=a[src][:,:,3]>0
        valid &= observed
    if not valid.all():
        x[~valid]=y[~valid]=96
    return x,y,valid


def features(rgb):
    # Keep a sharp core for narrow roofs. Average locally to suppress JPEG noise.
    raw=rgb.astype(np.int16)
    smooth=blur(rgb,1).astype(np.int16)
    sm=(smooth+raw)//2
    r,g,b=sm[:,:,0],sm[:,:,1],sm[:,:,2]
    lum=(r*3+g*6+b)//10
    grey=(np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b)<=42)
    crop=((g-r>=5)&(g-b>=3))|((g-b>=12)&(r-g<=g-b+5)&(r>=g-6))
    grey &= (lum>=49)&~crop&((r-g<13)|(g-b<2))
    metal=(b-r>30)&(b-g>=13)&(b>=92)
    tile=(r>=100)&(r-g>=32)&(r-b>=30)&(g-b<=16)&(r-g>=2*(g-b)+14)
    # Bright, nearly white roofs are often tinted by atmospheric correction.
    pale=(lum>=180)&((sm.max(axis=2)-sm.min(axis=2))<=28)
    material=grey|metal|tile|pale
    # Colour gradients catch blue / red roofs with little luminance contrast.
    # Compare gradients of the roof and its surroundings at matching scales.
    # Keep the direction (modulo 180 degrees) even if the contrast reverses.
    low=smooth
    dx=np.zeros_like(low)
    dy=np.zeros_like(low)
    dx[:,2:-2]=low[:,4:]-low[:,:-4]
    dy[2:-2]=low[4:]-low[:-4]
    # A roof may have the same luminance as the background.
    dx=dx.astype(np.float32)
    dy=dy.astype(np.float32)
    energy=dx*dx+dy*dy
    idx=energy.argmax(axis=2)[:,:,None]
    gx=np.take_along_axis(dx,idx,axis=2)[:,:,0]
    gy=np.take_along_axis(dy,idx,axis=2)[:,:,0]
    edge=np.sqrt(gx*gx+gy*gy)
    return sm,material,edge,gx,gy


def channels(cfg):
    return CHANNELS+2 if cfg.get('engine')=='instance' else CHANNELS


def votes(a,b,cfg):
    x,y,valid=align(a,b)
    geometry=geometry_votes(x,y,valid,cfg)
    if cfg.get('engine')!='instance':return geometry
    from .roofnet import probabilities
    return np.concatenate((geometry,probabilities(x,y,valid)),axis=2)


def geometry_votes(x,y,valid,cfg):
    out=np.zeros((*valid.shape,CHANNELS),np.uint8)
    for k,rgb in ((2,x),(4,y)):
        out[:,:,k]=(rgb[:,:,0]&248)|(rgb[:,:,1]>>5)
        out[:,:,k+1]=((rgb[:,:,1]&28)<<3)|(rgb[:,:,2]>>3)
    out[~valid]=255
    if not valid.any() or np.array_equal(x,y):return out
    xx,ma,ea,ax,ay=features(x)
    yy,mb,eb,bx,by=features(y)
    d=yy-xx
    bias=0
    # A bounded robust channel correction handles a different colour balance.
    subs=d[::6,::6][valid[::6,::6]]
    if len(subs)>32:
        bias=np.clip(np.median(subs,axis=0),-24,24).astype(np.int16)
    d=np.abs(d-bias)
    difference=(d.sum(2)+d.max(2))//4
    # Prefer a coherent surface change to alternating residuals on texture.
    avg=blur(((yy-xx+256)//2).astype(np.uint8),2).astype(np.int16)*2-256
    avg=avg-bias
    avg=np.abs(avg)
    coherent=(avg.sum(2)+avg.max(2))//4
    t=cfg['threshold']
    # Lower the entry threshold for a distinct new material or a new edge.
    strong=((ea>=25)&(ea>eb+12))|((eb>=25)&(eb>ea+12))
    def segment(level):
        seed=valid&(ma|mb)&((difference>=level)|((difference>=max(10,level*.63))&((ma^mb)|strong)))
        seed &= (coherent>=level*.84)|((ma^mb)&(coherent>=level*.5))
        support=blur(seed.astype(np.uint8)*255,1)
        keep=(seed&(support>=135))|(support>=192)
        # Repair one-pixel roof ridges, retain concave corners and courtyards.
        mask=Image.fromarray(keep.astype(np.uint8)*255)
        return valid&(np.asarray(mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3)))>0)
    main=segment(t)
    faint=segment(max(10,round(t*.4)))
    if not faint.any() and not main.any():return out
    aligned=np.abs(ax*bx+ay*by)>=.84*ea*eb
    def evidence(e,other):
        contour=(e>=21)&((other<21)|aligned|(e>other*1.3))
        fresh=(e>=24)&((e>other*1.55+7)|(~aligned&(e>other+5)))
        # Extend only low-contrast edges into a slightly eroded roof.
        near=(other<15)&(e>=10)
        def adjacent(m):
            return blur(m.astype(np.uint8)*255,1)>=55
        return contour|(near&adjacent(contour)),fresh|(near&adjacent(fresh))
    wa,na=evidence(ea,eb)
    wb,nb=evidence(eb,ea)
    bits=np.zeros(valid.shape,np.uint8)
    for gate,flag in ((ma,MAT_A),(mb,MAT_B),(wa,EDGE_A),(wb,EDGE_B),(na,NEW_A),(nb,NEW_B)):
        bits[gate]|=flag
    if not valid.all():
        bits[blur(valid.astype(np.uint8)*255,3)<255]|=GAP
    bits[:2]|=GAP
    bits[-2:]|=GAP
    bits[:,:2]|=GAP
    bits[:,-2:]|=GAP
    bits[bits==0]=128
    out[:,:,0][main]=bits[main]
    out[:,:,1][faint]=bits[faint]
    return out


def building_shape(m,outline,size,shadowed=False,cluster=False):
    """Measure rotation-independent box fill, orthogonal edge directions and
    ellipse fit. Do not replace roof footprints with their bounding boxes.
    """
    h,w=m.shape
    yy,xx=np.nonzero(outline)
    count=len(xx)
    if count<8 or count>7.5*math.sqrt(size):return False
    every=max(1,count//1024)
    x=xx[::every].astype(np.float32)
    y=yy[::every].astype(np.float32)
    side=np.arange(0,90,3,dtype=np.float32)*np.pi/180
    c,s=np.cos(side)[:,None],np.sin(side)[:,None]
    dx=np.ptp(c*x+s*y,axis=1)+1
    dy=np.ptp(c*y-s*x,axis=1)+1
    k=int(np.argmin(dx*dy))
    short,long=sorted((dx[k],dy[k]))
    if short<4 or long>short*8:return False
    fill=size/(short*long)
    # Dense rows often have stairwells, setbacks and irregular roof fittings.
    if cluster and fill>=.50 and count<=6.4*math.sqrt(size):return True
    if shadowed and short>=10 and fill>=.62 and count<6.25*math.sqrt(size):return True
    if fill<.32 or size/count<1.1:return False
    # On a rectilinear building, gradients align modulo 90 degrees even
    # when several wings or setbacks reduce the rotated bounding-box fill.
    field=blur(m.astype(np.uint8)*255,1).astype(np.float32)
    gx=field[yy,xx+1]-field[yy,xx-1]
    gy=field[yy+1,xx]-field[yy-1,xx]
    mag=gx*gx+gy*gy
    z=(gx+1j*gy)**4
    orth=float(abs(z.sum())/max(1.,float((mag*mag).sum())))
    if fill>=.80 and count<5.9*math.sqrt(size):return True
    if orth>=.39 and fill>=.38 and count<6.9*math.sqrt(size):return True
    if fill<.65 or fill>.90 or long>short*3.6:return False
    # For a filled ellipse the covariance determinant is (area / 4pi)^2.
    iy,ix=np.nonzero(m)
    u=ix.astype(float)-ix.mean()
    v=iy.astype(float)-iy.mean()
    a,b,d=(u*u).mean()+1/12,(u*v).mean(),(v*v).mean()+1/12
    det=a*d-b*b
    if det<=0 or size/(4*math.pi*math.sqrt(det))<.957:return False
    ex,ey=xx-ix.mean(),yy-iy.mean()
    radius=np.sqrt(np.maximum(0,(d*ex*ex-2*b*ex*ey+a*ey*ey)/(4*det)))
    return np.std(radius)<.14 and np.mean(radius)>.70


def verify_boundary(context,mask,outline,top,left,tag,size):
    """Sample opposite sides of the same contour on both aligned dates.
    A rectangular residual is not itself evidence of a new roof.
    """
    yy,xx=np.nonzero(outline)
    step=max(1,len(yy)//384)
    yy,xx=yy[::step],xx[::step]
    # The outline is padded by a pixel. Draw normals from a smoothed mask
    # to keep diagonal and concave facades independent of map orientation.
    field=blur(mask.astype(np.uint8)*255,1).astype(np.float32)
    gx=field[yy,xx+1]-field[yy,xx-1]
    gy=field[yy+1,xx]-field[yy-1,xx]
    norm=np.maximum(1,np.hypot(gx,gy))
    gx/=norm
    gy/=norm
    yy+=top-1
    xx+=left-1
    def sample(dist):
        x=xx+np.rint(dist*gx).astype(int)
        y=yy+np.rint(dist*gy).astype(int)
        px=context[y,x].astype(np.int16)
        # RGB565 with one pair of bytes per date.
        return unpack(px)
    inner=sample(1)
    centre=sample(0)
    outer=sample(-2)
    # Measure the largest channel contrast, retaining saturated metal roofs.
    delta=inner-outer
    contrast=np.max(abs(delta),axis=2)
    texture=np.max(abs(inner-centre),axis=2)
    i,j=(1,0) if tag==1 else (0,1)
    jump=contrast[:,i]
    other=contrast[:,j]
    # Require a relatively flat interior and support on opposing sides.
    good=(jump>=24)&(jump>=other*1.16+5)&(jump>texture[:,i]*1.18)
    small=size<80
    if good.mean()<(.60 if small else .39):return False
    if np.hypot(gx[good].mean(),gy[good].mean())>.51:return False
    # A sliver of a displaced roof or a road marking will rarely have
    # a consistent new contour all the way round. Be stricter when neither
    # surface is flat, especially at sub-building scales.
    # A single dark shadow can conceal an unchanged roof. If the other
    # date is uniformly dark blue, there is no visible ground to compare.
    background=inner[:,j]
    if np.mean((background.mean(axis=1)<76)&(background[:,2]>background[:,0]+10))>.58:
        return False
    if size<160 and (np.median(other)>8 or np.median(texture[:,i])>8 or np.median(jump)<56):
        return False
    # Thin dark residuals along vegetation, water or a shifted shadow
    # rarely have a stable roof colour. Preserve distinct red and blue roofs.
    if size>=96:
        mid=np.median(inner[:,i],axis=0)
        under=np.median(background,axis=0)
        cool=mid[1]>=mid[0]+13 and mid[2]>=mid[0]+13
        soil=under[1]>=under[0]+16 and under[2]>=under[0]+8
        if mid.mean()<158 and mid[2]-mid[1]<35 and (
                (cool and mid.mean()<118) or (soil and np.median(jump)<90)):
            return False
    colour=inner[:,i]
    spread=np.median(np.max(abs(colour-np.median(colour,axis=0)),axis=1))
    if size<180 and (spread>8 or np.median(texture[:,i])>10 or np.median(other)>16):
        if good.mean()<.9 or np.median(jump)<82:return False
    if size>=160 and np.median(jump)<50 and good.mean()<.72:return False
    if size>=180 and spread>12:
        if good.mean()<.60 or np.median(jump)<48:return False
    if size>=80 and np.median(other)>29 and good.mean()<.72:return False
    # Stable texture underneath a lighting change is evidence against
    # demolition. Compare aligned interior pixels away from mixed edges.
    if size>=64:
        stride=max(1,int(math.sqrt(size/500)))
        ry,rx=np.nonzero((mask & ~outline)[::stride,::stride])
        if len(ry)>=24:
            pix=context[ry*stride+top-1,rx*stride+left-1].astype(np.int16)
            hi,lo=pix[:,::2],pix[:,1::2]
            val=(hi&248)*3+(((hi&7)<<5)|((lo>>3)&28))*6+((lo&31)<<3)
            val=val-val.mean(axis=0)
            std=val.std(axis=0)
            if min(std)>42 and (val[:,0]*val[:,1]).mean()>.85*std[0]*std[1]:
                return False
    # Linear mid-road fragments tend to end without a physical end wall.
    if size>=80:
        xy=np.column_stack([xx-xx.mean(),yy-yy.mean()])
        eig,axes=np.linalg.eigh(xy.T@xy)
        if eig[1]>10*eig[0]:
            along=xy@axes[:,1]
            end_width=max(1.5,np.ptp(along)*.045)
            for end in (along<along.min()+end_width,along>along.max()-end_width):
                if np.mean(jump[end]>=24)<.48:return False
    if small:
        roof=inner[:,i]
        spread=np.median(np.max(abs(roof-np.median(roof,axis=0)),axis=1))
        if spread>max(10.,np.median(jump)*.24):return False
        if np.median(jump)<38 or np.median(texture[:,i])>.33*np.median(jump):return False
    return True


def roof_plane(context,mask,outline,top,left,tag,threshold):
    """Look for a formerly shadow-bounded roof now open to its surroundings.
    The second date may have *brighter* ground than the original roof.
    """
    h,w=mask.shape
    if min(h,w)<12 or mask.sum()<.33*h*w:return False
    # Sample exterior and interior along the normal in the same positions.
    y,x=np.nonzero(outline)
    step=max(1,len(y)//480)
    y,x=y[::step],x[::step]
    field=blur(mask.astype(np.uint8)*255,2).astype(float)
    dx=field[y,x+1]-field[y,x-1]
    dy=field[y+1,x]-field[y-1,x]
    norm=np.maximum(1,np.hypot(dx,dy))
    dx/=norm
    dy/=norm
    def at(distance):
        col=left-1+x+np.rint(distance*dx).astype(int)
        row=top-1+y+np.rint(distance*dy).astype(int)
        pixels=context[row,col].astype(np.int16)
        return unpack(pixels)
    inner=at(3)
    outer=at(-5)
    farther=at(-9)
    i,j=tag%2,1-tag%2
    # Reject trees, vegetated drifts and strongly coloured soil.
    rgb=inner[:,i]
    if np.mean((np.ptp(rgb,axis=1)<=58)&(rgb[:,1]<rgb[:,0]+14))<.66:return False
    lum=lambda a: (a[:,:,0]*3+a[:,:,1]*6+a[:,:,2])/10
    inside,out,far=map(lum,(inner,outer,farther))
    edge=inside-out
    strong=(edge[:,i]>35)&(out[:,i]<85)
    if strong.mean()<.56 or np.hypot(dx[strong].mean(),dy[strong].mean())>.34:return False
    # The former shadow must have vanished, including a band beyond
    # the facade. Exclude roof repaint and similar nearby shifted roofs.
    if np.median(edge[:,i])<48 or np.median(abs(edge[:,j]))>32:return False
    opened=(out[:,j]-out[:,i]>=max(39,threshold))&(far[:,j]>86)
    if opened.mean()<.60 or np.mean(out[:,j]<75)>.19:return False
    if np.mean(inside[:,j]<75)>.18:return False
    if np.median(abs(edge[:,j]))>.47*np.median(edge[:,i]):return False
    return True


def unpack(pixels):
    hi,lo=pixels[:,::2],pixels[:,1::2]
    return np.stack([hi&248, ((hi&7)<<5)|((lo>>3)&28), (lo&31)<<3],axis=2)


def light_roof(context,mask,outline,top,left,tag,threshold,metal=False):
    """Check a pale roof against the *same* boundary on the other date.
    Large metal roofs may have almost no visible shadow on cleared ground.
    Require a uniform plane, new edges on opposing sides and broad change.
    """
    size=int(mask.sum())
    h,w=mask.shape
    if min(w,h)<17 or size<.16*w*h:return False
    step=max(1,int(math.sqrt(size/1200)))
    y,x=np.nonzero((mask & ~outline)[::step,::step])
    if len(y)<50:return False
    colors=unpack(context[y*step+top-1,x*step+left-1].astype(np.int16))
    i,j=tag%2,1-tag%2
    plane=colors[:,i]
    if np.median(np.max(abs(plane-np.median(plane,axis=0)),axis=1))>16:return False
    # Small bright patches are also common on roads and equipment.
    # Only keep the smaller ones when the surface is particularly uniform.
    if size<1500 and plane.mean(axis=1).std()>8:return False
    diff=abs(plane-colors[:,j])
    if np.mean((diff.mean(axis=1)+diff.max(axis=1))*.5>=max(26,threshold))<.68:return False
    if not metal and np.mean(colors[:,j].min(axis=1)>=164)>.4:return False
    if metal:
        # A cloudy blue-grey roof can be darker than its surroundings.
        # Require a broad, flat surface with consistent colour.
        if size<1600 or min(h,w)<24 or plane.mean(axis=1).std()>14:return False
        if np.mean(plane[:,2]-plane[:,0]>=8)<.70:return False
    y,x=np.nonzero(outline)
    # np.nonzero returns row order. A regular stride can pick just one
    # facade when most rows have two edge pixels. Jitter the sample bins.
    if len(y)>4096:
        ids=((np.arange(4096)+np.random.default_rng(0).random(4096))*len(y)/4096).astype(int)
        y,x=y[ids],x[ids]
    field=blur(mask.astype(np.uint8)*255,2)
    dx=field[y,x+1].astype(float)-field[y,x-1]
    dy=field[y+1,x].astype(float)-field[y-1,x]
    mag=np.maximum(1,np.hypot(dx,dy))
    dx/=mag
    dy/=mag
    def sample(dist):
        row=y+top-1+np.rint(dy*dist).astype(int)
        col=x+left-1+np.rint(dx*dist).astype(int)
        return unpack(context[row,col].astype(np.int16))
    inner=sample(3)
    outer=sample(-4)
    contrast=inner-outer
    jump=contrast[:,i].mean(axis=1)
    # Include chromatic edges so that a repainted roof is not a new building.
    prior=abs(contrast[:,j]).mean(axis=1)
    # Even weak edges can trace an unchanged roof in a different colour.
    # A consistent signed step on the earlier outline is a repaint veto.
    old_step=contrast[:,j]
    if np.max(np.mean(old_step>22,axis=0))>.72 or np.max(np.mean(old_step<-22,axis=0))>.72:
        return False
    if metal:
        # Project RGB steps onto the prevailing colour transition. Isolated
        # road edges and mixed land cover rarely agree on opposite sides.
        steps=contrast[:,i]
        direction=np.median(steps,axis=0)
        jump=steps@direction/max(1.,np.linalg.norm(direction))
        prior=abs(contrast[:,j]).max(axis=1)
        if np.median(jump)<38 or np.mean(jump>27)<.68:return False
    fresh=(jump>33)&(jump>prior*1.4+10)
    if fresh.mean()<.57 or np.median(prior)>35:return False
    if np.hypot(dx[fresh].mean(),dy[fresh].mean())>.34:return False
    # Check the short end walls of long buildings as well as their sides.
    points=np.column_stack((x-x.mean(),y-y.mean()))
    eig,axes=np.linalg.eigh(points.T@points)
    if eig[1]>3.5*eig[0]:
        pos=points@axes[:,1]
        margin=max(2,np.ptp(pos)*.025)
        for end in (pos<pos.min()+margin,pos>pos.max()-margin):
            if np.mean(jump[end]>28)<.4:return False
    return True


def isolate_roofs(evidence,tag,cancel,mode="shadow"):
    """Reuse the faint plane after both difference passes. A halo prevents
    changes of segmentation at strip boundaries. No full RGB copy required.
    """
    k=2 if tag==2 else 4
    rows=max(8,min(256,4_000_000//evidence.shape[1]))
    for start in range(0,len(evidence),rows):
        if cancel and cancel.is_set():raise InterruptedError
        end=min(start+rows,len(evidence))
        top=max(0,start-24)
        data=evidence[top:end+24]
        r,g,b=roof_channels(data,k)
        valid=data[:,:,0]!=255
        if mode!="shadow":
            if mode=="metal":
                roof=valid&(b>=124)&(b>=r+8)&(b>=g)&(g>=r-8)&(g>=80)
            else:
                roof=(np.minimum(np.minimum(r,g),b)>=176)&valid
            # Erode thin walkways and panel bridges, then restore the perimeter.
            radius={"wide":10,"metal":6,"pale":3}[mode]
            core=blur(roof.astype(np.uint8)*255,radius)>=(205 if mode=="metal" else 222)
            plane=blur(core.astype(np.uint8)*255,radius)>=48
        else:
            lum=(r*3+g*6+b)//10
            roof=(blur(lum.astype(np.uint8),2)>=96)&valid
            # Separate rows at the narrow, dark gaps between buildings.
            core=blur(roof.astype(np.uint8)*255,5)>=221
            plane=blur(core.astype(np.uint8)*255,5)>=43
        value=plane.astype(np.uint8)
        if not valid.all():
            value[plane&(blur(valid.astype(np.uint8)*255,10)<255)]|=GAP
            value[~valid]=255
        evidence[start:end,:,1]=value[start-top:end-top]


def roof_channels(data,k):
    hi=data[:,:,k].astype(np.int16)
    lo=data[:,:,k+1].astype(np.int16)
    return hi&248,((hi&7)<<5)|((lo>>3)&28),(lo&31)<<3


def block_roofs(evidence,tag,cancel,radius,threshold,level):
    """Find concentrations of shadows opening onto clear ground at 1/4 scale.
    Only segment roofs near these areas, at full resolution. Keep the sampling
    grid anchored to the image and enough overlap for both filters at seams.
    """
    k=4 if tag==1 else 2
    rows=max(32,min(512,2_000_000//evidence.shape[1]//4*4))
    any_zone=False
    for start in range(0,len(evidence),rows):
        if cancel and cancel.is_set():raise InterruptedError
        end=min(len(evidence),start+rows)
        top=max(0,start-96)
        sample=evidence[top:end+96:4,::4]
        sr,sg,sb=roof_channels(sample,k)
        lum=(3*sr+6*sg+sb)//10
        r,g,b=roof_channels(sample,6-k)
        other=(3*r+6*g+b)//10
        opened=(sample[:,:,0]!=255)&(sg<=sr+12)&(lum<84)&(other>103)&(other-lum>=max(42,threshold))
        def fraction(mask):
            return blur(mask.astype(np.uint8)*255,11)
        zones=(fraction(opened)>=43)&(fraction(other<86)<41)&(blur(other.astype(np.uint8),11)>=124)
        # Isolated clearings at intersections and in tree cover are common.
        zones &= blur(zones.astype(np.uint8)*255,9)>=90
        target=evidence[start:end,:,1]
        target[:]=0
        if not zones.any():continue
        area=blur(zones.astype(np.uint8)*255,7)>9
        # Skip the inactive margins of wide strips.
        columns=np.flatnonzero(area.any(axis=0))
        if not len(columns):continue
        any_zone=True
        left=max(0,columns[0]*4-16)
        right=min(evidence.shape[1],columns[-1]*4+20)
        data=evidence[top:end+96,left:right]
        active=np.repeat(np.repeat(area[:,left//4:(right+3)//4],4,0),4,1)
        valid=data[:,:,0]!=255
        r,g,b=roof_channels(data,k)
        lum=(3*r+6*g+b)//10
        neutral=(g<=r+12)&(b>=r-32)&(b<=r+49)
        roof=valid&neutral&(lum>=level)&active[:len(valid),:right-left]
        core=blur(roof.astype(np.uint8)*255,radius)>=190
        plane=blur(core.astype(np.uint8)*255,radius)>=79
        # Preserve the dark line between two rows even inside a coarse pass.
        plane &= blur(lum.astype(np.uint8),1)>=69
        value=plane.astype(np.uint8)
        if not valid.all():
            value[plane&(blur(valid.astype(np.uint8)*255,8)<255)]|=GAP
            value[~valid]=255
        target[:,left:right]=value[start-top:end-top]
    return any_zone


def block_boundary(context,mask,outline,top,left,tag,threshold):
    """A roof needs dark gaps on opposing sides that vanish on the other date."""
    size=int(mask.sum())
    if size<.24*mask.size:return False
    y,x=np.nonzero(outline)
    if len(y)>768:
        ids=((np.arange(768)+np.random.default_rng(0).random(768))*len(y)/768).astype(int)
        y,x=y[ids],x[ids]
    field=blur(mask.astype(np.uint8)*255,1).astype(np.float32)
    dx=field[y,x+1]-field[y,x-1]
    dy=field[y+1,x]-field[y-1,x]
    norm=np.maximum(1,np.hypot(dx,dy))
    dx/=norm
    dy/=norm
    def sample(dist):
        row=top-1+y+np.rint(dist*dy).astype(int)
        col=left-1+x+np.rint(dist*dx).astype(int)
        rgb=unpack(context[row,col].astype(np.int16))
        return (rgb[:,:,0]*3+rgb[:,:,1]*6+rgb[:,:,2])*.1
    i,j=tag%2,1-tag%2
    d=2 if size<360 else 3 if size<1050 else 5
    inner=sample(d)
    outer=sample(-d)
    edge=inner-outer
    clear=(outer[:,j]-outer[:,i]>=max(34,threshold))&(outer[:,j]>91)
    dark=(edge[:,i]>29)&(outer[:,i]<89)
    good=dark&clear
    if dark.mean()<.48 or good.mean()<.39:return False
    if np.hypot(dx[good].mean(),dy[good].mean())>.40:return False
    if np.median(edge[:,i])<32 or np.median(abs(edge[:,j]))>32:return False
    if np.mean(inner[:,j]<80)>.20 or np.mean(outer[:,j]<80)>.22:return False
    # If the same roof is still visible, only its surroundings changed.
    if np.mean(abs(inner[:,j]-inner[:,i])<10)>.74:return False
    # Reject unchanged structures under a global exposure or shadow shift.
    if np.median(abs(edge[:,j]))>.55*np.median(edge[:,i]):return False
    if np.mean(edge[:,j]>19)>.42:return False
    return True


# Surface isolation for roofs built on light soil and roofs on smaller lots.
EXTRA=(("neutral",5,450),("warm",2,220),("slate",2,110),("blue",1,120),("white",5,360),("chalk",2,135),("white",2,90),("row",1,24))


SURFACE_MODES=frozenset(mode for mode,_,_ in EXTRA)

def surfaces(evidence,tag,cancel,mode,radius):
    k=4 if tag==1 else 2
    rows=max(8,min(384,1_600_000//evidence.shape[1]))
    for start in range(0,len(evidence),rows):
        if cancel and cancel.is_set():raise InterruptedError
        end=min(len(evidence),start+rows)
        top=max(0,start-20)
        data=evidence[top:end+20]
        r,g,b=roof_channels(data,k)
        y=(r*3+g*6+b)//10
        if mode=="row":
            roof=(y>184)&(b>=r-10)&(g>=r-8)
        elif mode in ("white","chalk"):
            roof=(y>=(200 if mode=="white" else 181))&(b>=r-12)&(g<=r+26)
        elif mode=="slate":
            roof=(y>=105)&(y<=161)&(b>=r-7)&(g<=r+26)&(b<=r+58)
        elif mode=="warm":
            roof=(r>=130)&(r>g+12)&(b>=g-8)&(r>=b+8)
        elif mode=="blue":
            roof=(b>=131)&(b>=g+20)&(b>=r+37)
        else:
            roof=(y>=125)&(g<=r+27)&(b>=r-6)&(g<=b+11)
        valid=data[:,:,0]!=255
        if mode=="row":
            local=blur(y.astype(np.uint8),4)
            plane=valid&roof&(y>local.astype(np.int16)+8)
            # Restrict the component scan to dense groups.
            plane &= blur(plane.astype(np.uint8)*255,10)>=23
            value=plane.astype(np.uint8)
            if not valid.all():
                value[plane&(blur(valid.astype(np.uint8)*255,18)<255)]|=GAP
            evidence[start:end,:,1]=value[start-top:end-top]
            continue
        core=blur((roof&valid).astype(np.uint8)*255,radius)>=198
        plane=blur(core.astype(np.uint8)*255,radius)>=55
        value=plane.astype(np.uint8)
        if not valid.all():
            value[plane&(blur(valid.astype(np.uint8)*255,9)<255)]|=GAP
            value[~valid]=255
        evidence[start:end,:,1]=value[start-top:end-top]


def open_ground(context,top,left,h,w,tag):
    """Reject busy or shadow-heavy neighbourhoods on the non-roof date.
    This limits the extra passes to open sites. Older passes still cover
    individual buildings embedded in dense urban fabric.
    """
    pos=0 if tag==1 else 2
    window=context[max(0,top-25):top+h+25:max(2,(h+50)//28),
                   max(0,left-25):left+w+25:max(2,(w+50)//28)]
    r,g,b=roof_channels(window,pos)
    y=(3*r+6*g+b)//10
    n=y.size
    if np.count_nonzero(y<90)>.16*n or np.count_nonzero(y>219)>.18*n:return False
    if np.count_nonzero((y>105)&(y<218))<.57*n:return False
    edges=(abs(y[1:,1:]-y[1:,:-1])>26)|(abs(y[1:,1:]-y[:-1,1:])>26)
    return np.count_nonzero(edges)<.43*edges.size


def repeated_roof(context,mask,top,left,tag,threshold):
    """A row of narrow roofs needs multiple parallel new bright ridges.
    Sample cross-sections along the long axis, then compare the two dates.
    """
    y,x=np.nonzero(mask)
    if not 24<=len(x)<=380:return False
    pts=np.column_stack([x-x.mean(),y-y.mean()])
    eig,axes=np.linalg.eigh(pts.T@pts)
    if eig[1]<4*eig[0] or eig[1]>42*eig[0]:return False
    along,across=axes[:,1],axes[:,0]
    length,width=np.ptp(pts@along)+1,np.ptp(pts@across)+1
    if not 8<=length<=38 or not 2.5<=width<=10 or len(x)<length*width*.42:return False
    offsets=np.arange(-16,17)
    u=np.linspace(-.27,.27,7)[:,None]*length
    col=np.rint(left-1+x.mean()+u*along[0]+offsets*across[0]).astype(int)
    row=np.rint(top-1+y.mean()+u*along[1]+offsets*across[1]).astype(int)
    if row.min()<0 or col.min()<0 or row.max()>=len(context) or col.max()>=context.shape[1]:return False
    rgb=unpack(context[row,col].reshape(-1,4).astype(np.int16)).reshape(7,33,2,3)
    # Require a coherent step along the central strip and at least two
    # further peaks separated by dark gaps, absent on the other date.
    lum=rgb.mean(axis=3)
    hist=lum.mean(axis=0)
    a,b=hist[:,tag%2],hist[:,1-tag%2]
    peaks=np.flatnonzero((a[1:-1]>=a[:-2])&(a[1:-1]>a[2:])&(a[1:-1]>171))+1
    peaks=[k for k in peaks if 2<=k<=30 and
           min(a[k]-min(a[max(0,k-4):k]),a[k]-min(a[k+1:k+5]))>=28]
    if len(peaks)<3 or min(abs(k-16) for k in peaks)>1:return False
    band=slice(min(peaks)-1,max(peaks)+2)
    if np.std(b[band])>min(17,np.std(a[band])*.57):return False
    if np.ptp(a[band])<max(50,threshold*1.5):return False
    return np.mean(abs(a[band]-b[band]))>=max(15,threshold*.65)


def surface_boundary(context,mask,outline,top,left,tag,threshold,mode):
    """Check whether a new perimeter appears against formerly open ground."""
    size=int(mask.sum())
    if min(mask.shape)<8:return False
    y,x=np.nonzero(outline)
    if len(x)>640:
        idx=((np.arange(640)+np.random.default_rng(0).random(640))*len(y)/640).astype(int)
        y,x=y[idx],x[idx]
    field=blur(mask.astype(np.uint8)*255,1).astype(np.float32)
    dx=field[y,x+1]-field[y,x-1]
    dy=field[y+1,x]-field[y-1,x]
    norm=np.maximum(1,np.hypot(dx,dy))
    dx/=norm
    dy/=norm
    def sample(dist):
        row=top-1+y+np.rint(dist*dy).astype(int)
        col=left-1+x+np.rint(dist*dx).astype(int)
        return unpack(context[row,col].astype(np.int16))
    i,j=tag%2,1-tag%2
    d=2 if size<650 else 3
    a,b=sample(d),sample(-d-1)
    step=a-b
    contrast=abs(step).max(axis=2)
    edge,old=contrast[:,i],contrast[:,j]
    jump=step[:,i].mean(axis=1)
    fresh=(edge>=30)&(edge>old*1.4+9)
    shadow=(b[:,i].mean(axis=1)<113)&(jump>=37)&((b[:,j]-b[:,i]).mean(axis=1)>36)
    change=abs(a[:,i]-a[:,j]).max(axis=1)
    def spread(colors):
        return np.median(abs(colors-np.median(colors,axis=0)).max(axis=1))
    other=spread(a[:,j])
    roof=spread(a[:,i])
    balance=np.hypot(dx[fresh].mean(),dy[fresh].mean()) if fresh.any() else 1.
    if size<1100:
        # A shadowed facade or parked vehicle on dark paving is not open ground.
        if np.median(a[:,j].mean(axis=1))<98:return False
        if mode!="slate" and np.median(edge)<55:return False
        if mode=="neutral" and shadow.mean()<.14:return False
        if mode in ("white","chalk") and shadow.mean()<.12:
            if fresh.mean()<.72 or np.median(old)>16:return False
    if mode!="blue" and size<320 and other>14 and shadow.mean()<.20:return False
    if mode=="slate":
        # Allow a grey roof similar in colour to the former ground when it
        # gains a distinct shadow beside a formerly smooth patch of land.
        return (fresh.mean()>=.53 and balance<.44 and shadow.mean()>=.23
                and np.median(old)<=20 and other<=17 and roof<=18
                and np.median(edge)>=max(36,threshold) and np.mean(change>=threshold)>=.34)
    if fresh.mean()<.59 or balance>.38:return False
    cast=shadow.mean()>=.27 and np.median(jump)>=48 and np.median(edge)>76
    if np.median(old)>(36 if cast else 25) or other>(28 if cast else 21):return False
    if np.median(edge)<42:return False
    if mode=='warm':
        if shadow.mean()<.17 or other>16:return False
    elif mode!='blue' and np.mean(jump>24)<.48 and shadow.mean()<.28:return False
    if np.median(change)<threshold and shadow.mean()<.25:return False
    if np.median(change)<threshold*.55:return False
    if roof>27 or (roof>22 and shadow.mean()<.24):return False
    return True


def decide(obj,labels,context,plane=0,threshold=30,mode="shadow"):
    """Compare A and B support along this same contour, in both directions."""
    top=min(r[0] for r in obj.runs)
    bottom=max(r[0] for r in obj.runs)
    left=min(r[1] for r in obj.runs)
    right=max(r[2] for r in obj.runs)
    w,h=right-left,bottom-top+1
    # Only the extent of the complete scene matters, never a tile seam.
    if min(top,left,labels.shape[0]-1-bottom,labels.shape[1]-right)<2:return 0
    if mode=="row" and obj.size>380:return 0
    if min(w,h)<(3 if mode=="row" else 4) or obj.size<w*h*.12:return 0
    # Bound scratch memory for very large merged changes. Such regions cannot
    # be assigned a single building direction with adequate evidence.
    if w*h>8_000_000:return 0
    data=np.zeros((h+2,w+2),np.uint8)
    for y,l,r in obj.runs:
        data[y-top+1,l-left+1:r-left+1]=labels[y,l:r]
    mask=data!=0
    outline=mask.copy()
    outline[1:-1,1:-1]&=~(mask[2:,1:-1]&mask[:-2,1:-1]&mask[1:-1,2:]&mask[1:-1,:-2])
    rim=data[outline]
    if np.any(rim&GAP):return 0
    if plane and mode in SURFACE_MODES and not open_ground(context,top,left,h,w,plane):
        return 0
    if mode=="row":
        return plane if repeated_roof(context,mask,top,left,plane,threshold) else 0
    if not building_shape(mask,outline,obj.size,plane,mode in ("block","neutral","chalk","slate")):return 0
    if plane:
        if min(top,left,labels.shape[0]-1-bottom,labels.shape[1]-right)<10:return 0
        args=(context,mask,outline,top,left,plane,threshold)
        if mode in SURFACE_MODES:ok=surface_boundary(*args,mode)
        elif mode=="block":ok=block_boundary(*args)
        elif mode=="shadow":ok=roof_plane(*args)
        else:ok=light_roof(*args,metal=mode=="metal")
        return plane if ok else 0
    def ratio(bit):
        return np.count_nonzero(rim&bit)/rim.size
    def support(mat,edge,new,other,reverse):
        roof=np.count_nonzero(data&mat)/obj.size
        visible=ratio(edge)
        novel=ratio(new)
        absent=1-ratio(other)
        if obj.size<65 and (visible<.78 or novel+absent<1.13):return False
        if roof<.56 or visible<.60:return False
        if novel<.33 or novel-ratio(reverse)<.26:return False
        # Veto outlines present in both frames, including strong recolouring.
        if absent<.18:return False
        return novel+absent>=.83
    if support(MAT_B,EDGE_B,NEW_B,EDGE_A,NEW_A):tag=1
    elif support(MAT_A,EDGE_A,NEW_A,EDGE_B,NEW_B):tag=2
    else:return 0
    return tag if verify_boundary(context,mask,outline,top,left,tag,obj.size) else 0


class Component:
    """Spans of a live 8-connected component; large objects use a stable identifier."""
    __slots__=("parent","size","runs")
    def __init__(self):
        self.parent=None
        self.size=0
        self.runs=[]
    def root(self):
        obj=self
        while obj.parent is not None:
            obj=obj.parent
        if obj is not self:
            self.parent=obj
        return obj
    def join(self,other):
        a,b=self.root(),other.root()
        if a is b:return a
        if b.size>a.size:a,b=b,a
        b.parent=a
        a.size+=b.size
        a.runs.extend(b.runs)
        b.runs.clear()
        return a


def scan(labels,context,minimum,cancel,progress,accepted=None,boxes=None,plane=0,threshold=30,mode="shadow",visit=None,target=None):
    """Scanline components across all tile boundaries. Each retained object gets one vote."""
    counts={name:0 for name in NAMES}
    stats=dict(removed=0,retained=0,pixels=0,valid=0,objects=counts)
    prev=[]
    def commit(obj,tag):
        if tag and accepted is not None:
            if any(accepted[y,l:r].any() for y,l,r in obj.runs):return
        if not tag:stats['removed']+=1
        if tag:
            if boxes is not None and len(boxes)<160:
                boxes.append((tag,min(r[1] for r in obj.runs),min(r[0] for r in obj.runs),
                              max(r[2] for r in obj.runs),1+max(r[0] for r in obj.runs)))
            counts[NAMES[tag-1]]+=1
            stats["pixels"]+=obj.size
            stats["retained"]+=1
        if accepted is None or tag:
            dest=labels if accepted is None else accepted
            for y,l,r in obj.runs:
                dest[y,l:r]=tag
    # For narrow repeated roofs, require a second independent component
    # in the same neighbourhood. Retain at most 32 previous scanlines.
    nearby={}
    def finish(obj):
        if visit is not None:return visit(obj)
        tag=decide(obj,labels,context,plane,threshold,mode) if obj.size>=minimum else 0
        if not tag or mode!="row":return commit(obj,tag)
        if any(accepted[y,l:r].any() for y,l,r in obj.runs):return
        x=(min(r[1] for r in obj.runs)+max(r[2] for r in obj.runs))//2
        y=max(r[0] for r in obj.runs)
        ok=False
        for yy in range(y-26,y+1):
            for item in nearby.get(yy,()):
                if (item[0]-x)**2+(yy-y)**2>26**2:continue
                ok=True
                if item[1] is not None:
                    commit(item[1],tag)
                    item[1]=None
        if ok:commit(obj,tag)
        nearby.setdefault(y,[]).append([x,None if ok else obj])
    for y,row in enumerate(labels):
        if nearby:nearby.pop(y-32,None)
        if y%64==0:
            if cancel and cancel.is_set():raise InterruptedError
            if progress:progress(y)
        stats['valid']+=int(np.count_nonzero(row!=255))
        if not prev and not row.any():continue
        hit=(row>0)&(row<255) if target is None else row==target
        idx=np.flatnonzero(np.diff(hit,prepend=False,append=False))
        here=[]
        j=0
        for left,right in idx.reshape(-1,2).tolist():
            while j<len(prev) and prev[j][1]<left:j+=1
            obj=None
            k=j
            while k<len(prev) and prev[k][0]<=right:
                item=prev[k][2].root()
                obj=item if obj is None else obj.join(item)
                k+=1
            if obj is None:obj=Component()
            obj.runs.append((y,left,right))
            obj.size+=right-left
            here.append((left,right,obj))
        active={r[2].root() for r in here}
        for obj in {r[2].root() for r in prev}-active:finish(obj)
        prev=here
    for obj in {r[2].root() for r in prev}:finish(obj)
    return stats


def clean(evidence,cfg,cancel=None,progress=None,boxes=None,instances=None):
    if cfg.get('engine')!='instance':
        return geometry_clean(evidence,cfg,cancel,progress,boxes)
    from .instances import segment
    # Store probability bands on disk for large exports, use the original
    # geometry band as a prior. Swapping in strips bounds RAM usage.
    e=np.asarray(evidence)
    def report(pos):
        if progress:progress(pos*4//5)
    geometry_clean(e[:,:,:6],cfg,cancel,report)
    rows=max(1,min(256,1000000//e.shape[1]))
    for y in range(0,len(e),rows):
        if cancel and cancel.is_set():raise InterruptedError
        strip=e[y:y+rows]
        prior=strip[:,:,0].copy()
        strip[:,:,:2]=strip[:,:,6:8]
        strip[:,:,6]=prior
    def tail(pos):
        if progress:progress((4*len(e)+pos)//5)
    return segment(e[:,:,:6],cfg,cancel,tail,boxes,instances,e[:,:,6])


def geometry_clean(evidence,cfg,cancel=None,progress=None,boxes=None):
    """First accept clear outlines. Recheck larger faint roofs separately,
    without letting a faint connection fuse adjacent accepted buildings.
    """
    # Preserve shared backing storage without creating a memmap subclass on
    # every per-run slice when processing a streamed export.
    evidence=np.asarray(evidence)
    primary=evidence[:,:,0]
    faint=evidence[:,:,1]
    passes=(("pale",600),("wide",4000),("shadow",220),("metal",1600))
    # Coarse first for roofs with internal seams. The last, brighter pass
    # separates narrow lanes where low contrast merges adjacent buildings.
    scales=((7,84),(4,84),(2,84),(2,108))
    total=14+2*(len(passes)+len(scales)+len(EXTRA))
    stage=0
    def report(y):
        if progress:progress((stage*len(primary)+y)//total)
    def merge(extra):
        for name in NAMES:stats['objects'][name]+=extra['objects'][name]
        for key in ('pixels','retained','removed'):stats[key]+=extra[key]
        return extra['retained']
    context=evidence[:,:,2:]
    stats=scan(primary,context,cfg["minimum"],cancel,report,boxes=boxes)
    stage+=1
    stats['faint']=merge(scan(faint,context,max(96,cfg["minimum"]),cancel,report,primary,boxes))
    stats.update(separate=0,light_roofs=0,metal_roofs=0,block_roofs=0)
    for mode,minimum in passes:
        for tag in (2,1):
            stage+=1
            isolate_roofs(evidence,tag,cancel,mode)
            count=merge(scan(faint,context,max(minimum,cfg['minimum']),cancel,report,
                             primary,boxes,tag,cfg['threshold'],mode))
            stats['separate']+=count
            if mode=="metal":stats['metal_roofs']+=count
            elif mode!="shadow":stats['light_roofs']+=count
    for radius,level in scales:
        for tag in (2,1):
            stage+=1
            if not block_roofs(evidence,tag,cancel,radius,cfg['threshold'],level):continue
            minimum=max(42,6*radius*radius,cfg['minimum'])
            stats['block_roofs']+=merge(scan(faint,context,minimum,cancel,report,primary,boxes,
                                             tag,cfg['threshold'],mode="block"))
    stats['surface_roofs']=0
    for mode,radius,minimum in EXTRA:
        if mode=="row" and cfg["minimum"]>380:
            stage+=2
            continue
        for tag in (2,1):
            stage+=1
            surfaces(evidence,tag,cancel,mode,radius)
            stats['surface_roofs']+=merge(scan(faint,context,max(minimum,cfg['minimum']),cancel,report,
                                               primary,boxes,tag,cfg['threshold'],mode))
    from .footprints import refine,planes,proposals
    active=set()
    for tag in (1,2):
        for mode,minimum in (('bright',1500),('steel',700),('mixed',1850),('cool',2200)):
            stage+=1
            planes(evidence,tag,mode,blur,roof_channels,cancel)
            minimum=max(minimum,cfg["minimum"])
            def propose(obj):
                if obj.size>=minimum:
                    proposals(primary,context,tag,obj,mode,minimum,cfg["threshold"])
            scan(faint,None,0,cancel,report,visit=propose,target=1)
        if any(np.any(row==tag) for row in primary):active.add(tag)
    if active:
        # Stage the result on the scratch band; the seed scan must see
        # unmodified components even if a fit spans more than one seed.
        faint[:]=primary
        for tag in (1,2):
            def draw(obj):
                result=refine(primary,context,tag,obj)
                if result is None:return
                roi,shape,seed=result
                dest=faint[roi]
                if shape.sum()<cfg['minimum'] or np.any(shape&(dest!=0)&(dest!=tag)):return
                dest[seed]=0
                dest[shape]=tag
            stage+=1
            if tag in active:
                scan(primary,None,0,cancel,report,visit=draw,target=tag)
        primary[:]=faint
        if boxes is not None:boxes.clear()
        stats.update(retained=0,pixels=0)
        for tag in (1,2):
            name=NAMES[tag-1]
            stage+=1
            if tag not in active:continue
            stats["objects"][name]=0
            def collect(obj):
                stats['retained']+=1
                stats['pixels']+=obj.size
                stats['objects'][name]+=1
                if boxes is not None and len(boxes)<160:
                    boxes.append((tag,min(r[1] for r in obj.runs),min(r[0] for r in obj.runs),
                                  max(r[2] for r in obj.runs),1+max(r[0] for r in obj.runs)))
            scan(primary,None,0,cancel,report,visit=collect,target=tag)
    if progress:progress(len(primary))
    return stats


def patch(a,b,cfg):
    h,w=a.shape[:2]
    result=np.empty((h,w,channels(cfg)),np.uint8)
    for top in range(0,h,BLOCK):
        for left in range(0,w,BLOCK):
            t,l=max(0,top-HALO),max(0,left-HALO)
            end,stop=min(h,top+BLOCK),min(w,left+BLOCK)
            sl=np.s_[t:end+HALO,l:stop+HALO]
            result[top:end,left:stop]=votes(a[sl],b[sl],cfg)[top-t:end-t,left-l:stop-l]
    return result


def preview(data,params):
    """Input is two vertically stacked RGBA frames from this local browser."""
    with PREVIEW_LOCK,Image.open(io.BytesIO(data)) as frame:
        w,h=frame.size
        if h%2 or w*h>10_000_000 or frame.format!='PNG':
            raise ValueError("预览范围过大，请缩小窗口")
        a,b=np.split(np.asarray(frame.convert('RGBA')),2)
        cfg=options(params)
        labels=patch(a,b,cfg)
        boxes=[]
        details=[] if cfg['engine']=='instance' and params.get('details')=='1' else None
        stats=clean(labels,cfg,boxes=boxes,instances=details)
        if details is not None:stats['instances']=details
        stats["boxes"]=sorted(boxes,key=lambda box:(box[2],box[1]))
        labels=labels[:,:,0]
        layer=np.zeros((*labels.shape,4),np.uint8)
        layer[:,:,:3]=PALETTE[labels]
        layer[:,:,3]=np.where(labels==255,0,np.where(labels>0,255 if (params or {}).get("opaque")=="1" else 146,0))
        output=io.BytesIO()
        Image.fromarray(layer).save(output,'PNG',compress_level=1)
        return output.getvalue(),stats
