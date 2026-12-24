"""Verify proposed buildings against both dates before publishing an instance."""
import numpy as np
from . import change, footprints


def weak_sides(roof, other, valid, bounds, c, t):
    """Test cross-edge contrast along the four oriented sides of a strip."""
    left, right, top, bottom = bounds
    z = np.linspace(.09, .91, 24)
    u = left + (right-left)*z
    v = top + (bottom-top)*z
    supported = 0
    for p, q, du, dv in ((left,v,1,0), (right,v,-1,0),
                         (u,top,0,1), (u,bottom,0,-1)):
        def sample(offset):
            x = np.rint((p+du*offset)*c - (q+dv*offset)*t).astype(int)
            y = np.rint((p+du*offset)*t + (q+dv*offset)*c).astype(int)
            ok = (x>=0)&(y>=0)&(x<roof.shape[1])&(y<roof.shape[0])
            x = x.clip(0,roof.shape[1]-1)
            y = y.clip(0,roof.shape[0]-1)
            return roof[y,x], other[y,x], ok & valid[y,x]
        a,b,inside = sample(2)
        d,e,outside = sample(-3)
        use = inside & outside
        if use.sum() < 12:
            return False  # insufficient coverage
        edge = abs(a-d)
        if np.mean(((edge>24)&(edge>abs(b-e)+10))[use]) >= .45:
            supported += 1
    return supported < 2


def rejection(e, mask, left, top, tag, origin, support=None, prior=None):
    """Return a reason or None. 'roof' always means the date with a building."""
    geometry = origin == 'from_geometry'
    size = int(mask.sum())
    if geometry:
        # Protect broad changes and groups of small neighbouring buildings.
        if size >= 1000 or (size >= 320 and support >= .08):
            return None
        if prior is not None:
            pad = 24
            block = prior[max(0,top+1-pad):top+mask.shape[0]-1+pad,
                          max(0,left+1-pad):left+mask.shape[1]-1+pad]
            if np.count_nonzero(block==tag) >= 1.25*size:
                return None
    y,x = np.nonzero(mask)
    y += top
    x += left
    y0 = max(0,y.min()-8)
    x0 = max(0,x.min()-8)
    crop = e[y0:y.max()+9,x0:x.max()+9]
    y -= y0
    x -= x0
    valid = crop[:,:,0] != 255
    key = 2 if tag==1 else 0
    roof = footprints.luminance(crop[:,:,2:6],key)
    other = footprints.luminance(crop[:,:,2:6],2-key)
    s = np.zeros(roof.shape,np.uint8)
    s[y,x] = 255
    ring = (s==0)&(change.blur(s,5)>20)&valid
    if ring.sum() < 20:
        return None
    core = (s>0)&(change.blur(s,2)>230)
    if core.sum() < 6:
        core = s>0
    dark = np.mean(roof[ring]<110)
    old_dark = np.mean(other[ring]<110)
    # When the entire neighbourhood brightens, the former building's
    # shadow often becomes a confident reverse-direction prediction.
    if not geometry and old_dark>.42 and old_dark-dark>.25 and np.mean(other[core]<106)>.25:
        return 'shadow_reversal'
    # Small bright clutter on a pre-existing textured boundary.
    if (size<320 and old_dark>.20 and dark-old_dark<.12
            and roof[core].mean()>200 and roof[core].std()>15):
        return 'bright_clutter'
    step = max(1,size//1200)
    angle,_ = footprints.angles(x[::step],y[::step])
    c,t = np.cos(angle),np.sin(angle)
    u,v = x*c+y*t,y*c-x*t
    width,height = np.ptp(u)+1,np.ptp(v)+1
    if geometry and support<.08 and size/(width*height)<.65:
        return 'weak_fragment'
    if not geometry and max(width,height)>3.5*min(width,height):
        bounds = u.min()-.5,u.max()+.5,v.min()-.5,v.max()+.5
        if weak_sides(roof,other,valid,bounds,c,t):
            return 'open_strip'
    return None
