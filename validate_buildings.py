"""Reproducible controlled roof transfer experiment. Requires local sample TIFF."""
import sys,importlib.util
from wmtsdl import change
from pathlib import Path
from PIL import Image,ImageDraw
import io,numpy as np,base64
Image.MAX_IMAGE_PIXELS=None
f=Path(sys.argv[1])
with Image.open(f) as im:
    offsets=im.tag_v2[324]; counts=im.tag_v2[325];tables=im.tag_v2.get(347,b'')
def tile(x,y):
    i=y*460+x
    with f.open('rb') as src:
        src.seek(offsets[i]);buf=src.read(counts[i])
        if tables:buf=tables[:-2]+buf[2:]
        return np.asarray(Image.open(io.BytesIO(buf)).convert('RGB'))

# Hand-digitized roofs in local pixel coordinates on two 4-tile strips.
sites=[(169,148),(91,39)]
roofs=[
 (0,[(151,310),(309,251),(342,323),(188,386)]),
 (0,[(202,399),(338,347),(357,375),(217,428)]),
 (0,[(464,366),(568,320),(585,358),(481,403)]),
 (0,[(605,345),(614,332),(651,357),(641,370)]),
 (0,[(866,375),(922,355),(929,373),(873,393)]),
 (0,[(981,324),(998,316),(1010,341),(994,350)]),
 (1,[(73,58),(115,56),(120,96),(77,101)]),
 (1,[(242,122),(434,102),(437,143),(246,164)]),
 (1,[(364,24),(429,17),(440,100),(374,106)]),
 (1,[(202,218),(272,209),(274,229),(204,238)]),
 (1,[(527,65),(592,59),(596,85),(529,89)]),
 (1,[(508,146),(586,136),(591,162),(512,173)])]
# Holdout source strips, backgrounds and distractors are disjoint from tuning.
if "--holdout" in sys.argv:
    sites=[(170,151),(89,41),(88,42)]
    roofs=[
      (0,[(432,450),(524,462),(521,481),(430,468)]),
      (0,[(758,335),(796,340),(790,386),(752,381)]),
      (0,[(899,372),(929,377),(928,387),(951,390),(953,381),(975,384),(974,396),(1020,402),(1016,436),(890,414)]),
      (0,[(961,443),(981,445),(978,469),(957,468)]),
      (0,[(920,324),(980,332),(975,361),(916,352)]),
      (1,[(354,71),(373,65),(382,96),(364,102)]),
      (1,[(634,141),(720,115),(725,133),(640,157)]),
      (1,[(678,194),(750,170),(757,186),(684,211)]),
      (1,[(214,2),(231,6),(225,21),(209,16)]),
      (1,[(923+22*np.cos(a),47+22*np.sin(a)) for a in np.linspace(0,2*np.pi,40)]),
      (2,[(784,170),(819,170),(818,194),(787,195)]),
      (2,[(504,143),(585,96),(599,116),(515,166)])]
def jpeg(a):
    stream=io.BytesIO()
    Image.fromarray(a).save(stream,'JPEG',quality=83)
    return np.asarray(Image.open(stream).convert("RGBA"))
def cases():
    strips=[np.hstack([tile(x+i,y) for i in range(4)]) for x,y in sites]
    for k in range(36):
        x,y=([167,197,90,163,201,165][k//6]+k%6,[102,91,39,148,92,101][k//6])
        if "--holdout" in sys.argv:
            x,y=([158,188,94,160,209,183][k//6]+k%6,[106,93,43,145,93,98][k//6])
        a=tile(x,y).copy()
        b=a.copy()
        ref=np.zeros(a.shape[:2],np.uint8)
        if k<24:
            ri,poly=roofs[k%12]
            if ri==0:poly=[(u,v-256) for u,v in poly]
            mask=Image.new("L",(1024,256))
            ImageDraw.Draw(mask).polygon(poly,fill=1)
            yy,xx=np.nonzero(np.asarray(mask))
            u,v=xx-xx.min()+(255-np.ptp(xx))//2,yy-yy.min()+(255-np.ptp(yy))//2
            tag=1+(k+k//12)%2
            (b if tag==1 else a)[v,u]=strips[ri][yy,xx]
            ref[v,u]=tag
        # Different non-building changes, including roads, shadow and fields.
        if k%4==0:b[24:64,24:92]=[181,147,97] if "--holdout" in sys.argv else [194,160,77]
        if k%4==1:b[21:31,8:242]=150 if '--holdout' in sys.argv else 166
        if k%4==2:b[34:78,32:98]=b[34:78,32:98]*.55
        if k%4==3:b[31:71,36:93]=tile(95 if "--holdout" in sys.argv else 94,40)[31:71,36:93]
        a=np.roll(a,((k%5)-2,2-(k%4)),(0,1))
        b=np.clip(b.astype(float)*[1.09,.96,1.04]+[6,5,-7],0,255).astype(np.uint8)
        yield jpeg(a),jpeg(b),ref
def run(model,a,b):
    cfg=model.options()
    out=model.patch(a,b,cfg)
    stats=model.clean(out,cfg)
    return out[:,:,0],stats
def score(mask,ref):
    tag=int(ref.max())
    if not tag:return 0.
    # At most one truth object per case. Compare each individual component.
    pred=mask==tag
    best=0.
    for y,x in zip(*np.nonzero(pred&(ref>0))):
        if not pred[y,x]:continue
        todo=[(int(y),int(x))]
        hit=size=0
        while todo:
            j,i=todo.pop()
            if not(0<=j<len(pred) and 0<=i<len(pred[0]) and pred[j,i]):continue
            pred[j,i]=False
            size+=1
            hit+=int(ref[j,i]>0)
            todo.extend((j+dy,i+dx) for dy in (-1,0,1) for dx in (-1,0,1))
        best=max(best,hit/(size+np.count_nonzero(ref)-hit))
    return best
if __name__=="__main__":
    models=[change]
    if len(sys.argv)>2 and sys.argv[2]!='--holdout':
        spec=importlib.util.spec_from_file_location("old",sys.argv[2])
        old=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        models.insert(0,old)
    totals=np.zeros((len(models),3),int)
    for k,(a,b,ref) in enumerate(cases()):
        row=[]
        for i,m in enumerate(models):
            mask,stats=run(m,a,b)
            iou=score(mask,ref)
            row.append((stats["retained"],round(float(iou),3)))
            totals[i]+=[int(iou>=.5),stats["retained"],int(ref.any())]
        print(k,int(ref.max()),row)
    print('Correct, reported, targets:',totals)
