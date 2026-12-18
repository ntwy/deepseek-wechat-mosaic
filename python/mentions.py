"""Optional leading @-group layout. The priors contain single-character counts only."""
from pathlib import Path
from itertools import product
import gzip
import math
import numpy as np

def log_priors(page):
    cnt=np.ones((2,page.zh))
    with gzip.open(Path(__file__).parent/'lex'/'nr.gz','rt',encoding='utf8') as f:
        for line in f:
            ch,a,b=line.split()
            k=page.index.get(ch,page.zh)
            if k<page.zh:cnt[:,k]+=int(a),int(b)
    return np.log(cnt/cnt.sum(1,keepdims=True))

def leading(page,info):
    pts=page.rows[0]
    if info['digit']>=0 or len(pts)<2:return None
    # A run of regularly spaced, legible letters gives an independent right endpoint.
    start=min(info['visible'],default=0)
    if start<3 or start>13:return None
    end=pts[0][0]
    scale=page.s
    x0=page.x0
    pri=log_priors(page)
    w=(end-x0)/scale
    options=[]
    # Measure @ independently of a Han glyph. Allow icon fallback and the two
    # common Android whitespace advances. Only accept corroborated group breaks.
    sign=page.index['@']
    xx=x0+np.arange(-round(5*scale),round(5*scale)+1)
    val,_,_=page.sample_costs(0,xx)
    if val[:,sign].min()>21:return None
    def groups():
        for n in range(1,4):
            for ns in product(range(1,5),repeat=n):
                remain=w-sum(ns)*51.65-45*n
                if not 9*n<=remain<=42*n:continue
                for spaces in product((13.,20.,26.,30.,35.,39.),repeat=n-1):
                    rest=remain-sum(spaces)
                    if not 10<=rest<=42:continue
                    pos=[]
                    u=0
                    for count,gap in zip(ns,spaces+(rest,)):
                        pos.append((u,count))
                        u+=45+count*51.65+gap
                    yield pos
    paths=list(groups())
    if not paths or len(paths)>3500:return None
    def coords(u):
        return round(x0+u*scale)
    signs=sorted({coords(u)+i for path in paths for u,count in path for i in range(-3,4)})
    v,_,_=page.sample_costs(0,signs)
    ac={x:float(v[i,sign]) for i,x in enumerate(signs)}
    def checked(path):
        return all(min(ac[coords(u)+i] for i in range(-3,4))<17 for u,_ in path[1:])
    paths=[path for path in paths if checked(path)]
    if not paths:return None
    xs=sorted({coords(u+45+51.65*j)+dx for path in paths for u,n in path for j in range(n) for dx in range(-3,4)})
    v,_,_=page.sample_costs(0,xs)
    loss=v[:,:page.zh]
    table={x:i for i,x in enumerate(xs)}
    # Retain uncertainty in both position and identity. Never let the fill-mask
    # model turn an @-mention into a grammatically likely phrase.
    cache={}
    for path in paths:
        blocks=[]
        score=0.
        for u,count in path:
            if (u,count) not in cache:
                best=None
                for dx in range(-3,4):
                    a=coords(u)+dx
                    atcost=min((ac[a+j] if a+j in ac else 100)+.5*abs(j) for j in range(-2,3))
                    cost=atcost*.45+abs(dx)*.42
                    cand=[]
                    for j in range(count):
                        x=coords(u+45+51.65*j)+dx
                        # Independent rounding at either side of a script boundary.
                        q=loss[table[x]]
                        for step in (-1,1):
                            if x+step in table:q=np.minimum(q,loss[table[x+step]]+1.25)
                        q=q-pri[min(j,1)]
                        k=np.argsort(q)[:6]
                        cost+=float(q[k[0]]+1.2*np.log(1+np.exp(q[k[0]]-q[k[1]])))
                        cand.append((x,''.join(page.bank.chars[t] for t in k),round(float(q[k[1]]-q[k[0]]),2)))
                    if best is None or cost<best[0]:best=(cost,a,cand)
                cache[u,count]=best
            cost,a,cand=cache[u,count]
            score+=cost
            blocks.append((a,cand))
        # Ink in a presumed space contradicts the layout.
        y=page.ys-page.y(0)
        for i,(a,chars) in enumerate(blocks):
            nextx=blocks[i+1][0] if i+1<len(blocks) else end
            region=(page.cols>=chars[-1][0]+page.size)&(page.cols<nextx)
            score+=20*float(page.q[(y>=-.89*page.size)&(y<.15*page.size)][:,region].sum())
        options.append((score,blocks))
    if not options:return None
    score,blocks=min(options,key=lambda o:o[0])
    # Avoid converting ordinary sentences with sparse samples to person names.
    strong=sum(c[0][2]>1.4 for _,c in blocks)
    if not strong or (len(blocks)==1 and val[:,sign].min()>8):return None
    return dict(drop=start,blocks=blocks,reading=' '.join('@'+''.join(ch[1][0] for ch in chars) for _,chars in blocks))
