"""Fit the location of a paragraph without known letters or visible glyphs."""
import gzip
from pathlib import Path
from collections import Counter
import numpy as np

def subset(bank,n=1300):
    # Estimate the likelihood of a placement using a generic frequency-weighted alphabet.
    totals=Counter()
    with gzip.open(Path(__file__).parent/'lex'/'zh.gz','rt',encoding='utf8') as f:
        for item in f:
            w,freq=item.split()
            for ch in w:totals[ch]+=int(freq)
    chars=bank.chars.rstrip('0123456789@')
    ids=sorted(range(len(chars)),key=lambda i:-totals[chars[i]])
    return ids[:n]+[i for i in ids[n:] if chars[i] in '，。！、？']

def ink_atlas(bank):
    if hasattr(bank,'locator'):return bank.locator
    ids=subset(bank)
    # A lower resolution joint observation model for searching many translations.
    a=bank.gamma[np.ascontiguousarray(bank.h[:,:,ids])]
    v=a*(.76+.24*a)
    blur=lambda v,d:(np.roll(v,1,d)+2*v+np.roll(v,-1,d))*.25
    halo=blur(blur(v,1),0)
    f=encode(a,halo)
    bank.locator=(f,a.mean((1,2))*(a.shape[1]/(bank.base*1.06)))
    return bank.locator

def encode(a,c):
    return (np.rint(a.clip(0,1)*15)*16+np.rint(c.clip(0,1)*15)).astype('u1')

def table():
    v=np.arange(256)
    q,c=(v//16)/15.,(v%16)/15.
    dq=q[:,None]-q
    dc=c[:,None]-c
    return np.minimum(10,1.75*np.log1p((dq/.065)**2+(dc/.11)**2)).astype('f')

def heights(p,n,baselines):
    # Scan baselines by comparing the horizontal ink profile of the atlas to
    # the projected density of the block samples. Keep line gaps in this test.
    b=p.bank
    _,avg=ink_atlas(b)
    y=p.ys[None,:]-baselines[:,None]
    k=np.floor((y+.97*p.size)/p.lh).astype(int).clip(0,n-1)
    t=y-k*p.lh+b.base+b.pad
    density=avg[t.clip(0,len(avg)-1)].clip(.006,.995)
    active=p.q[:,(p.cols>=p.x0)&(p.cols<p.right)].clip(.0,1.)
    count=np.sum(np.where(active>.04,active,0),1)
    width=active.shape[1]
    loss=-(count*np.log(density)+(width-count)*np.log(1-density)).sum(1)
    return loss

def likelihood(p,origins,base,atlas,obs,tab):
    # Score gain over blank at exactly the same positions. Gather on the
    # sample lattice rather than render every letter hypothesis separately.
    bank=p.bank
    yy=p.ys-base
    rows=np.flatnonzero((yy>=-.89*p.size)&(yy<=.145*p.size))
    if not len(rows):return np.zeros(len(origins))
    a=np.searchsorted(p.cols,origins)
    total=np.zeros((len(a),atlas.shape[2]),dtype='f')
    bg=np.zeros(len(a))
    for offset in range(int(np.ceil(p.size/p.step))):
        cols=a+offset
        ix=np.flatnonzero((cols<len(p.cols))&(p.cols[cols.clip(max=len(p.cols)-1)]<origins+.977*p.size))
        if not len(ix):continue
        j=cols[ix]
        u=p.cols[j]-origins[ix]+bank.pad
        for i in rows:
            val=obs[i,j]
            v=atlas[yy[i]+bank.base+bank.pad,u]
            total[ix]+=tab[val[:,None],v]
            bg[ix]+=tab[val,0]
    m=total.min(1)
    return np.minimum(m-np.log(np.exp(m[:,None]-total).mean(1)),24)-bg

def propose(p):
    scale=p.s
    l,t,r,b=p.box
    step=p.step
    n=len(p.rows)
    atlas,_=ink_atlas(p.bank)
    obs=encode(p.q,p.c if p.c is not None else p.q)
    tab=table()
    # The first block of a mosaicked bubble may have moved one grid cell
    # from the original left/top edge. Clear edges are also valid candidates.
    y=np.arange(t+round(80*scale)-step-3,t+round(80*scale)+4)
    vertical=heights(p,n,y)
    yids=np.argsort(vertical)[:min(7,len(y))]
    x=np.arange(max(0,l+round(37*scale)-step-3),l+round(37*scale)+4)
    counts=round((r-l-75*scale+step*.65)/(51.77*scale))
    counts=max(1,min(64,counts))
    # Resolve ambiguity between natural and justified CJK rows independently.
    variants=[(51.77,-.36),(53.,0.),(52.3,-.2),(54.1,-.11),(55.75,-.05)]
    opts=np.array([np.rint(x[:,None]+scale*(np.arange(counts)*pitch+phase)).astype(int) for pitch,phase in variants])
    origins,ix=np.unique(opts,return_inverse=True)
    ix=ix.reshape(opts.shape)
    # Limit the cost on long messages and leave natural short tails out of
    # the horizontal fit when there are full rows available.
    rows=np.unique(np.rint(np.linspace(0,max(0,n-2),max(1,min(n-1,5)))).astype(int))
    ranked=[]
    for yi in yids:
        base=int(y[yi])
        combined=np.zeros(len(x))
        which=[]
        for line in rows:
            values=likelihood(p,origins,base+line*p.lh,atlas,obs,tab)
            costs=values[ix].sum(2)
            costs+=np.array([0,2,3,4,5])[:,None] if n>1 else np.array([3,0,3,4,5])[:,None]
            which.append(costs.argmin(0))
            combined+=costs.min(0)
        for j in range(len(x)):
            ranked.append((float(combined[j]+.4*(vertical[yi]-vertical.min())),int(x[j]),base,
                           [int(z[j]) for z in which]))
    return sorted(ranked),counts,[(int(y[k]),round(float(vertical[k]-vertical.min()),1)) for k in yids]

def register_blind(image,box,grid,bank,size):
    """Return a fitted Page even when no unobscured glyph is available."""
    from partial import Page
    l,t,r,b=box
    step=grid['step']
    s=size/53.
    lh=round(68*s)
    n=max(1,round((b-t-118*s)/lh)+1)
    if n>48 or r-l<2.5*size:
        raise ValueError('气泡过窄或过长，请按完整文字行分段。')
    empty=[[] for _ in range(n)]
    # Keep the complete span of uncertain text edges during registration.
    left=l+round(37*s)-step
    initial=Page(image,box,grid,bank,size,(left,t+round(80*s)-step//2,lh,r-round(18*s),empty))
    ranked,count,vertical=propose(initial)
    score,x0,base,_=ranked[0]
    right=min(r,x0+round(s*(51.77*count+2.5)))
    result=Page(image,box,grid,bank,size,(x0,base,lh,right,empty))
    gap=float(ranked[1][0]-score)
    result.registration=dict(method='projected-glyphs',tested=len(ranked),gap=round(gap,2),
                             weak=gap<4 or score>=0,vertical=vertical,
                             shortlist=[(x,y,round(v-score,2)) for v,x,y,_ in ranked[:5]])
    return result
