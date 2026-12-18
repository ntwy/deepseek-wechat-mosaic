"""Read unobscured full-width glyphs from a bubble using its own font atlas."""
import numpy as np

def _pack(a):
    return np.packbits(a,axis=-1).view(np.uint64)

def _distance(a,b):
    # np.bitwise_count is optional for older versions of NumPy.
    d=np.zeros((len(a),len(b)),np.uint16)
    for u,v in zip(a.T,b.T):
        e=u[:,None]^v
        if hasattr(np,'bitwise_count'):
            d+=np.bitwise_count(e)
        else:
            e=e-((e>>1)&np.uint64(0x5555555555555555))
            e=(e&np.uint64(0x3333333333333333))+((e>>2)&np.uint64(0x3333333333333333))
            d+=((((e+(e>>4))&np.uint64(0x0f0f0f0f0f0f0f0f))*np.uint64(0x0101010101010101))>>56).astype(np.uint16)
    return d

def _signature(bank,w):
    # Staggered sample grid, 192 bits per glyph.
    y,x=np.mgrid[:16,:12]
    x=np.floor((x+.2+(y%3)*.3)*w/12).ravel().astype(int)
    y=np.floor((y+.5)*w/16).ravel().astype(int)
    left=bank.pad
    top=bank.base+bank.pad-round(w*.85)
    grid=bank.h[top+y,left+x].T
    sig=_pack(np.ascontiguousarray(bank.gamma[grid]>.45))
    return y,x,sig

def _origins(ink,w):
    # Require at least one inter-character gap and some antialiased contours.
    profile=(ink>.43).sum(axis=0)
    dy=abs(np.diff(ink,axis=0,prepend=ink[:1]))
    dx=abs(np.diff(ink,axis=1,prepend=ink[:,:1]))
    edge=((ink>.18)&(ink<.82)&(np.maximum(dx,dy)>.17)).sum(axis=0)
    a=np.cumsum(np.r_[0,edge])
    # Corners distinguish small punctuation from uniform square edges.
    b=np.cumsum(np.r_[0,(np.minimum(dx,dy)>.15).sum(axis=0)])
    left=profile[:len(a)-w]
    right=profile[w-1:]
    ok=(np.minimum(left,right)<=w*.11)&(np.maximum(left,right)<=w*.48)
    ok&=((a[w:]-a[:-w])>.83*w)|((b[w:]-b[:-w])>.18*w)
    return np.flatnonzero(ok)

def _alignment(a,b):
    # Block overlays can hide part of a glyph, but their step edges are
    # unlikely to agree with the gradients of the original strokes.
    def dot(x,y):return np.einsum('ijk,ijk->i',x,y)
    aa,ab,bb=0.,0.,0.
    for axis in (1,2):
        u,v=np.diff(a,axis=axis),np.diff(b,axis=axis)
        aa+=dot(u,u)
        ab+=dot(u,v)
        bb+=dot(v,v)
    return ab/np.sqrt(np.maximum(aa*bb,1.))

def anchors(image,bank,size,x0,baseline,right):
    """Return (absolute x, baseline, glyph, MSE) for confidently visible characters."""
    w=int(round(size))
    if w<16:return []
    r=max(5,round(w*.1))
    dx=max(3,round(w*.08))
    x0=max(0,round(x0)-dx)
    x1=min(image.shape[1],round(right)+dx)
    y0=round(baseline)-round(.85*w)-r
    y1=y0+w+2*r
    if y0<0 or y1>image.shape[0] or x1-x0<w:return []
    lum=image[y0:y1,x0:x1]@np.array([.299,.587,.114],'f')
    bg=np.median(lum)
    if bg<65:return []
    ink=np.clip((bg-lum)/max(30,bg-18),0,1)
    x=_origins(ink,w)
    if not len(x):return []
    if not hasattr(bank,'_clear') or bank._clear[0]!=w:
        bank._clear=(w,*_signature(bank,w))
    _,sy,sx,templates=bank._clear
    u,v=np.meshgrid(x,np.arange(2*r+1))
    u,v=u.ravel(),v.ravel()
    seen=_pack(ink[v[:,None]+sy,u[:,None]+sx]>.45)
    top=bank.base+bank.pad-round(w*.85)
    windows=np.lib.stride_tricks.sliding_window_view(ink,(w,w))
    atlas=bank.h[top:top+w,bank.pad:bank.pad+w].transpose(2,0,1)
    raw=[]
    for start in range(0,len(v),96):
        d=_distance(seen[start:start+96],templates)
        k=d.argmin(axis=1)
        mask=d[np.arange(len(k)),k]<=40
        j=np.flatnonzero(mask)+start
        if not len(j):continue
        k=k[mask]
        test=windows[v[j],u[j]]
        model=bank.gamma[atlas[k]]
        loss=np.mean((test-model)**2,axis=(1,2))
        check=np.flatnonzero(loss<.15)
        corr=_alignment(test[check],model[check])
        for n in check[corr>.68]:
            a=j[n]
            raw.append((float(loss[n]),int(u[a])+x0,int(v[a])+round(baseline)-r,bank.chars[k[n]]))
    out=[]
    for loss,x,y,c in sorted(raw):
        if all(abs(x-xx)>.84*w for xx,_,_,_ in out):
            out.append((x,y,c,loss))
    return sorted(out)
