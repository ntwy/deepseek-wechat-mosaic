"""候选反投影。独立使用 FreeType 字形、网格采样值及可选的已知开头。"""
import io
import math
from pathlib import Path
import numpy as np
import freetype as ft

COMMON = "的了是在和一有我这为上个与来他时中地到大们可出要会也就不下你能对后如用着请人给于行方最前开过从将说还把让起本以为并天之见高自生多只它好成分字文图手每作年看实间等面到没有所数里再做学点动外发入而种全小同部先样按然新但去关那应时次家很日者现都相还机明得通过期公真"
PUNCT = "，。！？、：；“”‘’（）《》「」【】—…［］"

def charset(full, hints):
    # GB2312 一级或一二级。补入线索中的罕见字，避免内置特定问题的答案。
    chars = ''.join(bytes((a,b)).decode('gb2312','ignore')
                    for a in range(176,248 if full else 216) for b in range(161,255))
    return ''.join(dict.fromkeys(chars + PUNCT + ''.join(c for c in hints if ord(c)>127 and not c.isspace())))

def features(grid):
    rgb = np.asarray(grid['rgb'], dtype='f')
    if rgb.ndim != 3 or rgb.shape[-1]!=3 or min(rgb.shape[:2])<2 or not np.isfinite(rgb).all():
        raise ValueError('网格必须至少有两行两列 RGB 采样值')
    y = rgb @ np.array([.299,.587,.114],'f')
    bg = np.median(rgb.reshape(-1,3),axis=0)
    green = (bg[1]-bg[0]>48 and bg[1]-bg[2]>48 and 180 < np.median(y)<210)
    if np.ptp(y)<12:
        raise ValueError('区域色差太小，无法做字形匹配。请核对选框或获取清晰截图。')
    if green:
        q = np.clip((194-y)/175,0,1)
        cb = (rgb[:,:,2]-y)*.564+128
        cr = (rgb[:,:,0]-y)*.713+128
        c = np.where(q>.91,(cr-95)/29,(cb+cr-174)/72.2)
    else:
        base = np.median(y)
        lo, hi = np.percentile(y,[1,99])
        delta = base-lo if base-lo>=hi-base else base-hi
        if abs(delta)<8:
            raise ValueError('前景与背景对比不足。请缩小区域或核对网格。')
        q = np.clip((base-y)/delta,0,1)
        c = None
    return q,c

class Bank:
    def __init__(self, filename, size, weight, chars, hints):
        # BytesIO works with non-ASCII paths on Windows too.
        f = ft.Face(io.BytesIO(Path(filename).read_bytes()))
        if f.has_multiple_masters:
            axes = f.get_variation_info().axes
            f.set_var_design_coords([min(a.maximum,max(a.minimum,weight)) if a.tag=='wght' else a.default for a in axes])
        self.chars = ''.join(k for k in chars if f.get_char_index(ord(k)))
        if not self.chars:
            raise ValueError('字体不含所需汉字，请改用截图实际所用的中文字体。')
        self.family = (f.family_name or b'?').decode('utf8','replace')
        s = size/53.
        f.set_char_size(round(52.9448993*s*64))
        f.set_transform(ft.Matrix(int(65536*52.9866343/52.9448993),0,0,65536),ft.Vector(15,2))
        self.base = round(50*s)
        self.pad = max(4,round(4*s))
        # Limit peak RAM. Keep the glyph atlas in bytes and gather only queried pixels.
        side = math.ceil(size*1.25)+self.pad*2
        if side**2*len(self.chars)>260_000_000:
            raise ValueError('字库占用过大，请去掉 --full 或减小字号。')
        buf = np.zeros((len(self.chars),side,side),np.uint8)
        for k,ch in enumerate(self.chars):
            f.load_char(ch,ft.FT_LOAD_NO_HINTING|ft.FT_LOAD_RENDER)
            g=f.glyph
            b=g.bitmap
            x,y=g.bitmap_left+self.pad,self.base-g.bitmap_top+self.pad
            if b.width*b.rows==0:
                continue
            a=np.asarray(b.buffer,np.uint8).reshape(b.rows,b.pitch)[:,:b.width]
            x1,y1=max(0,x),max(0,y)
            x2,y2=min(x+b.width,side),min(y+b.rows,side)
            if x2>x1 and y2>y1:
                buf[k,y1:y2,x1:x2]=a[y1-y:y2-y,x1-x:x2-x]
        self.h = np.ascontiguousarray(buf.transpose(1,2,0))
        self.gamma = (np.arange(256,dtype='f')/255)**1.20871923
        def prior(c):
            if c in hints: return 2.4
            if c in "，。 、": return 2.0
            if c in COMMON: return 1.3
            if c in PUNCT: return .6
            # A less common character may still win on strong pixel evidence.
            return 0. if c.encode('gb2312','ignore')[:1] < b'\xd8' else -2.5
        self.prior=np.array([prior(c) for c in self.chars],dtype='f')

    def at(self,x,y):
        u=self.h[(y+self.pad).clip(0,len(self.h)-1),(x+self.pad).clip(0,len(self.h)-1)]
        return self.gamma[u]

def positions(x0,pitch,n,gap_after=-1,gap=0,phase=0):
    j=np.arange(n)
    return np.rint(x0+j*pitch+phase+((j>=gap_after)*gap if gap_after>=0 else 0)).astype(int)

def calibrate(q,step,size,x0,base,prefix,filename,weight,pitch=None,lockx=False,locky=False):
    # Search discrete pixel offsets and typesetting hypotheses using only the known prefix.
    text=''.join(prefix.split())
    if len(prefix)>64 or len(text)>32:
        raise ValueError('只需给已知开头的前几个汉字，请限制在 32 个字内。')
    if len(text)<2 or any(ord(c)<128 for c in text):
        raise ValueError('--prefix 请给同一行开头至少两个全角字，可含空格。英文用 phrase.py 验证。')
    s=size/53.
    f=Bank(filename,size,weight,''.join(dict.fromkeys(text)),'')
    if any(c not in f.chars for c in text):
        raise ValueError('已知开头有字不在当前字体中。')
    gaps=[]
    k=0
    for c in prefix.strip():
        if c.isspace(): k+=1
        else: gaps.append(k)
    ii=np.array([f.chars.index(c) for c in text])
    X=np.arange(q.shape[1])*step
    Y=np.arange(q.shape[0])*step
    dx=[0] if lockx else range(-step,step+1)
    dy=[0] if locky else range(-step,step+1)
    pitches=[pitch] if pitch else size*np.arange(.95,1.071,.002)
    widths=[0] if not k else [v*s for v in (11,13,15,17)]
    arrays=[]
    for p in pitches:
        for w in widths:
            for r in (-.38,0,.38):
                arrays.append(np.rint(np.arange(len(text))*p+np.array(gaps)*w+r).astype(int))
    arrays=np.unique(np.array(arrays),axis=0)
    best=[]
    # Per-letter loss indexed by relative x. A known space contributes no artificial evidence.
    allpos=arrays[None,:,:]+(x0+np.array(dx)[:,None,None])
    opts=allpos.reshape(-1,len(text))
    opts=opts[(opts[:,0]<size*.7)&(opts[:,-1]<=X[-1]-size*.15)]
    if not len(opts):
        raise ValueError('开头超出第一行，请缩短 --prefix 或调整 --size。')
    for d in dy:
        baseline=base+d
        yy=Y-baseline+f.base
        rows=np.flatnonzero((yy>=.05*size)&(yy<=1.07*size))
        if len(rows)<2:continue
        val=np.zeros(len(opts))
        n=np.zeros(len(opts))
        mismatch=np.zeros(len(opts))
        for j,ch in enumerate(ii):
            u,inv=np.unique(opts[:,j],return_inverse=True)
            b,col=np.where((X[None,:]-u[:,None]>=0)&(X[None,:]-u[:,None]<.955*size))
            v=f.gamma[f.h[yy[rows,None]+f.pad,X[col]-u[b]+f.pad,ch]]
            diff=abs(v-q[rows[:,None],col])
            def acc(m):
                return np.bincount(b,weights=m.sum(0),minlength=len(u))[inv]
            val+=acc(np.minimum(diff**2,.45))
            mismatch+=acc(diff>.23)
            n+=acc(np.ones_like(diff))
        loss=(val+.03)/np.maximum(n,1)
        loss[n<len(text)*2]=np.inf
        i=int(loss.argmin())
        if np.isfinite(loss[i]):
            best.append((float(loss[i]),abs(d),int(baseline),opts[i].tolist(),int(mismatch[i]),int(n[i])))
    if not best:
        raise ValueError('已知开头的可见采样太少，无法校准。')
    score,_,baseline,x,errors,count=min(best)
    return dict(x0=x[0],baseline=baseline,positions=x,loss=round(score,6),
                large_residuals=errors,samples=count,weak=(errors>max(1,count*.08) or score>.022 or count<15))

def column_scores(bank,q,chroma,rows,cols,xx,yy,owners,nslot,parity):
    # Each column belongs to a different placement hypothesis. Sum per-character costs.
    count=len(bank.chars)
    costs=np.zeros((nslot,count),dtype='f')
    bg=np.zeros(nslot)
    k=np.array([1,1,3,3,0],dtype='f')/8
    # JPEG chroma subsampling here is specific to the calibrated green WeChat bubble.
    for start in range(0,len(xx),48):
        sl=slice(start,start+48)
        x,y=xx[sl],yy[sl]
        i,j=rows[sl],cols[sl]
        v=bank.at(x,y)
        a=q[i,j,None]
        r=v+v*(1-v)*(.46-v)*.41-a
        sig=.025*np.minimum(.37+4.3*np.minimum((v+a)*.5,1-(v+a)*.5),1.)
        e=(r/sig)**2
        e2=(r/.073)**2
        e3=(r/.23)**2
        if chroma is not None:
            c=chroma[i,j,None]
            # Interpolate four sides only at observed sample points.
            halo=np.zeros_like(v)
            px,py=(k0[sl] if np.ndim(k0) else k0 for k0 in parity)
            sy=np.where((i+py)%2==0,1,-1)
            sx=np.where((j+px)%2==0,-1,1)
            for dy in range(4):
                for dx in range(4):
                    u=bank.at(x+(dx-2)*sx,y+(dy-2)*sy)
                    halo+=(k[dy]*k[dx])*u*(.76+.24*u)
            z=halo-c
            z=np.where((c<.046)&(z>0),np.maximum(0,z-.035),z)
            e+=(z/np.where(a>.91,.0465,.03))**2
            e2+=(z/.079)**2
            e3+=(z/.20)**2
        raw=-np.log(4e-7+.951*np.exp(-.5*e)+.045*np.exp(-.5*e2)+.004*np.exp(-.5*e3))
        np.add.at(costs,owners[sl],raw)
        np.add.at(bg,owners[sl],np.minimum(14.7,3.5*np.log1p((a[:,0]/.035)**2)))
    return costs,bg

def line_costs(bank,q,c,step,baseline,size,origins,parity):
    X=np.arange(q.shape[1])*step
    Y=np.arange(q.shape[0])*step-baseline+bank.base
    r=np.flatnonzero((Y>=.05*size)&(Y<=1.07*size))
    d,j=np.where((X[None,:]-origins[:,None]>=0)&(X[None,:]-origins[:,None]<.977*size))
    i=np.tile(r,len(j))
    j,d=np.repeat(j,len(r)),np.repeat(d,len(r))
    scores,bg=column_scores(bank,q,c,i,j,X[j]-origins[d],Y[i],d,len(origins),parity)
    return scores,bg,np.bincount(d,minlength=len(origins)),r
