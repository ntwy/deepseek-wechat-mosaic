"""Joint registration of clear strokes and mosaic cells in Android chat bubbles."""
from pathlib import Path
from collections import Counter
import math
import numpy as np
from PIL import Image, ImageOps
from probe import find_bubble,measure_grid,sample,runs
from engine import Bank,charset,features,column_scores
from cleartext import anchors

def repair_tiles(image,rgb,left,top,step):
    """A stroke can cover one corner of a block without covering the median."""
    h,w=rgb.shape[:2]
    tiles=image[top:top+step*h,left:left+step*w].reshape(h,step,w,step,3).transpose(0,2,1,3,4)
    y=tiles@np.array([.299,.587,.114],'f')
    size=max(3,round(.26*step))
    changed=np.zeros((h,w),bool)
    # Demand a constant, dark, multi-pixel region. A single stray contour fails.
    for i,j in [(1,1),(1,step-size-1),(step-size-1,1),(step-size-1,step-size-1)]:
        patch=y[:,:,i:i+size,j:j+size]
        use=(rgb[:,:,1]>221)&(patch.mean((2,3))<156)&(patch.std((2,3))<4)
        if use.any():
            rgb[use]=np.rint(np.median(tiles[use,i:i+size,j:j+size],axis=(1,2)))
            changed|=use
    return int(changed.sum())

def locate(im):
    r,g,b=im.astype(np.int16).transpose(2,0,1)
    green=(g-r>47)&(g-b>45)&(g>130)
    for start,end in runs(green.sum(1)>max(24,im.shape[1]*.15)):
        if end-start<42:continue
        box=find_bubble(im[start:end])
        if box is None:continue
        l,t,r,b=box
        box=l,t+start,r,b+start
        grid=measure_grid(im,box,None)[0]
        if not 7<=grid['step']<=32 or grid['score']<.085:continue
        yield box,grid,green

def edge_values(a):
    v=a.argmax(1)
    v=v[a.any(1)]
    return [int(x) for x,n in Counter(v).most_common(6) if n>=max(3,.043*len(v))]

def register(im,box,grid,green,bank,size):
    l,t,r,b=box
    s=size/53.
    lh=round(68*s)
    n=max(1,round((b-t-118*s)/lh)+1)
    if n>48 or r-l<2.5*size:return None
    # The brush can move rectangular sections of the bubble outline by up to a cell.
    # Keep competing edges and identify the physical baseline by clear glyph agreement.
    tops=edge_values(green[max(t-round(size*.32),0):b,l:r].T)
    tops=sorted(set(v+max(t-round(size*.32),0) for v in tops))
    lefts=edge_values(green[t:b,:r])
    x0=min([v for v in lefts if abs(v-l)<size*.45] or [l])+round(37*s)
    right=r-round(38*s)
    if right<=x0+size:return None
    rows=[]
    for k in range(n):
        guesses=list(dict.fromkeys([v+round(80*s)+k*lh for v in (tops or [t])]))
        sets=[]
        for y in guesses:
            if sets and any(abs(y-yy)<=4 for yy in guesses[:guesses.index(y)]):continue
            sets.append(anchors(im,bank,size,x0,y,right))
            if len(sets[-1])>=2:break
        rows.append(max(sets,key=len))
    allpts=[(x,y-k*lh,c,e) for k,row in enumerate(rows) for x,y,c,e in row]
    if len(allpts)<2:return None
    base=Counter(y for _,y,_,_ in allpts).most_common(1)[0][0]
    first=[x for x,_,_,_ in allpts if abs(x-x0)<size*.42]
    if first:x0=Counter(first).most_common(1)[0][0]
    if abs(base-t-80*s)>size*.49:return None
    for k,line in enumerate(rows):
        if not line and k>0 and abs(base-t-80*s)>5:
            rows[k]=anchors(im,bank,size,x0,base+k*lh,right)
    return x0,base,lh,right,rows

def open_photo(path,font):
    with Image.open(path) as src:
        if src.width*src.height>16000000:return []
        image=np.asarray(ImageOps.exif_transpose(src).convert('RGB'))
    bank=None
    found=[]
    for box,grid,green in locate(image):
        step=grid['step']
        size=round(step*53/19)
        if box[2]-box[0]<2.5*size or box[3]-box[1]<step*2:continue
        if bank is None or prev!=size:
            bank=Bank(font,size,387,charset(True,'')+'0123456789@','')
            prev=size
        reg=register(image,box,grid,green,bank,size)
        if reg:
            found.append(Page(image,box,grid,bank,size,reg))
        else:
            from zerofit import register_blind
            found.append(register_blind(image,box,grid,bank,size))
        if len(found)>=8:break
    return found

class Page:
    def __init__(self,image,box,grid,bank,size,reg):
        self.image=image
        self.registration=dict(method='clear-anchors',weak=False)
        self.bank=bank
        self.box=box
        self.size=size
        self.s=size/53.
        self.step=step=grid['step']
        self.x0,self.base,self.lh,self.right,self.rows=reg
        self.width=self.right-self.x0
        self.n=max(1,round(self.width/(51.77*self.s)))
        left=self.x0-step+(grid['phase_x']-self.x0)%step
        self.left=left=left if left>=0 else left+step
        self.top=top=box[1]+(grid['phase_y']-box[1])%step
        rgb=sample(image,max(left,0),top,min(image.shape[1],self.right+step),min(image.shape[0],box[3]+step),step)
        self.repaired=repair_tiles(image,rgb,max(0,left),top,step)
        self.rgb=rgb
        self.q,self.c=features({'rgb':rgb})
        self.cols=left+np.arange(rgb.shape[1])*step
        self.ys=top+np.arange(rgb.shape[0])*step
        self.parity=(left%2,top%2)
        self.index={ch:i for i,ch in enumerate(bank.chars)}
        self.zh=len(bank.chars.rstrip('0123456789@'))
        if bank.chars[self.zh:]!='0123456789@':raise ValueError('字体缺少数字或 @')
        self.visible=[{a[0]:a[2] for a in line} for line in self.rows]
        self.counts=[self.n]*(len(self.rows)-1)+[self.tail()]
    def y(self,line):
        if line<0:line+=len(self.rows)
        vs=self.rows[line]
        return Counter(y for _,y,_,_ in vs).most_common(1)[0][0] if vs else self.base+self.lh*line
    def tail(self):
        edge=self.x0
        y=self.y(-1) if self.rows[-1] else self.base+self.lh*(len(self.rows)-1)
        ii=(self.ys>=y-.85*self.size)&(self.ys<=y+.15*self.size)
        dark=(self.q[ii]>.09).any(0)
        if self.c is not None and not self.visible[-1]:
            dark|=(self.c[ii]>.16).any(0)
        if dark.any():edge=max(edge,int(self.cols[dark].max()+self.step*.48))
        if self.visible[-1]:edge=max(edge,max(self.visible[-1])+.89*self.size)
        return max(1,min(self.n,math.ceil((edge-self.x0)/self.size-.05)))

    def sample_costs(self,line,origins,parity=None):
        # Evaluate the physical sample at the corner, while still reading median colour
        # from the interior. Chroma alignment follows source coordinates, not crop indices.
        cols=self.cols
        ys=self.ys-self.y(line)
        xs=np.asarray(origins)
        dy=np.flatnonzero((ys>=-.89*self.size)&(ys<=.145*self.size))
        d,j=np.where((cols[None,:]>=xs[:,None])&(cols[None,:]<xs[:,None]+.977*self.size))
        i=np.tile(dy,len(j))
        j,d=np.repeat(j,len(dy)),np.repeat(d,len(dy))
        phase=parity or self.parity
        if self.step%2==0:
            # With an even pitch the physical JPEG phase is constant.
            phase=((phase[0]-j)%2,(phase[1]-i)%2)
        val,bg=column_scores(self.bank,self.q,self.c,i,j,cols[j]-xs[d],ys[i]+self.bank.base,d,len(xs),phase)
        return val,bg,np.bincount(d,minlength=len(xs))

    def calibrate_parity(self):
        if self.c is None:return
        # A prior crop may have removed an odd number of rows/columns. Compare
        # all four chroma phases on identical samples before layout selection.
        losses=np.zeros((2,2))
        tested=0
        for line in range(len(self.rows)):
            _,xs,_,_=next(self.layouts(line))
            xs=[x for x in xs if not any(abs(x-t)<self.size*.4 for t in self.visible[line])]
            if not xs:continue
            for key in np.ndindex(2,2):
                v,_,_=self.sample_costs(line,xs,key)
                fit=v[:,:self.zh].min(1)
                losses[key]+=np.minimum(fit,13).sum()
            tested+=len(xs)
            if tested>=24:break
        if losses[self.parity]-losses.min()>=max(3,.25*tested):
            self.parity=tuple(map(int,np.unravel_index(losses.argmin(),losses.shape)))
    def layouts(self,line):
        n=self.counts[line]
        k=np.arange(n)
        x0=self.x0
        if line==len(self.rows)-1:
            yield 'natural',np.rint(x0+k*self.size).astype(int),-1,0.
            return
        p=(self.width/self.s-2.5)/n
        if not 50<=p<=56:p=51.77
        seen=set()
        for pitch,phase,bias in [(51.77,-.36,0),(p,-.36,2),(53.,0,3.),(52.3,-.2,4),(54.1,-.11,4),(51.75,0,4)]:
            xx=np.rint(x0+self.s*(k*pitch+phase)).astype(int)
            if tuple(xx) in seen:continue
            seen.add(tuple(xx))
            yield 'han',xx,-1,bias
        # Android inserts spacing between scripts. A single half-width digit occupies
        # less than one full-width cell even including both gaps, affecting every origin.
        for shrink in (5.5,8.,3.,14.,23.):
            pitch=(p+shrink/n)
            if not 50<=pitch<=56:continue
            for j in range(1,n):
                before=k*pitch-.31
                xx=np.rint(x0+self.s*(before-(k>j)*shrink+(j==k)*max(0,(pitch-shrink-29)/2))).astype(int)
                yield 'digit',xx,j,12.+abs(shrink-6)*.25
    def solve_line(self,line):
        visible=self.visible[line]
        def mask(xs):
            return {int(np.argmin(abs(xs-x))):c for x,c in visible.items() if min(abs(xs-x))<.34*self.size}
        layouts=[]
        for typ,xs,j,bias in self.layouts(line):
            if any(abs(xs-x).min()>max(2,.06*self.size) for x in visible):continue
            dev=sum(abs(xs-x).min() for x in visible)
            if j in mask(xs) or (j>=0 and abs(xs[j]-self.x0-j*52*self.s)<2*self.s):continue
            layouts.append((typ,xs,j,bias+2.4*dev))
        if not layouts:
            xs=np.rint(self.x0+np.arange(self.counts[line])*self.width/self.n).astype(int)
            layouts=[('weak',xs,-1,0.)]
        origins=np.unique(np.concatenate([xs for _,xs,_,_ in layouts]))
        val,bg,ns=self.sample_costs(line,origins)
        nt=self.zh
        # Log marginal likelihood normalizes over the number of glyph hypotheses.
        def stats(v):
            m=v.min(1)
            return m-np.log(np.exp(m[:,None]-v).mean(1))
        full=stats(val[:,:nt])
        digits=stats(val[:,nt:nt+10])
        look={x:i for i,x in enumerate(origins)}
        opts=[]
        for typ,xs,d,bias in layouts:
            lock=mask(xs)
            score=bias
            for j,x in enumerate(xs):
                if j in lock:continue
                u=look[x]
                score+=(digits[u] if j==d else full[u])-bg[u]*.23
            opts.append((float(score),typ,xs,d,lock))
        opts.sort(key=lambda v:v[0])
        score,typ,xs,d,lock=opts[0]
        # Justification, forced breaks and punctuation can leave the last nominal
        # cell outside the text area. Only cut a trailing, unsupported fragment.
        while len(xs)>1 and xs[-1]+.76*self.size>self.right and len(xs)-1 not in lock and d!=len(xs)-1:
            u=look[xs[-1]]
            over=(self.cols>=xs[-1])&(self.cols<xs[-1]+self.size)
            ys=self.ys-self.y(line)
            band=(ys>=-.89*self.size)&(ys<=.145*self.size)
            if bg[u]>1 or (self.c is not None and (self.c[band][:,over]>.13).any()):break
            xs=xs[:-1]
        best=[look[x] for x in xs]
        costs=val[best].copy()
        costs[:,nt:]=np.inf
        # A justified row need not round all advances in the same direction.
        # Admit small positioning errors only where the nominal fit is poor.
        weak=[j for j,z in enumerate(costs.min(1)) if j not in lock and j!=d and z>max(8.,ns[best[j]]*1.45)]
        if weak:
            alt=self.sample_costs(line,np.r_[xs[weak]-1,xs[weak]+1])[0][:,:nt]
            costs[weak,:nt]=np.minimum(costs[weak,:nt],alt.reshape(2,len(weak),nt).min(0)+3.)
        if d>=0:
            costs[d,:nt]=np.inf
            # Ignore neighbouring CJK strokes outside the physical digit and spacing.
            yy=self.ys-self.y(line)
            i,j=np.where(((self.cols>=xs[d-1]+self.size*.97)&(self.cols<xs[d+1] if d+1<len(xs) else self.cols<self.right))[None,:]&
                         ((yy>=-.89*self.size)&(yy<=.145*self.size))[:,None])
            phase=self.parity if self.step%2 else ((self.parity[0]-j)%2,(self.parity[1]-i)%2)
            narrow=column_scores(self.bank,self.q,self.c,i,j,self.cols[j]-xs[d],yy[i]+self.bank.base,
                                 np.zeros(len(i),int),1,phase)[0]
            costs[d,nt:nt+10]=narrow[0,nt:nt+10]
        for j,c in lock.items():
            costs[j]=np.inf
            costs[j,self.index[c]]=0
        data=dict(kind=typ,origins=xs.tolist(),digit=int(d),visible=lock,
            fit=round(score,2),margin=round(opts[1][0]-score,2) if len(opts)>1 else None,
            alternatives=[(o[1],o[2].tolist(),round(o[0]-score,2)) for o in opts[1:3]],
            baseline=self.y(line),samples=ns[best].tolist())
        return costs,data
