"""Optional CPU-only Chinese BERT inference with a pixel-constrained vocabulary."""
from pathlib import Path
import hashlib
import json
import numpy as np

SHA={'model.safetensors':'3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3',
     'vocab.txt':'45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c'}
ASSETS=Path(__file__).resolve().parents[1]/'assets'/'bert-base-chinese'

def softmax(x):
    x-=x.max(-1,keepdims=True)
    np.exp(x,out=x)
    x/=x.sum(-1,keepdims=True)
    return x

def gelu(z):
    # tanh approximation, max absolute error below 0.0005.
    return .5*z*(1+np.tanh(.79788456*(z+.044715*z*z*z)))

class ChineseBert:
    def __init__(self,root=ASSETS):
        for name,digest in SHA.items():
            h=hashlib.sha256()
            with open(root/name,'rb') as f:
                for block in iter(lambda:f.read(1048576),b''):h.update(block)
            if h.hexdigest()!=digest:raise ValueError('中文模型文件校验失败')
        self.words=(root/'vocab.txt').read_text(encoding='utf8').rstrip('\n').split('\n')
        self.id={k:i for i,k in enumerate(self.words)}
        self.weights={}
        file=root/'model.safetensors'
        with file.open('rb') as f:
            n=int.from_bytes(f.read(8),'little')
            meta=json.loads(f.read(n))
        base=8+n
        raw=np.memmap(file,mode='r',dtype='u1')
        for name,v in meta.items():
            if name=='__metadata__':continue
            a,b=v['data_offsets']
            self.weights[name]=raw[base+a:base+b].view('<f4').reshape(v['shape'])
    def predict(self,ids,at):
        """One [MASK] per row or several mutually masked tokens on a shared row."""
        w=self.weights
        def ln(x,p):
            v=x-x.mean(-1,keepdims=True)
            return v/np.sqrt(np.mean(v*v,axis=-1,keepdims=True)+1e-12)*w[p+'.gamma']+w[p+'.beta']
        def fc(x,p):
            return x@w[p+'.weight'].T+w[p+'.bias']
        batch,L=ids.shape
        emb=w['bert.embeddings.word_embeddings.weight']
        x=emb[ids]+w['bert.embeddings.position_embeddings.weight'][:L]+w['bert.embeddings.token_type_embeddings.weight'][0]
        x=ln(x.reshape(-1,768),'bert.embeddings.LayerNorm')
        for i in range(12):
            p='bert.encoder.layer.%d.'%i
            q,k,v=(fc(x,p+'attention.self.'+kind).reshape(batch,L,12,64).transpose(0,2,1,3)
                   for kind in ('query','key','value'))
            att=softmax((q@k.swapaxes(-2,-1))*.125)
            a=(att@v).transpose(0,2,1,3).reshape(-1,768)
            x=ln(x+fc(a,p+'attention.output.dense'),p+'attention.output.LayerNorm')
            if i==11:x=x.reshape(batch,L,768)[at]
            x=ln(x+fc(gelu(fc(x,p+'intermediate.dense')),p+'output.dense'),p+'output.LayerNorm')
        x=ln(gelu(fc(x,'cls.predictions.transform.dense')),'cls.predictions.transform.LayerNorm')
        return x@emb.T+w['cls.predictions.bias']
    def context(self,letters,sites,hide=()):
        ids=np.array([101]+[self.id.get(c,100) for c in letters]+[102])
        ids[np.asarray(hide,dtype=int)+1]=103
        seq=np.tile(ids,(len(sites),1))
        rows=np.arange(len(sites))
        ix=(rows,np.asarray(sites)+1)
        seq[ix]=103
        return self.predict(seq,ix)

def combine(bank,raw,model):
    """Score each masked site from BOTH neighbours, then decode with word boundaries."""
    import math
    from decoder import decode
    paths=decode(bank,raw,k=6)
    seed=paths[0][0]
    delta=raw-raw.min(1,keepdims=True)
    sites=np.flatnonzero((delta<=12).sum(1)>1)
    joined=raw.copy()
    letters=bank.chars
    if len(sites) and model is not None:
        tokens=np.array([model.id.get(c,100) for c in letters])
        # Each position is scored once, with neighbouring text across window
        # boundaries. Large bubbles use bounded attention and batch sizes.
        width=128 if len(raw)<=128 else 48
        for start in range(0,len(raw),width):
            local=sites[(sites>=start)&(sites<start+width)]
            if not len(local):continue
            left=max(0,start-16)
            right=min(len(raw),start+width+16)
            for group in np.array_split(local,max(1,math.ceil(len(local)*(right-left)/1100))):
                logits=model.context(seed[left:right],group-left)[:,tokens]
                logits[:,tokens==100]-=5.
                pixels=delta[group]<=12
                top=np.where(pixels,logits,-np.inf).max(1)
                # Limit the LM's leverage. It cannot resurrect an incompatible glyph.
                adj=np.clip(top[:,None]-logits,0,13.)
                joined[group]=np.where(pixels,raw[group]+.92*adj,np.inf)
        paths=decode(bank,joined,k=5)
    result=paths[0][0]
    meta=[]
    for i,ch in enumerate(result):
        k=letters.index(ch) if ch in letters else None
        if k is None:
            meta.append(dict(ch=ch,kind='missing'))
            continue
        m=delta[i]
        n=int((m<=3).sum())
        ids=np.argsort(joined[i])
        choices=[int(t) for t in ids[:15] if np.isfinite(joined[i,t]) and joined[i,t]<=joined[i,ids[0]]+8]
        gap=min((float(joined[i,t]-joined[i,k]) for t in ids[:2] if t!=k),default=100.)
        kind=('visible' if np.isfinite(raw[i]).sum()==1 else
              'unique' if n==1 and m[k]<.1 and raw[i,k]<12. else
              'weak' if gap<1 or m[k]>5. or raw[i,k]>15 else 'context')
        meta.append(dict(ch=ch,kind=kind,near=n,extra=round(float(m[k]),2),
                         choices=''.join(letters[j] for j in choices)))
    return result,meta,paths
