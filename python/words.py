"""Search offline general English and software dictionaries. No screenshot-specific vocabulary."""
import gzip
import numpy as np
from functools import lru_cache
from contextual import LEX
import mixed

@lru_cache(maxsize=1)
def lexicon():
    en=[w for w in gzip.decompress((LEX/'en.gz').read_bytes()).decode().splitlines() if w.isascii() and w.isalpha()]
    terms=gzip.decompress((LEX/'tech.gz').read_bytes()).decode().splitlines()
    short=set(en[:16000])
    for w in en:
        if not 8<=len(w)<=22:continue
        for i in range(3,len(w)-2):
            if w[:i] not in short:continue
            if w[i:] in short:
                terms.append(w[:i].title()+w[i:].title())
            for j in range(i+3,len(w)-2):
                if w[i:j] in short and w[j:] in short:
                    terms.append(w[:i].title()+w[i:j].title()+w[j:].title())
    return terms,en

def edges(costs,words,rightward):
    """Score partially visible prefix or suffix, using several tracking and boundary offsets."""
    lookup={c:i for i,c in enumerate(costs.chars)}
    groups={}
    for w in words:
        if 5<=len(w)<=16 and all(k in lookup for k in w):
            groups.setdefault(len(w),[]).append(w)
    groups_out=[]
    left,right=costs.span
    for n,items in groups.items():
        ranked=[]
        for lo in range(0,len(items),400):
            opts=items[lo:lo+400]
            codes=np.array([[lookup[c] for c in w] for w in opts])
            widths=costs.width[codes]
            valid=(widths.sum(1)<(right-left)*.81)
            if not valid.any():continue
            codes=codes[valid]
            base=np.pad(widths[valid].cumsum(1),((0,0),(1,0)))
            start=np.arange(-1.8,1.81,.3)*costs.scale
            base=base[:,None,:]+start[:,None]*np.arange(n+1)
            if rightward:
                pos=base+(left-costs.lo)
            else:
                pos=base-base[:,:,-1,None]+(right-costs.lo)
            ix=(np.rint(pos[:,:,None,:]+np.arange(-9,10)[:,None]*costs.scale).astype(np.int32)).clip(0,len(costs.edge)-1)
            edge=costs.edge[ix]
            ncols=np.diff(edge).clip(max=costs.maxcols)
            loss=costs.table[ix[...,:-1],ncols,codes[:,None,None,:]].sum(-1)
            offset=costs.blank[edge[...,0]] if rightward else costs.blank[-1]-costs.blank[edge[...,-1]]
            val=((loss+offset+.025*n*start[:,None]**2)/np.maximum(2,edge[...,-1]-edge[...,0])).min((1,2))
            ranked.extend((float(v),opts[k]) for k,v in zip(np.flatnonzero(valid),val))
        groups_out.extend(w for score,w in sorted(ranked)[:7])
    return groups_out

def rank(grid,params,row,font,region):
    words,en=lexicon()
    left,right=region['left'],region['right']
    em=(right-left)/params['size']
    obs=mixed._read(grid,params,row)
    if not obs[1].size:return []
    costs=mixed._Costs(obs,params,font,left,right,False)
    base=words if em<5 else words+[w for w in en[:25000] if len(w)>7]
    result=mixed.rank_words(grid,params,row,font,left,right,base)
    if 7<=em<=14 and (not result or result[0][1]>.74):
        parts=[w for w in en[:20000] if len(w)>=5]
        c2=mixed._Costs(obs,params,font,left,right,False,-1)
        l=sorted(set(edges(costs,parts,True)+edges(c2,parts,True)))
        r=sorted(set(edges(costs,parts,False)+edges(c2,parts,False)))
        combo=[a+sep+b for a in l for b in r for sep in ('-','/','_','.')]
        pairs=mixed.rank_words(grid,params,row,font,left,right,combo)
        result+=pairs
        # Probe suffixes beyond the shortlist when several punctuation variants
        # independently suggest the same initial word. Keep computation bounded.
        if pairs:
            import re
            stems=[re.split('[-/_.]',word,1)[0] for word,v in pairs]
            stem=stems[0]
            if stems.count(stem)>=2:
                joiners=sorted(set(word[len(stem)] for word,v in pairs if word.startswith(stem) and len(word)>len(stem)))
                merge=[stem+sep+b for b in parts for sep in joiners if sep in '-._/']
                result+=mixed.rank_words(grid,params,row,font,left,right,merge)
    return sorted(dict(result).items(),key=lambda t:t[1])[:10]
