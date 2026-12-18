"""Re-rank by a generic lexicon and test repeated prefix fragments on independent slots."""
from pathlib import Path
from collections import Counter
import gzip
import math
import numpy as np
from engine import PUNCT

LEX=Path(__file__).resolve().parent/'lex'

class Context:
    def __init__(self, bank):
        self.bank=bank
        self.chars=bank.chars
        self.index={c:k for k,c in enumerate(bank.chars)}
        totals=Counter()
        multi=[]
        with gzip.open(LEX/'zh.gz','rt',encoding='utf8') as stream:
            for line in stream:
                w,num=line.split()
                n=int(num)
                for c in w:totals[c]+=n
                if len(w)>1:multi.append((w,n))
        for c in PUNCT:
            totals[c]=250000 if c in '，。' else 50000 if c in '、：；' else 12000
        # Bounded priors: a common word cannot rescue a clearly incompatible glyph.
        self.prior=np.array([np.clip(.58*math.log((totals[c]+100)/18000),-2.75,2.1) for c in self.chars])
        self.words={}
        for w,n in multi:
            try: ks=tuple(self.index[c] for c in w)
            except KeyError:continue
            boost=min(2.6*(len(w)-1)+1.75,max(.2,1.12*(len(w)-1)+.57*math.log(n/14)))
            self.words.setdefault(ks[0],[]).append((ks,boost))
        self.cost=[]
    def collect(self,row,values,x,q,step):
        active=(q>.115).any(axis=0)
        row['last_ink']=int(np.where(active)[0][-1]*step) if active.any() else None
        prefix=row.get('known','')
        # An explicit blank option prevents the language prior from creating a sentence at the right edge.
        empty=0
        for i,s in reversed(list(enumerate(row['slots']))):
            if i<len(prefix) or s['status']!='空' or active[(np.arange(len(active))*step>=s['x']) & (np.arange(len(active))*step<(x[i+1] if i+1<len(x) else math.inf))].any():break
            empty+=1
        take=len(x)-(empty-1 if empty>=4 and empty<len(x) else empty if empty==len(x) else 0)
        row['no_ink_tail']=empty
        row['usable']=take
        row['end']=int(x[take] if take<len(x) else x[-1]+(np.median(np.diff(x)) if len(x)>1 else 1))
        for i,s in enumerate(row['slots']):
            if i<len(prefix):
                s['locked']=prefix[i]
                s['unlocked_status']=s['status']
                s['status']='定'
                s['choices']=[[prefix[i],round(float(values[i,self.index[prefix[i]]]),2)]]
            elif i>=take:
                s['status']='尾'
                s['choices']=[]
        row['unconstrained_raw']=row['raw']
        row['raw']=prefix+row['raw'][len(prefix):take]
        row['evidence']=''.join(s['choices'][0][0] if s['status'] in ('优','定') else '□' for s in row['slots'][:take])
        self.cost.append(values[:take].copy())
    def solve(self,data):
        rows=data['lines']
        runs=[]
        for i,r in enumerate(rows):
            if not runs or r['line']!=rows[i-1]['line']+1 or rows[i-1]['no_ink_tail']>=3:runs.append([])
            runs[-1].append(i)
        for run in runs:
            slots=[s for j in run for s in rows[j]['slots'][:rows[j]['usable']]]
            if not slots:
                for j in run:rows[j]['reading']=''
                continue
            cost=np.vstack([self.cost[j] for j in run])
            cost-=cost.min(axis=1,keepdims=True)
            prefix=''.join(data['prefix'].split())
            # Repeated phrases have to fit every character, with real, non-empty support.
            for j in run:
                row=rows[j]
                row['repeats']=[]
                a=sum(rows[k]['usable'] for k in run if k<j)
                for ln in range(min(len(prefix),10,row['usable']),1,-1):
                    for start in range(len(prefix)-ln+1):
                        sub=prefix[start:start+ln]
                        codes=[self.index[ch] for ch in sub]
                        for k in range(len(row.get('known','')),row['usable']-ln+1):
                            if any(t[0]-1<k+ln and k<t[0]-1+len(t[1]) for t in row['repeats']):continue
                            vals=cost[np.arange(a+k,a+k+ln),codes]
                            support=sum(s['status'] not in ('空','偏') for s in slots[a+k:a+k+ln])
                            if max(vals)<=6 and vals.mean()<=2.3 and support>=max(2,ln-1):
                                row['repeats'].append((k+1,sub,round(float(vals.mean()),2)))
            eigen=cost-self.prior[None,:]-.31*self.bank.prior[None,:]
            for j in run:
                a=sum(rows[k]['usable'] for k in run if k<j)
                for pos,w,err in rows[j]['repeats']:
                    for k,c in enumerate(w):
                        eigen[a+pos-1+k,self.index[c]]-=min(4.8,.45*len(w)+1.6)
            for i,slot in enumerate(slots):
                if slot.get('locked'):
                    eigen[i,:]=np.inf
                    eigen[i,self.index[slot['locked']]]=0.
            m=eigen.min(axis=1)
            eigen-=m[:,None]
            # Sparse Viterbi lattice with dictionary edges across soft line breaks.
            shortlist=[set(np.flatnonzero((eigen[i]<=5.3)&(cost[i]<=8.)).tolist()) for i in range(len(slots))]
            N=len(slots)
            score=[0.]+[float('inf')]*N
            route=[None]*(N+1)
            hints=[[] for _ in slots]
            for i,ks in enumerate(shortlist):
                if score[i]<score[i+1]:
                    score[i+1],route[i+1]=score[i],(int(eigen[i].argmin()),)
                for k in sorted(ks,key=lambda t:(eigen[i,t],t))[:48]:
                    for seq,bonus in self.words.get(k,()):
                        j=i+len(seq)
                        if j>N or seq[-1] not in shortlist[j-1] or any(v not in shortlist[i+h] for h,v in enumerate(seq[1:-1],1)):continue
                        value=bonus-sum(eigen[i+h,v] for h,v in enumerate(seq))
                        if value<.1:continue
                        hints[i].append((value,''.join(self.chars[z] for z in seq)))
                        if score[i]-value<score[j]:
                            score[j],route[j]=score[i]-value,seq
            best=[]
            j=N
            while j:
                part=route[j]
                best.extend(reversed(part))
                j-=len(part)
            best=best[::-1]
            offset=0
            for j in run:
                r=rows[j]
                r['reading']=''.join(self.chars[v] for v in best[offset:offset+r['usable']])
                r['near_words']=[]
                for k,s in enumerate(r['slots'][:r['usable']]):
                    if not s.get('locked') and s['status'] in ('多','空'):
                        for value,word in sorted(hints[offset+k],reverse=True)[:3]:
                            if value>=1.4:r['near_words'].append((k+1,word,round(float(value),2)))
                offset+=r['usable']
