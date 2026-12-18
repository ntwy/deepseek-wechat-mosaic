#!/usr/bin/env python3
"""本地运行。先定位块和校准，再给语言模型输出带位置的候选。"""
import argparse
import json
import os
import sys
from pathlib import Path
sys.dont_write_bytecode=True
try:
    from PIL import Image, ImageOps
    from probe import parse_box, probe
    from engine import Bank, features, calibrate, positions, line_costs, charset, np, ft
except ImportError as exc:
    raise SystemExit(f"缺少依赖 {exc}。请在技能目录执行 python -m pip install -r requirements.txt")

def font_path(arg):
    if arg:
        path=Path(arg).expanduser()
        if not path.is_file():raise ValueError(f'找不到指定字体 {path}')
        return path
    root=Path(__file__).resolve().parent.parent
    paths=[p/'OPPOSans4.0.ttf' for p in [Path.cwd(),root,root/'assets',Path('work')]]
    paths += [Path(p) for p in ['C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/NotoSansSC-VF.ttf',
        '/System/Library/Fonts/PingFang.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']]
    for p in paths:
        if p.is_file():return p
    raise ValueError('请用 --font 指定实际使用的中文字体。支持 TTF、OTF、TTC 的首个字体。')

def parse():
    p=argparse.ArgumentParser(description='从规则方块马赛克生成汉字候选。输出为拟合数据，需再核对。')
    p.add_argument('image',type=Path,help='本地截图')
    p.add_argument('--out',type=Path,default=Path('result'),help='新的输出目录')
    p.add_argument('--font',help='中文字体路径，也可设置 MOSAIC_FONT')
    p.add_argument('--box',type=parse_box,help='左,上,右,下，右下开区间')
    p.add_argument('--step',type=int,help='格子边长，和 --box 同用时锁定左上边界')
    p.add_argument('--prefix',default='',help='已知的同一行中文开头，可含空格')
    p.add_argument('--hint',default='',help='主题词，只影响排序。不要输入参考答案')
    p.add_argument('--terms',type=Path,help='可选 UTF-8 中文词表，每行一个待核对的词')
    p.add_argument('--search-sizes',help='用已知前缀比较多个像素字号，如 49,51,53,55')
    p.add_argument('--full',action='store_true',help='含 GB2312 二级字，适合罕见字')
    p.add_argument('--gray',action='store_true',help='禁用针对绿色气泡的色度加权')
    p.add_argument('--parity',default='0,0',choices=['0,0','1,0','0,1','1,1'],help='JPEG 色度采样奇偶偏移 x,y')
    p.add_argument('--size',type=float,help='字号，像素')
    p.add_argument('--weight',type=int,default=387,help='可变字体字重')
    p.add_argument('--line-height',type=float,help='相邻两行基线距离，像素')
    p.add_argument('--x0',type=int,help='第一个字起点相对首格中心的水平偏移')
    p.add_argument('--baseline',type=int,help='首行基线相对首格中心的垂直偏移')
    p.add_argument('--pitch',type=float,help='锁定等宽字距')
    p.add_argument('--only',help='只计算指定的行，如 1,3,7-9')
    p.add_argument('--top',type=int,default=10,help='每个字位最多保留多少个候选，2 到 50')
    p.add_argument('--layout',type=Path,help='手工字位 JSON，如 {"1":[-18,35,88]}')
    p.add_argument('--explore',action='store_true',help='即使前缀校准较差也继续，输出全部视为待核验')
    return p.parse_args()

def layouts(x0,size,width,pitch,manual):
    if manual is not None:
        ar=np.array(manual,dtype=int)
        if ar.ndim!=1 or not 1<=len(ar)<=128 or np.any(np.diff(ar)<=0) or ar[-1]>=width or ar[0]<-size:
            raise ValueError('手工字位需要按升序列出且与可见范围相交。')
        return [('自定',ar,0)]
    # Empirical line spacing families for justified Android text. Never assume one pitch across all lines.
    scale=size/53
    n=min(128,int((width-x0)/(.9*size))+2)
    if pitch:
        specs=[(pitch/scale,0,False)]
    else:
        specs=[(51.77,-.36,False),(53,0,False),(54.1,-.11,False),
               (54.425,-.383,True),(51.75,0,False),(55.75,-.05,False),
               (52.3,-.2,False),(53.8,-.3,False),(54.4,-.14,False)]
    out=[]
    for p,r,g in specs:
        for idx in (range(1,n) if g else [-1]):
            arr=positions(x0,p*scale,n,idx,15.4*scale,r)
            arr=arr[(arr<width)&(arr>-size)]
            if len(arr)==0 or (g and idx>=len(arr)):continue
            label=f'{p*scale:.2f}'+(f' 第{idx}字后留空' if g else '')
            out.append((label,arr,3.5 if g else 0))
    return out

def rank_line(bank,q,c,step,size,base,layouts_,args,line,parity,anchor=None):
    origins=np.unique(np.concatenate([a for _,a,_ in layouts_]))
    scores,bg,ns,rows=line_costs(bank,q,c,step,base,size,origins,parity)
    if not len(rows) or not len(ns):raise ValueError(f'第 {line} 行没有采样点，请核对基线和行高')
    # Log evidence includes a per-glyph complexity penalty and a blank baseline.
    val=bank.prior[None,:]-scores
    m=val.max(axis=1)
    evidence=bg+m+np.log(np.exp(val-m[:,None]).mean(axis=1))
    options=[]
    for label,ar,penalty in layouts_:
        codes=np.searchsorted(origins,ar)
        if anchor:
            shared=min(len(ar),len(anchor))
            penalty+=float(np.minimum(abs(ar[:shared]-anchor[:shared]),12).sum()*2)
            penalty+=max(0,len(anchor)-len(ar))*30
        options.append((float(evidence[codes].sum()-penalty),label,ar,codes))
    options.sort(key=lambda r:-r[0])
    def describe(v):
        return {'layout':v[1],'relative_score':round(v[0]-options[0][0],2),
                'x':v[2].tolist(),'raw':''.join(bank.chars[t] for t in val[v[3]].argmax(1))}
    info=describe(options[0])
    info.update(line=line,alternatives=[describe(v) for v in options[1:3]],slots=[])
    for k in options[0][3]:
        r=scores[k]
        idx=np.argpartition(-val[k],min(args.top,len(r))-1)[:args.top]
        idx=idx[np.argsort(-val[k,idx])]
        best=float(r.min())
        ties=int((r<=best+2.).sum())
        # Ambiguity is empirical. Blank cells can be punctuation, line ends or missing strokes.
        if ns[k]<3 or bg[k]<.4:flag='空'
        elif best/ns[k]>2.65:flag='偏'
        elif ties>1 or np.partition(r,1)[1]-best<3.5:flag='多'
        else:flag='优'
        info['slots'].append(dict(x=int(origins[k]),status=flag,samples=int(ns[k]),near=ties,
             best=round(best,2),choices=[[bank.chars[t],round(float(r[t]),2)] for t in idx]))
    info['evidence']=''.join(v['choices'][0][0] if v['status']=='优' else '□' for v in info['slots'])
    if anchor:
        info['known']=''.join(args.prefix.split())
    info['terms']=[]
    codes=options[0][3]
    cost=scores[codes]
    for word,keys in args.term_keys:
        for pos in range(len(codes)-len(keys)+1):
            ix=np.arange(pos,pos+len(keys))
            observed=cost[ix,keys]
            diff=observed-cost[ix].min(axis=1)
            if (np.max(diff)<=9 and np.mean(diff)<4 and
                    sum(bg[codes[ix]]>1)>=min(2,len(keys)-1) and not (observed>ns[codes[ix]]*3).any()):
                info['terms'].append([pos+1,word,round(float(diff.mean()),2)])
    info['terms']=sorted(info['terms'],key=lambda t:(-len(t[1]),t[-1]))[:20]
    args.context.collect(info,cost,info['x'],q[rows],step)
    return info

def main():
    a=parse()
    font=font_path(a.font or os.environ.get('MOSAIC_FONT'))
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        raise ValueError('输出位置已包含文件。为保留上次的结果，请用 --out 另选空目录。')
    if not 2<=a.top<=50:raise ValueError('--top 取值应在 2 到 50 之间。')
    with Image.open(a.image) as im:
        grid=probe(np.asarray(ImageOps.exif_transpose(im).convert('RGB')),a.box,a.step)
    q,c=features(grid)
    if a.gray:c=None
    step=grid['step']
    size=a.size if a.size is not None else 53*step/19
    if a.search_sizes:
        sizes=list(map(float,a.search_sizes.split(',')))
        if not a.prefix or len(sizes)>20 or not all(10<=z<=160 for z in sizes):
            raise ValueError('--search-sizes 需要 --prefix，最多 20 个 10–160 范围内的字号')
        trials=[]
        for z in sizes:
            try:
                test=calibrate(q,step,z,a.x0 if a.x0 is not None else round(-18*z/53),
                    a.baseline if a.baseline is not None else round(27*z/53),a.prefix,font,a.weight,
                    a.pitch,a.x0 is not None,a.baseline is not None)
                trials.append((test['loss'],z))
            except ValueError:
                continue
        if not trials:raise ValueError('没有可用的字号。请检查前缀是否完整落在首行。')
        size=min(trials)[1]
        print('字号比较（误差，字号）',sorted(trials),flush=True)
    lh=a.line_height if a.line_height is not None else 68*size/53
    base=a.baseline if a.baseline is not None else round(27*size/53)
    x0=a.x0 if a.x0 is not None else round(-18*size/53)
    parity=tuple(map(int,a.parity.split(',')))
    if not (10<=size<=160 and .85*size<=lh<=5*size and (a.pitch is None or .7*size<=a.pitch<=1.5*size)):
        raise ValueError('核对字号、行高与字距。字号支持 10–160 像素。')
    if not -size<x0<q.shape[1]*step or abs(base)>size*2:
        raise ValueError('首字坐标或基线超出范围。')
    print('采样',q.shape,'格宽',step,'字体',font.name,flush=True)
    warn=list(grid['diagnostics']['warnings'])
    if c is None:warn.append('未使用绿色气泡的邻域色度。请用已知字复核。')
    if 'oppo' not in font.name.lower():warn.append('未使用 OPPO Sans，需核对字体与字重。')
    if size/step<2.2:warn.append('每字采样很少，多个字可能完全相同。')
    cal=None
    if a.prefix:
        cal=calibrate(q,step,size,x0,base,a.prefix,font,a.weight,a.pitch,a.x0 is not None,a.baseline is not None)
        print('开头校准',cal,flush=True)
        x0,base=cal['x0'],cal['baseline']
        if cal['weak']:
            warn.append('已知开头拟合较弱，整份输出只能用于排查。')
            if not a.explore:
                raise ValueError('开头拟合较弱。核对字体、网格和字号。仅作排查时可加 --explore。')
    else:warn.append('没有已知开头，几何参数未经验证。')
    if a.pitch is None and not a.layout:warn.append('自动字距仅覆盖常见安卓排版。连续偏差时另试手工字位或混排验证。')
    chosen=None
    if a.only:
        chosen=set()
        for s in a.only.split(','):
            parts=list(map(int,s.split('-')))
            if len(parts)>2 or parts[-1]<parts[0] or parts[0]<1 or parts[-1]>500: raise ValueError('无效的 --only 行号')
            chosen.update(range(parts[0],parts[-1]+1))
    manual=json.loads(a.layout.read_text(encoding='utf-8-sig')) if a.layout else {}
    if not isinstance(manual,dict):raise ValueError('手工字位须为 JSON 对象。')
    n=1+int(((len(q)-1)*step-base+.80*size)//lh)
    if n<1 or n>500 or (chosen and max(chosen)>n):raise ValueError(f'估计有 {n} 行。请调整 --only、选框或行高。')
    words=[]
    if a.terms:
        words=list(dict.fromkeys(t.strip() for t in a.terms.read_text(encoding='utf-8-sig').splitlines() if t.strip()))
        if len(words)>500 or any(not 2<=len(w)<=16 or any(c.isspace() or ord(c)<128 for c in w) for w in words):
            raise ValueError('词表最多 500 行，每行 2–16 个全角字。英文和数字用 phrase.py。')
    from contextual import Context
    from assist import enrich,packet
    bank=Bank(font,size,a.weight,charset(a.full,a.prefix+a.hint+''.join(words)),a.hint)
    a.context=Context(bank)
    a.term_keys=[(w,[bank.chars.index(c) for c in w]) for w in words if all(c in bank.chars for c in w)]
    if len(a.term_keys)!=len(words):warn.append('已跳过部分缺字的待核词。')
    if len(bank.chars)<100:raise ValueError('可用汉字过少，请核对中文字体。')
    meta=dict(font=font.name,family=bank.family,size=size,weight=a.weight,step=step,baseline=base,x0=x0,
        line_height=lh,chars=len(bank.chars),chroma=c is not None,grid_box=grid['box'],parity=parity)
    data=dict(parameters=meta,prefix=a.prefix,hint=a.hint,calibration=cal,warnings=warn,lines=[])
    for w in warn:print('注意',w)
    for l in sorted(chosen or range(1,n+1)):
        rules=layouts(x0,size,(q.shape[1]-1)*step+1,a.pitch,manual.get(str(l)))
        if not rules:raise ValueError('没有可见字位。请检查 --x0、选框和字号。')
        if l==1 and cal and not manual.get('1'):
            # Keep calibrated locations, including 1 px shifts that affect a sampled stroke.
            anchors=cal['positions']
            for label,ar,penalty in rules[:]:
                if len(ar)>=len(anchors) and np.max(np.abs(ar[:len(anchors)]-anchors))<=2:
                    adjusted=ar.copy()
                    adjusted[:len(anchors)]=anchors
                    rules.append((label+' 校准',adjusted,penalty))
        row=rank_line(bank,q,c,step,size,round(base+(l-1)*lh),rules,a,l,parity,
                      cal['positions'] if l==1 and cal else None)
        data['lines'].append(row)
        print(f"{l:02d}  {row['evidence']}  {row['layout']}",flush=True)
    a.context.solve(data)
    enrich(data,grid,font)
    a.out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('grid',grid),('candidates',data)]:
        (a.out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False),encoding='utf-8')
    (a.out/'deepseek.txt').write_text(packet(data),encoding='utf-8')
    print('候选包已写入',a.out,'。优先查看 deepseek.txt。□ 表示不确定。')

if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,KeyError,TypeError,ft.FT_Exception,Image.DecompressionBombError) as e:
        raise SystemExit('未完成：'+str(e))
