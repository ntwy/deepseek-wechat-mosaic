"""Check a line-preserving draft without looking at a reference answer."""
import re
import phrase

def report(data,font,draft):
    raw=draft.strip().splitlines()
    rows=data['lines']
    if len(raw)!=len(rows):
        raise ValueError(f'草稿需与本次分析的 {len(rows)} 行逐行对应。不要夹入标题、备注或空行。')
    p=data['parameters']
    a=phrase.parser().parse_args(['unused','--font',font,'--weight',str(p['weight']),
        '--size',str(p['size']),'--line','1','--span=0,1','--choices','x'])
    glyph=phrase.renderer(a)
    lines=[]
    for row,text in zip(rows,raw):
        errors=[]
        label=row['line']
        text=text.strip()
        if len(text)>400:raise ValueError('每行请限制在 400 字以内。')
        if label==1 and data['prefix'] and not text.startswith(data['prefix']):
            errors.append('必须逐字以已知开头起始，包含其中空格。')
        for k,w,_ in row.get('repeats',[]):
            if w not in text:errors.append(f'第{k}字位可复现已知片段“{w}”，请复核对应标点及词组。')
        if row['mixed']:
            latin=re.findall(r'[A-Za-z0-9]+(?:[./_-][a-zA-Z0-9]+)*',text)
            if len(latin)<len(row['mixed']) and '□' not in text:errors.append('存在多段疑似混排，勿全写成汉字。')
            if any('行尾数字' in m['note'] for m in row['mixed']) and not re.search('[0-9]',text):errors.append('可能遗漏数字。')
        else:
            n=len(''.join(text.split()))
            limit=row['usable']
            if n>limit and not any(c.isascii() and c.isalnum() for c in text):
                errors.append(f'有效字位约 {limit}，当前 {n} 字。排查重复前缀、多字或短标点。')
            elif n<limit-1 and row['no_ink_tail']<2:
                errors.append(f'有效字位约 {limit}，当前 {n} 字。注意漏字及跨行词。')
        last=row['last_ink']
        try:
            width=sum(glyph(c)[-1] for c in text if c!='□')
        except ValueError:
            width=None
        if width is not None and last is not None and '□' not in text:
            stop=row['x'][0]+width
            if stop>row['end']+.65*p['size']:
                errors.append('渲染长度超出可见行宽。')
            if row['no_ink_tail']>=4 and stop>last+2.35*p['size']:errors.append('尾部连续无墨迹，不应追加词。')
            if stop<last-.85*p['size']:errors.append('右侧仍有明显笔画，请复查漏字。')
        if errors:lines.append(f'{label:02d} '+ ' '.join(errors))
    return ('\n'.join(lines) if lines else '未发现明显的前缀、长度或混排冲突。')+'\n只检查结构，不代表逐字正确。弱证据保留不确定度。'
