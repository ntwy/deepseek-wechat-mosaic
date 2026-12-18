"""Private JSON adapter for DSH. Called as an isolated Python script, never a shell command built from user text."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import uuid

# Bound parallel BLAS work for several independent chat windows.
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/'vendor')]
RESULTS=Path.cwd()/'mosaic-results'

def fail(msg):
    raise ValueError(msg)

def local(value,extensions):
    if not isinstance(value,str) or value.startswith(('//','\\\\')) or '://' in value:
        fail('请使用本地文件路径')
    p=Path(value).resolve(strict=True)
    if not p.is_file() or p.suffix.lower() not in extensions:
        fail('请核对文件类型及路径 '+p.name)
    return str(p)

def default_font(request=None):
    if request:
        return local(request,{'.ttf','.otf','.ttc'})
    paths=[ROOT/'assets'/'OPPOSans4.0.ttf',Path.cwd()/'OPPOSans4.0.ttf',
           Path('C:/Windows/Fonts/msyh.ttc'),Path('/System/Library/Fonts/PingFang.ttc'),
           Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
    return next((str(p.resolve()) for p in paths if p.is_file()),None)

def destination(job):
    if not re.fullmatch(r'[a-f0-9]{16}',job):
        fail('任务编号无效')
    d=RESULTS/job
    if d.resolve()!=d or RESULTS.resolve()!=RESULTS:
        fail('结果目录不应使用符号链接或联接')
    return d

def invoke(fn,argv):
    old=sys.argv
    sys.argv=argv
    buf=io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            fn()
    finally:
        sys.argv=old
    return buf.getvalue().strip()

def main(op,a):
    job=uuid.uuid4().hex[:16]
    out=destination(job)
    if op=='status':
        import importlib.metadata
        libs={}
        for mod,dist in [('numpy','numpy'),('PIL','Pillow'),('freetype','freetype-py')]:
            try:
                __import__(mod)
                try: libs[mod]=importlib.metadata.version(dist)
                except importlib.metadata.PackageNotFoundError:libs[mod]='已加载'
            except (ImportError,OSError):libs[mod]='缺失或不兼容'
        return json.dumps(dict(plugin='dsh-plugin-wechat-mosaic',version='2.1.0',python=sys.version.split()[0],
            bert_assets=all((ROOT/'assets'/'bert-base-chinese'/n).is_file() for n in ('model.safetensors','vocab.txt')),
            modules=libs,font=Path(default_font()).name if default_font() else '未配置'),ensure_ascii=False)
    if op=='compare':
        from compare import report,read_text,display
        paths=[Path(local(a[k],{'.txt','.md'})) for k in ('original','guess')]
        result=report(*(read_text(p) for p in paths),a.get('known_prefix'))
        out.mkdir(parents=True,exist_ok=False)
        target=out/'report.json'
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):display(result)
        return '报告 '+str(target)+'\n'+buf.getvalue()
    font=default_font(a.get('font'))
    if not font:fail('请提供实际的中文字体文件路径 font')
    if op=='analyze':
        import run
        image=local(a['image'],{'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'})
        if not {k for k,v in a.items() if k not in ('image','font') and v is not False and v is not None}:
            from automatic import analyze
            text=analyze(image,font,out)
            if text:return f'job={job}\n'+text[:12000]
            fail('未找到可校准的绿色方格气泡。请检查分辨率，或用 box 指定手动分析范围。')
        v=['run.py',image,'--full','--font',font,'--out',str(out)]
        for name in ('prefix','hint','only','box','step','size','line_height','weight','x0','baseline','pitch'):
            if name in a:v.append('--'+name.replace('_','-')+'='+str(a[name]))
        if a.get('gray'):v.append('--gray')
        log=invoke(run.main,v)
        text=(out/'deepseek.txt').read_text(encoding='utf8')
        note='已截断显示。请按需读取保存的候选文件。' if len(text)>13500 else ''
        summary='\n'.join(v for v in log.splitlines() if v.startswith(('开头校准','采样','注意')))
        return f'job={job}\n候选 {out / "deepseek.txt"}\n{summary[:850]}\n{note}\n{text[:13500]}'
    if op=='review':
        from review import report
        data=json.loads((destination(a['job'])/'candidates.json').read_text(encoding='utf8'))
        if data['parameters']['font']!=Path(font).name:
            fail('请使用分析时的字体')
        if data.get('route') in ('full-v2','partial-v2','mixed-v2'):
            from automatic import review
            return review(data,a['draft'])
        return report(data,font,a['draft'])
    if op=='check':
        import phrase
        d=destination(a['job'])
        data=json.loads((d/'candidates.json').read_text(encoding='utf8'))
        if data.get('route') in ('full-v2','partial-v2','mixed-v2'):
            return '自动模式已按实际字位完成像素匹配。请用 review 对照转录。手动复验区间请先用 box 限定区域后重新分析。'
        grid=local(str(d/'grid.json'),{'.json'})
        params=data['parameters']
        if Path(font).name!=params['font'] and 'font' not in a:
            fail('请通过 font 传入分析时使用的字体 '+params['font'])
        if not re.fullmatch(r'-?\d+,-?\d+',a['span']):fail('span 需要左,右两个整数')
        if not 2<=len(a['choices'])<=12 or any(not s.strip() or len(s)>64 or s.startswith('-') for s in a['choices']):
            fail('提供 2 到 12 个非空短语，长度上限 64，不能以减号开头')
        v=['phrase.py',grid,'--font',font,'--line',str(a['line']),'--span='+a['span'],'--choices',*a['choices']]
        for name in ('size','weight','line_height','baseline'):
            v+=['--'+name.replace('_','-'),str(params[name])]
        if not params['chroma']:v+=['--chroma','0']
        if a.get('blue'):v.append('--blue')
        return invoke(phrase.main,v)
    fail('未知操作')

if __name__=='__main__':
    try:
        data=json.loads(sys.stdin.buffer.read(64000).decode('utf-8-sig'))
        print(main(data['op'],data['args']))
    except (KeyError,OSError,TypeError,ValueError,ImportError) as e:
        raise SystemExit('未完成。'+str(e))
