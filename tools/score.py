"""Score two UTF-8 files without emitting any characters from the originals."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from compare import edits,read_text

def scores(reference,guess):
    for label,include in [('han',lambda c:'\u4e00'<=c<='\u9fff'),
                          ('nonspace',lambda c:not c.isspace())]:
        a,b=(''.join(c for c in text if include(c)) for text in (reference,guess))
        if not a:
            yield label,0,len(b),None
        else:
            yield label,len(a),len(b),len(edits(a,b))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('guess',type=Path)
    args=parser.parse_args()
    try:
        for label,n,m,d in scores(read_text(args.reference),read_text(args.guess)):
            if d is None:
                print(f'{label}  no reference characters')
            else:
                print(f'{label}  ref={n}  output={m}  edits={d}  1-CER={1-d/n:.2%}')
    except (ValueError,OSError) as exc:
        parser.error(str(exc))

if __name__=='__main__':
    main()
