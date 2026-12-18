"""Run the plugin's automatic pipeline on a local file without a chat service."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
import bridge

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path,nargs='?')
    parser.add_argument('--font',type=Path,help='Use a local Chinese font')
    parser.add_argument('--status',action='store_true',help='Check runtime and model files')
    args=parser.parse_args()
    if args.status:
        print(bridge.main('status',{}))
        return
    if not args.image:
        parser.error('Supply an image path or --status.')
    request={'image':str(args.image)}
    if args.font: request['font']=str(args.font)
    try:
        print(bridge.main('analyze',request))
    except (ImportError,OSError,TypeError,ValueError) as exc:
        parser.error(str(exc))

if __name__=='__main__':
    main()
