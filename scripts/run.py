"""Two-stage entry point for a Codex-reviewed run."""
from pathlib import Path
import argparse,shutil
from build import measure
parser=argparse.ArgumentParser()
parser.add_argument('source',help='New MP4 file, or prior measurement directory with --review')
parser.add_argument('--shots')
parser.add_argument('--review')
args=parser.parse_args()
if Path(args.source).is_file():
    from extract import run
    d=run(args.source,args.shots)
else:
    d=Path(args.source)
    if not args.review:parser.error('Use --review to finalize a measured directory')
measure(d,args.review)
if args.review:
    from media import render
    from verify import verify
    render(d)
    for p in Path('viewer').glob('*'):
        if p.is_file():shutil.copyfile(p,d/p.name)
    verify(d)
else:print('Review candidates and source frames, then finalize with --review.')
print(d.resolve())
