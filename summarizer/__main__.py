"""python -m summarizer article.txt -k 3        (or pipe text in)"""

import argparse
import sys
from pathlib import Path

from .extractive import summarize

parser = argparse.ArgumentParser(prog="summarizer", description=__doc__)
parser.add_argument("file", nargs="?", help="text file; reads standard input if left out")
parser.add_argument("-k", type=int, default=3, help="number of sentences")
args = parser.parse_args()
print(summarize(Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read(),
                args.k))
