import sys

from . import run

if len(sys.argv) < 2:
    raise SystemExit('Pass a historical module name and its arguments')
run(sys.argv[1], sys.argv[2:])
