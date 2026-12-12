"""Replay held and development results with the search sources used for C65."""
import sys
from . import c65
from .ballot_audit_c65 import REPORT, audit

if __name__ == '__main__':
    c65.run('benchmarks.system.ballot_audit_c65', sys.argv[1:])
