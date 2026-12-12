"""Compatibility entry point for the frozen planning and weighting studies."""
import sys
from . import c65
from .skill_audit_c65 import (ROOT, PROTOCOL, audit_choices, audit_text, digest_file,
                              observations, publish, read, register, regrade, sha)

if __name__ == '__main__':
    c65.run('benchmarks.system.skill_audit_c65', sys.argv[1:])
