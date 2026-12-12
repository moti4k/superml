"""Replay a historical study under its pinned C61–65 search sources in an isolated copy."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from ml_system.fit_budget import sha


ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = {
    'sealed_search.py': '2ff4637d869a16d596b4b0a5b49345e082c5e1c56dfbcbf39ad5569acda7e6cd',
    'selection_audit.py': '541540adc4f633d4c8afa4d74ca20562c6eac53db5287e2c249e092df5db3d41',
}


def run(module, args):
    with tempfile.TemporaryDirectory(prefix='superml-c65-') as name:
        directory = Path(name)
        package = directory / 'ml_system'
        shutil.copytree(ROOT / 'ml_system', package, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for filename, expected in SNAPSHOT.items():
            path = Path(__file__).with_name(filename)
            if sha(path) != expected:
                raise ValueError(f'Archived source changed: {filename}')
            shutil.copyfile(path, package / filename)
        for link in ('benchmarks', 'skills'):
            (directory / link).symlink_to(ROOT / link, target_is_directory=True)
        env = {**os.environ, 'PYTHONPATH': str(directory), 'PYTHONDONTWRITEBYTECODE': '1',
               'PYTHONSAFEPATH': '1'}
        result = subprocess.run([sys.executable, '-P', '-m', module, *args], env=env)
        raise SystemExit(result.returncode)
