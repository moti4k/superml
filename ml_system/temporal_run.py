"""A guarded experiment directory for time-ordered panels with one final evaluation."""
from contextlib import closing
from importlib.metadata import version
import os
from pathlib import Path
import sqlite3
import tempfile

from . import fit_budget, workflow
from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .runner import write_json
from .sealed import read, stage_directory


def pin(path, obj):
    if not path.exists():
        write_json(path, obj)
    if read(path) != obj:
        raise ValueError(f'Frozen record changed: {path.name}')


def files_at(path):
    return {f.relative_to(path).as_posix(): sha(f) for f in sorted(path.rglob('*')) if f.is_file()}


def sealed_fit(root, raw, module, spec, code, inputs, hide=()):
    """Caller holds a run lock. Raw data and all held targets are inaccessible in both subprocesses."""
    private = root/'data/private'
    budget = FitBudget(root/'fits', spec['max_fits'])
    mode = workflow.isolation_mode('macos' if workflow.MACOS_SANDBOX.is_file() else 'linux')
    record = dict(implementation={Path(f).name:sha(Path(f)) for f in [__file__, workflow.__file__,
                  fit_budget.__file__, *code]}, contract=spec, sources=inputs, prepared=files_at(root/'data'),
                  versions={k:version(k) for k in ('numpy','pandas','pyarrow','scipy','scikit-learn','joblib','threadpoolctl')},
                  isolation=mode, extra_masks=len(hide))
    plan = root/'registration.json'
    pin(plan, record)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        probe_files = [raw/next(iter(inputs)), next(private.iterdir()), *hide]
        if mode == 'macos':
            prefix = workflow.sandbox_command([raw, private, root/'report.json', *hide])
            probe = ['-c', workflow.ISOLATION_PROBE, *probe_files]
        else:
            mask = Path(temp)/'mask'
            mask.touch(mode=0o000)
            extra = [root/'report.json'] if (root/'report.json').exists() else []
            prefix = workflow.linux_command(raw, private, root, mask, [*hide, *extra])
            probe = ['-c', workflow.LINUX_PROBE, os.readlink('/proc/self/ns/net'), *probe_files]
        workflow.command(probe, prefix=prefix)
        seal = root/'freeze.json'
        if not seal.exists():
            if (root/'report.json').exists():
                raise ValueError('Missing pre-grade freeze')
            seconds = workflow.command(['-m', module, 'fit', root], prefix=prefix)
        else:
            seconds = read(seal)['fit_seconds']
        def receipt():
            return dict(registration=sha(plan), exports=files_at(root/'export'), ledger=digest(budget.records()),
                        budget=budget.summary(), fit_seconds=seconds, selection=sha(root/'selection.json'))
        frozen = receipt()
        if seal.exists() and read(seal) != frozen:
            raise ValueError('Frozen export or fit history changed')
        workflow.command(['-m', module, 'verify', root], prefix=prefix)
        if frozen != receipt() or record != read(plan) or files_at(root/'data') != record['prepared']:
            raise ValueError('Inputs or exports changed during verification')
        pin(seal, frozen)
    return frozen


def run(spec, raw, root, adapter, hide=()):
    raw, root = Path(raw).resolve(strict=True), Path(root).resolve()
    hide = [Path(p).resolve(strict=True) for p in hide]
    if (not raw.is_dir() or root.is_relative_to(raw) or raw.is_relative_to(root)
            or any(not p.is_file() or p.is_relative_to(root) for p in hide)):
        raise ValueError('Keep original inputs outside the run')
    adapter.validate(spec)
    root.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(root/'.lock', timeout=0)) as lock:
        lock.execute('begin immediate')
        inputs = {k:sha(raw/k) for k in adapter.filenames(spec)}
        pin(root/'inputs.json', dict(spec=spec, sources=inputs))
        if not (root/'data').exists():
            stage_directory(root, 'data', lambda p: adapter.prepare(spec, raw, p))
        if inputs != {k:sha(raw/k) for k in inputs}:
            raise ValueError('Source changed during preparation')
        frozen = sealed_fit(root, raw, adapter.MODULE, spec, adapter.CODE, inputs, hide)
        result = adapter.grade(root, spec)
        result['freeze'] = frozen
        # Reports are deliberately outside the hashed training inputs.
        pin(root/'report.json', result)
        return result
