"""Reproduce the external C31 comparison with per-fold Linux isolation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from ml_system.campaign.assessment import SHA256
from ml_system.fit_budget import sha
from ml_system.sealed import read, write


PROBE = """
import os
from pathlib import Path
import sys
if os.readlink('/proc/self/ns/net') == sys.argv[1]:
    raise RuntimeError('The child still shares the operator network namespace')
for filename in sys.argv[2:]:
    try:
        with Path(filename).open('rb') as stream:
            stream.read(1)
    except (FileNotFoundError, PermissionError):
        continue
    raise RuntimeError(f'Restricted input could be read: {filename}')
"""


def run(protocol, archive, metadata, output, workers):
    protocol, archive, metadata, output = (path.resolve() for path in (protocol, archive, metadata, output))
    if not SHA256.fullmatch(read(protocol)["blind_plan_sha256"]):
        raise ValueError("The registered blind plan needs a complete SHA256")
    sources = {archive.parent, metadata.parent}
    if any(output.is_relative_to(path) for path in sources):
        raise ValueError("Put the run directory outside the data archive directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    original_net = os.readlink("/proc/self/ns/net")
    prefix = ("bwrap", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
              "--unshare-net", "--unshare-pid", "--die-with-parent")
    python = sys.executable
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    prepare = (*prefix, "--bind", str(output.parent), str(output.parent),
               "--setenv", "TMPDIR", str(output.parent), "--", python)
    subprocess.run([*prepare, "-c", PROBE, original_net], check=True, env=env)
    started = perf_counter()
    subprocess.run([*prepare, "-m", "ml_system.campaign.kneemri", str(protocol), str(archive),
                    str(metadata), str(output)], check=True, env=env)
    preparation_seconds = perf_counter() - started
    frozen_protocol = output / "protocol.json"
    frozen_protocol.write_bytes(protocol.read_bytes())
    if sha(frozen_protocol) != read(output / "registration.json")["protocol_sha256"]:
        raise ValueError("The protocol changed during input preparation")
    spec = read(frozen_protocol)
    folds = [output / f"fold-{i}" for i in range(spec["folds"])]
    print(f"Prepared {len(folds)} isolated folds", flush=True)

    def fit_fold(i):
        fold = folds[i]
        others = [path for path in folds if path != fold]
        private = fold / "private"
        mounts = tuple(piece for path in (private, *sorted(sources), *others) for piece in ("--tmpfs", str(path)))
        child = (*prefix, "--bind", str(fold), str(fold), "--setenv", "TMPDIR", str(fold), *mounts, "--", python)
        deny = [archive, metadata, private / "targets.npz", *(path / "train.npz" for path in others)]
        subprocess.run([*child, "-c", PROBE, original_net, *map(str, deny)], check=True, env=env)
        start = perf_counter()
        subprocess.run([*child, "-m", "ml_system.campaign.kneemri_trial", "fit", str(frozen_protocol),
                        str(output), "--fold", str(i)], check=True, env=env)
        seconds = perf_counter() - start
        print(f"Fit and verified fold {i} in {seconds:.1f} s", flush=True)
        return seconds

    with ThreadPoolExecutor(max_workers=workers) as pool:
        times = list(pool.map(fit_fold, range(len(folds))))
    subprocess.run([python, "-m", "ml_system.campaign.kneemri_trial", "grade", str(frozen_protocol), str(output)],
                   check=True, env=env)
    write(output / "execution.json", {
        "prep_network_namespace_probed": True, "fit_network_and_input_denials_probed": True,
        "denied_input_scope": "Original archive and metadata, active fold targets, and all other folds.",
        "workers": workers, "preparation_wall_seconds": preparation_seconds, "fit_fold_wall_seconds": times,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.protocol, args.archive, args.metadata, args.output, args.workers)


if __name__ == "__main__":
    main()
