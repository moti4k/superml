"""Run offline retrieval and separate grading against a prepared issue panel."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from ml_system.campaign.assessment import SHA256
from ml_system.sealed import read, write


PROBE = """
import os
from pathlib import Path
import sys
if os.readlink('/proc/self/ns/net') == sys.argv[1]:
    raise RuntimeError('The child still shares the operator network namespace')
for argument in sys.argv[2:]:
    try:
        Path(argument).open('rb').close()
    except (FileNotFoundError, PermissionError):
        continue
    raise RuntimeError(f'Restricted input could be read: {argument}')
"""


def run(protocol, parquet, archives, output, workers):
    protocol, parquet, archives, output = (path.resolve() for path in (protocol, parquet, archives, output))
    if not SHA256.fullmatch(read(protocol)["blind_plan_sha256"]):
        raise ValueError("The registered blind plan needs a complete SHA256")
    if any(path.is_relative_to(parquet.parent) for path in (protocol, archives, output)):
        raise ValueError("Use a separate directory for the original task parquet")
    private = sorted(path for path in output.parent.glob("*/private") if path.is_dir())
    if output / "private" not in private:
        raise ValueError("The output directory needs separately prepared held labels")
    masks = tuple(piece for path in (parquet.parent, *private) for piece in ("--tmpfs", str(path)))
    net = os.readlink("/proc/self/ns/net")
    sandbox = ("bwrap", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "--unshare-net",
               "--unshare-pid", "--die-with-parent", "--bind", str(output), str(output),
               "--setenv", "TMPDIR", str(output), *masks, "--", sys.executable)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    denied = [parquet, *(path / "targets.json" for path in private)]
    subprocess.run([*sandbox, "-c", PROBE, net, *map(str, denied)], check=True, env=env)
    phase = ("-m", "ml_system.campaign.code_localization")
    arguments = [*map(str, (protocol, archives, output)), "--workers", str(workers)]
    subprocess.run([*sandbox, *phase, "fit", *arguments], check=True, env=env)
    subprocess.run([sys.executable, *phase, "grade", *arguments], check=True, env=env)
    write(output / "execution.json", {"network_namespace_probed": True, "truth_and_parquet_denial_probed": True,
          "masked_held_target_directories": len(private), "workers": workers})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    options = parser.parse_args()
    run(options.protocol, options.parquet, options.archives, options.output, options.workers)


if __name__ == "__main__":
    main()
