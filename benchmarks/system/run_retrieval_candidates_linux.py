"""Run the frozen candidate-pool experiment with CUDA and isolated grading data."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from ml_system.sealed import read, write
from ml_system.workflow import LINUX_PROBE


MODULE = "benchmarks.system.retrieval_candidates"


def run(protocol, raw, model, output, hidden):
    protocol, raw, model, output = (path.resolve() for path in (protocol, raw, model, output))
    masked = {raw, *(path.resolve() for path in hidden)}
    if any(not directory.is_dir() for directory in masked):
        raise ValueError("Every masked source must be a directory")
    if any(path.is_relative_to(directory) for path in (protocol, output, model) for directory in masked):
        raise ValueError("Keep the protocol, output and model outside the masked source directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    child = (sys.executable, "-m", MODULE)
    spec = read(protocol)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "0",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "TOKENIZERS_PARALLELISM": "false"}
    subprocess.run([*child, "prepare", str(protocol), str(output), "--raw", str(raw)], check=True, env=env)
    masked.add(output / "private")
    denied = [raw / data["test"]["file"] for data in spec["source"].values()]
    denied.extend(output / "private" / f"{name}-targets.json" for name in spec["source"])
    for directory in hidden:
        denied.extend(p.resolve() for p in directory.rglob("test.tsv"))
        denied.extend(p.resolve() for p in directory.rglob("targets.json"))
    devices = ["/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"]
    sandbox = ["bwrap", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "--unshare-net", "--unshare-pid",
               "--die-with-parent", "--bind", str(output), str(output), "--setenv", "TMPDIR", str(output)]
    sandbox.extend(item for device in devices if Path(device).exists() for item in ("--dev-bind", device, device))
    sandbox.extend(item for path in sorted(masked) for item in ("--tmpfs", str(path)))
    prefix = [*sandbox, "--", sys.executable]
    subprocess.run([*prefix, "-c", LINUX_PROBE, os.readlink("/proc/self/ns/net"), *map(str, denied)], check=True, env=env)
    subprocess.run([*prefix, "-m", MODULE, "rank", str(protocol), str(output), "--model", str(model)],
                   check=True, env=env, timeout=spec["budget"]["ranking_wall_seconds"])
    subprocess.run([*child, "grade", str(protocol), str(output)], check=True, env=env)
    write(output / "execution.json", {"network_namespace_probed": True, "held_file_denials_probed": len(denied),
                                      "cuda_devices": 1})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hide", type=Path, action="append", default=[])
    options = parser.parse_args()
    run(options.protocol, options.raw, options.model, options.output, options.hide)


if __name__ == "__main__":
    main()
