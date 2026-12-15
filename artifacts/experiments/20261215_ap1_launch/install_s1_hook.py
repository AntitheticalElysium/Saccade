"""Attach the one-shot AP1 S1 (saccade/design/AP1_S1.md) to the running AP1 world's invocation: on its successful
exit, saccade.eval.after_p1 selects the checkpoint and runs full S1. Adapted from artifacts/saccade_m0/checks/auto_s1
(10-27) for AP1's run folder and evaluator digest. No trainer restart, no GPU work until training exits.
Usage: python -m artifacts.experiments.20261215_ap1_launch.install_s1_hook [WORLD_SEED] (default 1)."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def ctl(*args):
    return subprocess.run(["systemctl", "--user", *args], check=True, capture_output=True, text=True).stdout


def properties(unit, *names):
    return dict(line.split("=", 1) for line in ctl("show", unit, *[f"-p{x}" for x in names]).splitlines() if "=" in line)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    parent, child = f"saccade-ap1-world{seed}.service", f"saccade-ap1-s1-world{seed}.service"
    before = properties(parent, "ActiveState", "MainPID", "InvocationID", "OnSuccess")
    if before["ActiveState"] != "active" or before["OnSuccess"] not in ("", child):
        raise RuntimeError("Expected the running AP1 world without a different completion hook")
    run = ROOT / f"artifacts/saccade_ap1/p1_world{seed}"
    if (run / "s1/selection.json").exists():
        raise RuntimeError("A previous S1 attempt already exists")
    (run / "s1").mkdir(parents=True, exist_ok=True)
    digest = subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "saccade.eval.after_p1", "--digest"], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout.strip()
    unit = run / child
    unit.write_text(f"""[Unit]
Description=One-shot full AP1 S1 after world seed {seed}
After={parent}

[Service]
Type=exec
WorkingDirectory={ROOT}
Environment=MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Environment=OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
Environment=SACCADE_P1_UNIT={parent} SACCADE_P1_INVOCATION={before['InvocationID']}
Environment=SACCADE_S1_SHA256={digest}
MemoryMax=20G
Restart=no
ExecStart={ROOT}/.venv/bin/python -u -m saccade.eval.after_p1 {run} {seed}
""")
    ctl("link", "--runtime", str(unit))
    dropdir = Path(os.environ["XDG_RUNTIME_DIR"]) / "systemd/user" / (parent + ".d")
    dropdir.mkdir(parents=True, exist_ok=True)
    (dropdir / "50-s1.conf").write_text(f"[Unit]\nOnSuccess={child}\n")
    ctl("daemon-reload")
    after = properties(parent, "ActiveState", "MainPID", "InvocationID", "OnSuccess")
    assert before["MainPID"] == after["MainPID"] and before["InvocationID"] == after["InvocationID"]
    assert after["OnSuccess"] == child
    evaluator = properties(child, "LoadState", "ActiveState", "Restart", "MemoryMax", "Environment", "ExecStart")
    assert evaluator["LoadState"] == "loaded" and evaluator["ActiveState"] == "inactive"
    report = {"parent": after, "evaluator": evaluator, "unit_file": str(unit), "evaluation_source_sha256": digest}
    (Path(__file__).resolve().parent / f"installation_world{seed}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
