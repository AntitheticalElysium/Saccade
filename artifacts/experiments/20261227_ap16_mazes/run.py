"""AP1.6's training, and nothing after it. Started by launch.sh, which goes on from the last checkpoint if there is one."""
import json, os, shutil, time

from base import BASE, HERE, TR, configuration, install, provenance, torch

FREE = 4 * 2 ** 30                                                       # the disk it asks for before it begins (PLAN.md)


def run():
    go = json.loads((HERE / "decision.json").read_text())                # written once the user has said so, after the review and the checks on the card
    assert go["ready"] and os.environ.get("MAMBA_DETERMINISTIC") == "1" and not any(k.startswith("QS_") for k in os.environ)
    cfg = configuration(go["mode"])
    assert cfg["p1"]["frames"] == 25_600_000 and cfg["data"]["chunk_steps"] == [64, 256] and "watcher" not in vars(TR)
    if not (BASE / "latest.pt").exists():
        assert not (BASE.exists() and any(BASE.iterdir())), f"{BASE} holds something, but nothing to go on from"
        assert shutil.disk_usage(HERE).free > FREE, "too little room on the disk"
    torch.cuda.set_per_process_memory_fraction(.868)                     # (as Codex's run: what the screen's own programs leave)
    provenance()
    print("AP1.6", go["mode"], time.strftime("%F %T"), flush=True)
    with install(go["mode"]):
        TR.p1(cfg, 1, BASE)
    print("AP1.6 has finished", time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    run()
