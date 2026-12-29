"""An isolated AP1. No motor, no expert or imitation. No auto-start of a future stage."""

import os, json, time, shutil
from base import TR, torch, FAST, BASE, HERE, install, configuration, provenance


def run():
    receipt = json.loads((HERE / "decision.json").read_text())
    assert receipt["ready"] and receipt["world"] == "craftax"
    assert torch.cuda.is_available() and os.environ.get("MAMBA_DETERMINISTIC") == "1"
    assert not any(k.startswith("QS_") for k in os.environ)
    assert (HERE / "package.json").read_bytes()
    assert BASE.name == "p1_world1" and BASE.parent.name == "saccade_ap1_shared_craftax"
    mode = receipt["settings"]
    assert mode in (FAST, FAST + "+refresh", FAST.replace("+form", ""), FAST.replace("+form", "") + "+refresh")
    cfg = configuration(mode)
    assert cfg["p1"]["frames"] == 25600000 and cfg["data"]["chunk_steps"] == [64, 256]
    if BASE.exists() and not (BASE / "latest.pt").is_file():
        if any(BASE.iterdir()):
            raise RuntimeError("No initial recovery point in nonempty folder")
    if not (BASE / "latest.pt").exists() and shutil.disk_usage(BASE.parents[1]).free < 2.9 * 2**30:
        raise RuntimeError("An initial 2.9 GiB is required by the measured disk envelope")
    torch.cuda.set_per_process_memory_fraction(0.868)
    provenance()
    print("private world", mode, BASE, time.strftime("%F %T"), flush=True)
    with install(mode):
        TR.p1(cfg, 1, BASE, log_every=25)
    print("world finished", time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    run()
