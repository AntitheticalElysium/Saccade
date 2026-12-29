"""Conservative cooperative stop for long-lived experiments. No job submission or management."""

import os, subprocess, time
from base29 import GPU

THEN = 0.0


def check(now=False):
    global THEN
    if not GPU:
        return
    if not now and time.monotonic() - THEN < 1.5:
        return
    if (
        subprocess.call(
            ["systemctl", "--user", "is-active", "--quiet", "saccade-eight-commands.service"], timeout=6
        )
        == 0
    ):
        raise RuntimeError(
            "The other scheduled experiment is starting. Reopen the preceding group when free."
        )
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory,name", "--format=csv,noheader,nounits"],
        text=True,
        timeout=8,
    )
    for row in rows.strip().splitlines():
        pid, used, name = row.split(", ", 2)
        if int(pid) == os.getpid():
            continue
        if int(used) <= 192 and (
            name.startswith("/usr/share/code/code --type=gpu-process ") or name == "swaync"
        ):
            continue
        raise RuntimeError(
            "A second process has taken the device, leaving the previous complete snapshot for later: " + pid
        )
    THEN = time.monotonic()
