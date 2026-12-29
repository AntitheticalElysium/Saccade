"""Exit only this disposable process if another computation claims the same GPU.
No scheduler, no waiting for a GPU to become free, and no control over other jobs.
"""

import os
import threading
import subprocess
import sys
import time

_thread = None


def others():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-compute-apps=pid,used_memory,name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=4,
    )
    found = []
    for line in rows.splitlines():
        if not line.strip():
            continue
        pid, mb, name = [x.strip() for x in line.split(",", 2)]
        if int(pid) == os.getpid():
            continue
        if (
            mb.isnumeric()
            and int(mb) <= 192
            and (name == "swaync" or name.startswith("/usr/share/code/code --type=gpu-process "))
        ):
            continue
        found.append(int(pid))
    return found


def start():
    global _thread
    if _thread is not None or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        return
    extra = others()
    if extra:
        raise RuntimeError(f"Card occupied by {extra}, not running")

    def inspect():
        while True:
            time.sleep(0.35)
            try:
                extra = others()
            except Exception as exc:
                if sys.is_finalizing():
                    return
                print("Card monitor failed", repr(exc), file=sys.stderr, flush=True)
                os._exit(94)
            if extra:
                print("Yielding card to", extra, file=sys.stderr, flush=True)
                os._exit(95)

    _thread = threading.Thread(target=inspect, daemon=True)
    _thread.start()
