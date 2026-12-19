"""Execute requested measurements sequentially, checking other GPU users at each boundary."""

import sys, gc, time
import pilot as P
import rollout as R
import native as N

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        t = time.monotonic()
        print("START", arg, flush=True)
        if arg in ["smoke", "sword", "real"]:
            P.run(arg)
        elif arg == "roll_smoke":
            R.run("start", True)
        elif arg.startswith("roll_"):
            R.run(arg[5:], False)
        elif arg.startswith("native_"):
            N.run(arg[7:])
        else:
            raise ValueError(arg)
        gc.collect()
        P.torch.cuda.empty_cache()
        print("DONE", arg, round(time.monotonic() - t, 2), flush=True)
