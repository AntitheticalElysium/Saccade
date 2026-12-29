"""Start both identical pilots from zero on the same seed, without any imitation.
This special measurement uses the first 3,072 observations per stream, before
any teaching review. It writes no checkpoint and never opens one for training.
"""

import time, os
import timing, variants, torch
from base import DIR, WORLD
from unittest.mock import patch


class Scratch(timing.Trial):
    def __init__(self, args, tag, reference):
        assert "world" in variants.flags(tag) and not args.quality and not args.compare
        assert args.n < 100 and args.steps == 64 and args.eye_cost == "actual"
        self.args, self.mode, self.reference = args, tag, reference
        self.path = DIR / "run" / "do-not-load"
        assert not self.path.exists()
        args.ck = 0
        self.info = dict(
            view=tag,
            device_before=timing.thermal(),
            settings={k: v for k, v in os.environ.items() if k.startswith("QS_")},
            world=WORLD,
            seed=1,
            checkpoint="scratch",
            start_epoch=time.time(),
            options=vars(args),
            served=0,
            original_served=0,
            eye_mixture=0.0,
            experiment_hashes={f.name: timing.digest(f) for f in DIR.glob("*.py")},
            runtime=torch.__version__,
            device=torch.cuda.get_device_name(),
            peak_start_free_gib=torch.cuda.mem_get_info()[0] / 2**30,
        )
        import collections

        self.rows = []
        self.details = []
        self.samples = collections.defaultdict(list)
        self.keys = []

    def finish(self, *args):
        controller = args[-1]
        assert not controller.served_version
        return super().finish(*args)


if __name__ == "__main__":
    with patch.object(timing, "Trial", Scratch):
        timing.main()
