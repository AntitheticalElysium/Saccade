"""Distinguish boundary truncation from bf16 accumulation across temporal pieces."""

import check_local as t, torch, json
from base import MO, DIR, WORLD
from variants import replacement
from unittest.mock import patch
import torch.nn.functional as F
import contextlib
import tile


def replay_float(self, h, there, given, bulk, key, contents, asked=None):
    q = self.pose(h, there, given, bulk).float()
    y = F.scaled_dot_product_attention(q[:, None], key[:, None].float(), contents[:, None].float(), scale=1.0)[:, 0]
    return self.back(y.unflatten(1, (*h.shape[1:3], -1)).flatten(-2))


def test():
    t.dev = torch.device("cpu")
    torch.set_num_threads(1)
    torch.manual_seed(20261226)
    w, mo, f, cfg, c = t.load()
    t.stats(w)
    t.check_mamba(w, c)
    state = torch.random.get_rng_state()
    result = {}
    direct = replacement(MO.Take.forward, [("table.to(torch.bfloat16)[i]", "table.float()[i]")])
    for dtype in ["original", "q_float", "all_float"]:
        with contextlib.ExitStack() as stack:
            if dtype != "original":
                stack.enter_context(patch.object(MO.Ask, "forward", replay_float))
            if dtype == "all_float":
                stack.enter_context(patch.object(MO.Take, "forward", staticmethod(direct)))
            for n, k, e in (
                [(41, 41, 128), (41, 40, 128), (41, 13, 128), (41, 8, 128)]
                if dtype == "original"
                else [(41, 13, 128), (41, 8, 128)]
            ):
                torch.random.set_rng_state(state.clone())
                result[f"{dtype}_{n}_{k}"] = t.seam(w, mo, f, cfg, c, n, k, e)
    # Omitting a necessary frame is a positive control.
    with patch.object(MO.Ask, "forward", replay_float), patch.object(MO.Take, "forward", staticmethod(direct)):
        for halo in [0, 4, 7, 8, 12]:
            torch.random.set_rng_state(state.clone())
            fn = replacement(tile.onward, [("halo = sum(int(x.temporal) for x in motor.layers) * motor.window", f"halo={halo}")])
            with patch.object(tile, "onward", fn):
                result[f"halo{halo}"] = t.seam(w, mo, f, cfg, c, 41, 13, 128)
    (DIR / ("seams_" + WORLD + ".json")).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    test()
