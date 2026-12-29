"""Match the original fixed monitor window-for-window on a CPU fixture.
Denoiser spatial reads use the literal PyTorch formula from the previous review.
No performance inference is made here.
"""

from base import M, TR, BASE, DIR, WORLD, torch, D
from unittest.mock import patch
from measurements import install_batch, reference_rekeys
import json, sys

sys.path.insert(0, str(DIR.parent / "20261226_memory_review"))
import maze_cpu as cpu

assert cpu.M is M


def literal(y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *new):
    # Repeated windows may point at the same source list. The earlier reference
    # assumed the camera's flat list, once each. Expand from the offsets.
    who = torch.arange(len(spans)).repeat_interleave(spans[:, 1])
    offset = torch.arange(len(who)) - (spans[:, 1].long().cumsum(0) - spans[:, 1])[who] + spans[who, 0]
    return cpu.reduce(
        y,
        count,
        fresh,
        none,
        lie,
        key,
        kin,
        val,
        src[offset],
        where,
        spans,
        pair if pair.ndim == 3 else pair[offset],
        quality,
        nt,
        length,
        *new,
    )


M.AS.Recall.apply = staticmethod(literal)


@torch.no_grad()
def check():
    torch.manual_seed(1)
    ck = torch.load(BASE / "ckpt_02.pt", weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    m = M.M0(cfg).requires_grad_(False)
    m.load_state_dict(ck["model"])
    m.denoiser.record_read.register_forward_pre_hook(lambda module, args: (args[0].float(),))
    results = []
    for o in cfg["data"]["corpora"][:1]:
        store = o["store"]
        eps = []
        for i, item in enumerate(D.shard(store, 0)):
            if len(item["actions_taken"]) >= 84:
                eps.append(D.Episode(store, 0, i, 84, item["episode_id"]))
                break
        assert len(eps)
        c = cfg.copy()
        c["data"] = {**c["data"], "corpora": [dict(store=store, share=1.0)]}
        arm = install_batch()
        seen = []
        old = M.shortcut_loss

        def capture(*args, **kw):
            z = old(*args, **kw)
            seen.append(z[:, -1].view(-1, 8))
            return z

        with patch.object(M, "shortcut_loss", capture):
            base = TR.monitor(m, c, eps, 12)
            a = torch.cat(seen)
            seen.clear()
            with patch.object(TR, "_read", arm), patch.object(M.PlaceStore, "rekey", reference_rekeys(M.PlaceStore.rekey)):
                fast = TR.monitor(m, c, eps, 12)
                b = torch.cat(seen)
        aa = base["corpora"][store]
        bb = fast["corpora"][store]
        mae = float((torch.tensor(aa["g1_by_level"]) - torch.tensor(bb["g1_by_level"])).abs().max())
        print(WORLD, len(a), mae)
        assert mae < 1e-5
        torch.testing.assert_close(a.sort(0).values, b.sort(0).values, rtol=1e-4, atol=2e-6)
        assert base["raw_token_statistics"] == fast["raw_token_statistics"]
        results.append(dict(raw=base, batched=fast, max_mean_error=mae))
    (DIR / ("monitor_" + WORLD + "_cpu.json")).write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    check()
