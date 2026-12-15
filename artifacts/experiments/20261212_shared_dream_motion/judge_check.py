"""Check branch-relative evidence against an independent chronological factual-cell lookup."""

import json

import numpy as np

from saccade import data as D
from saccade import train as T

from .common import ORIG, OUT, P
from .rollouts import Archive


def main():
    out = {}
    for panel in ("ordinary", "load", "replicate"):
        plan = json.load(open(ORIG / "panels.json"))["panels"][panel]
        split = plan["split"]
        items = plan["items"][:32] if panel == "ordinary" else plan["items"]
        items = sorted(items, key=lambda i: i["length"])
        cfg = T.load_cfg()
        eps = {e.key: e for e in D.load_split(cfg)[split]}
        pos, terrain, lookup = P.raw_labels(split)
        ob = total = stable = 0
        rows = []
        for left in range(0, len(items), 4):
            group = items[left : left + 4]
            warm = 128 if panel == "ordinary" else min(i["length"] for i in group) - 32
            for row in group:
                ep = eps[row["key"]]
                o = lookup[ep.shard, ep.slot]
                p = pos[o : o + warm + 32].astype(int)
                view = terrain[o : o + warm + 32]
                bank = Archive(p[:warm], view[:warm])
                facts = P.facts(p, view)
                n = 0
                for t in range(warm, warm + 32):
                    target, sel = bank.score_at(p[t], t)
                    expected = facts["archive"][t] & (target >= 0)
                    assert np.array_equal(sel, expected)
                    n += int(sel.sum())
                    ob += int(sel.sum())
                    total += len(sel)
                    stable += int(((target == view[t]) & sel).sum())
                rows.append(n)
        out[panel] = dict(
            rows=rows, roots=len(rows), sum=ob, eligible_frac=ob / total, agrees_with_factual=stable / max(ob, 1)
        )
    (OUT / "judge_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
