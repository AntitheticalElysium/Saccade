"""The hand rule on the reader's own questions: the stored patch whose mean colour points most nearly the way the asked colour does (Codex, 20261223_memory_body_review/cue.py)."""
import numpy as np
import torch

import probe as P

rows = []
for g, j, z in P.load(P.TEST, "raw"):
    for t, o, seen in P.questions(z, np.random.default_rng([g, j, 9])):
        code, on = P.store(z, t)
        mean = ((code + 1) / 2).view(-1, 9, 3).mean(1)
        s = torch.nn.functional.normalize(z["colours"][o], dim=1) @ torch.nn.functional.normalize(mean, dim=1).T
        best, top = s.max(1)
        rows += [(seen[k], int(on[top[k]]) == v + 1, float(best[k])) for k, v in enumerate(o)]
seen, hit, best = np.array(rows, float).T
seen = seen == 1
print(f"the colour rule, same questions: its best patch is the object {100 * hit[seen].mean():.1f}% of the time")
for c in (0.99, 0.995, 0.999, 0.9995):
    said = best > c
    print(f"  answering only above {c}: found {100 * (hit * said)[seen].mean():.1f}%, wrong {100 * ((1 - hit) * said)[seen].mean():.1f}%, claims an object never seen {100 * said[~seen].mean():.1f}%")
z = np.load(P.OUT / "raw-0.npz")
r = z["rows"]
s, said = r[:, 4] == 1, r[:, 7] > z["threshold"]
print(f"the learned reader, recounted: threshold {float(z['threshold']):.2f}; says {int((s & said).sum())} of {int(s.sum())}, of them wrong {int((s & said & (r[:, 5] == 0)).sum())}; claims {int((~s & said).sum())} of {int((~s).sum())} never seen, in {len(np.unique(r[~s & said, 0]))} mazes")
q = s & ~said
print(f"  it stays silent on {int(q.sum())}: {int((q & (r[:, 9] == 0)).sum())} had no patch centre on the object; its best patch was right on {int((q & (r[:, 5] == 1)).sum())}")
