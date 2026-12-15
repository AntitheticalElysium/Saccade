import torch
import numpy as np
import sys
from saccade.eval import s1 as S, ap1 as A
from saccade import model as M

ck = torch.load(sys.argv[1], mmap=True, weights_only=False, map_location="cpu")
cfg = ck["cfg"]
torch.cuda.set_per_process_memory_fraction(0.63)
model = M.M0(cfg).to(S.DEV).eval()
model.load_state_dict(ck["model"])
e = A.Evaluation(ck, "/tmp/test.json", True, S.DEV)
L = S.first_episodes(dict(np.load(S.LABELS / "s0_dev_labels.npz")), int(sys.argv[2]))
tape = e.acquire(model, L, 71747)
print("acquired", len(tape), tape[0][:4], torch.cuda.max_memory_allocated() / 2**30, flush=True)
enc = S.encode(model, L, cfg, ap1=tape)
print("encoded", len(enc), torch.cuda.max_memory_allocated() / 2**30, A.eye_report(enc, None)["death"])
if len(sys.argv) > 3:
    e.eye = e.rollout(model)
    g = np.random.default_rng(0)
    from saccade.eval.ap1_replay import replay

    lens = L["ep_T"]
    ep = g.choice(len(enc), int(sys.argv[3]), p=lens / lens.sum())
    ts = np.array([g.integers(1, len(enc[j]["p"])) for j in ep])
    gen, side, forks = replay(e, model, enc, L, ep, ts)
    print("row coverage", len(forks[0]), gen["p"].shape, "peak", torch.cuda.max_memory_allocated() / 2**30)
    from pathlib import Path

    torch.save(
        dict(gen=gen, side=side, forks=forks, ep=ep, ts=ts, enc=enc), Path(__file__).parent / "run/pilot.pt"
    )
