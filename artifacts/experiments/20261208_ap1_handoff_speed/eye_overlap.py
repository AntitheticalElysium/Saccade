"""CPU overlap of pure versus mixed acquisition on the published 80% Craftax trace."""
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "20261208_craftax_eye_only/run/train"
TRACE = np.dtype([("episode", "<i8"), ("time", "<i4"), ("window", "u1"), ("probability", "<f4")])


def window_weights(lanes, ratios, horizon):
    weights = []
    contributing = set()
    for lane, stream in enumerate(lanes):
        episode = stream["episode"]
        cuts = np.r_[0, np.flatnonzero(np.diff(episode)) + 1, len(episode)]
        for left, right in zip(cuts[:-1], cuts[1:], strict=True):
            assert (np.diff(stream["time"][left:right]) == 1).all()
            stop = left + (right - left) // horizon * horizon
            if stop > left:
                weights.extend(ratios[lane,left:stop].reshape(-1,horizon).prod(1))
                contributing.add(int(episode[left]))
    x = np.array(weights)
    return dict(blocks=len(x), game_instances=len(contributing), mean=float(x.mean()),
                relative_ess=float(x.mean()**2 / np.mean(x**2)),
                p99=float(np.quantile(x,.99)), maximum=float(x.max()), zero=float(np.mean(x == 0)))


def main():
    logs = [json.loads(row) for row in (SOURCE / "predictive_gaze.jsonl").read_text().splitlines()]
    assert len(logs) == 5000 and all(row["chunk_frames"] == 1024 for row in logs)
    assert all(row["learned_fraction"] == .8 and row["served_version"] == 1088 for row in logs[-500:])
    trace = np.memmap(SOURCE/"predictive_gaze.bin", dtype=TRACE, mode="r").reshape(len(logs),16,64)
    lanes = trace[-500:].transpose(1,0,2).reshape(16,-1)
    valid = lanes["time"] > 0
    mixed = lanes["probability"].astype(np.float64)
    raw_pure = (mixed - .2/49) / .8
    assert raw_pure.min() > -1e-8 and raw_pure.max() <= 1
    pure = raw_pure.clip(min=0)
    # The eye uses uniform acquisition at an episode reset even at full exposure.
    ratios = np.where(valid, pure / mixed, 1.)
    m, p, w = mixed[valid], pure[valid], ratios[valid]
    log_valid = p > 0
    summary = {}
    actions = lanes["window"][valid]
    for name, weights in (("mix",None), ("pure",w)):
        hist = np.bincount(actions,weights=weights,minlength=49)
        hist = hist/hist.sum()
        summary[name] = dict(marginal_max=float(hist.max()),modal=int(hist.argmax()),
                             marginal_entropy=float(-(hist*np.log(hist)).sum()))
    summary.update(behavior_entropy=float(-np.log(m).mean()),
                   pure_entropy_same_histories=float(-(w[log_valid]*np.log(p[log_valid])).sum()/len(w)),
                   single_step_total_variation_estimate=float(.5*np.abs(w-1).mean()),
                   pure_to_mix_same_history_KL=float((w[log_valid]*np.log(w[log_valid])).sum()/len(w)))
    same_episode = lanes["episode"][:,1:] == lanes["episode"][:,:-1]
    previous = lanes["window"][:,:-1][same_episode].astype(int)
    now = lanes["window"][:,1:][same_episode].astype(int)
    cheb = np.maximum(abs(previous//7 - now//7), abs(previous%7 - now%7))
    for name, weight in (("mix",None), ("pure",ratios[:,1:][same_episode])):
        summary[name].update(same_history_repeat=float(np.average(now==previous, weights=weight)),
                             same_history_step_cells=float(np.average(cheb, weights=weight)))

    results = dict(source=str((SOURCE/"predictive_gaze.bin").relative_to(HERE.parents[2])),
                   phase="final 500 chunks, served 4500 snapshot, 80% mixture",
                   total_frames=lanes.size, noninitial_frames=int(valid.sum()), episode_resets=int((~valid).sum()),
                   tiny_negative_rounded_pure=int((raw_pure<0).sum()), summary=summary,
                   blocks={h:window_weights(lanes,ratios,h) for h in (1,4,8,16,24,32,64)})
    (HERE/"run/acquisition_overlap_20261210.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
