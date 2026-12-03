"""Is the Pac-Man corpus enough for AP1-P (PLAN.md "The corpus")? Per split: frames, passes at a budget, game states,
events, and the control the demo needs: in play, how often the stick changes, is released, reverses, and how long a
direction is held. Reads only the per-frame fields (no frames).

    PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261203_ap1_pacman.corpus
"""
import json
from pathlib import Path

import numpy as np

from saccade import data as D

HERE = Path(__file__).resolve().parent
STORE = "artifacts/pacman_v1"
GHOST, FRUIT = (200, 400, 800, 1600), (100, 300, 500, 700, 1000, 2000, 3000, 5000)


def main():
    split = D.load_split({"data": {"corpus": STORE, "monitor_fraction": 0.05}})
    out = {}
    for name, eps in split.items():
        a, r, st, lv, lives, game_len = [], [], [], [], [], []
        for ep in eps:
            f = D.episode_fields(ep)
            a.append(f["actions_taken"].numpy()), r.append(f["rewards"].numpy())
            st.append(f["game_state"].numpy()[:-1]), lv.append(f["level"].numpy()[:-1]), lives.append(f["lives"].numpy())
            game_len.append(ep.T + 1)
        play = [s == 0 for s in st]
        ap = np.concatenate([x[p] for x, p in zip(a, play)])
        # transitions inside play: stick changes, releases, reversals (up<->down, left<->right), hold lengths
        prev = np.concatenate([x[1:][p[1:] & p[:-1]] for x, p in zip(a, play)])
        before = np.concatenate([x[:-1][p[1:] & p[:-1]] for x, p in zip(a, play)])
        rev = ((before == 1) & (prev == 3)) | ((before == 3) & (prev == 1)) | ((before == 2) & (prev == 4)) | ((before == 4) & (prev == 2))
        holds = []
        for x, p in zip(a, play):
            x = np.where(p, x, -1)
            cut = np.flatnonzero(np.diff(x) != 0) + 1
            for seg in np.split(x, cut):
                if seg[0] >= 0:
                    holds.append(len(seg))
        rr = np.concatenate(r).astype(np.int64)
        rp = rr[rr > 0]
        cnt = lambda vals: int(np.isin(rp, vals).sum() + np.isin(rp - 10, vals).sum())
        deaths = sum(int(((s[1:] == 2) & (s[:-1] != 2)).sum()) for s in st)
        clears = sum(int(((s[1:] == 3) & (s[:-1] != 3)).sum()) for s in st)
        out[name] = {
            "games": len(eps), "frames": int(sum(game_len)), "play_frames": int(sum(p.sum() for p in play)),
            "game_length": {"median": float(np.median(game_len)), "max": int(max(game_len))},
            "state_shares": (np.bincount(np.concatenate(st), minlength=6) / sum(len(s) for s in st)).round(4).tolist(),
            "levels_seen": np.bincount(np.concatenate(lv)).tolist(),
            "events": {"dot_frames": int((rp % 50 == 10).sum()), "energizers": int(((rp % 100) == 50).sum()),
                       "ghosts": cnt(GHOST), "fruit": cnt(FRUIT), "deaths": deaths, "level_clears": clears,
                       "score_changes": int((rr != 0).sum()), "max_reward": int(rr.max())},
            "control_in_play": {"action_shares": (np.bincount(ap, minlength=5) / len(ap)).round(4).tolist(),
                                "stick_changes_per_frame": round(float((prev != before).mean()), 4),
                                "releases_per_1000": round(1000 * float(((prev == 0) & (before != 0)).mean()), 2),
                                "reversals_per_1000": round(1000 * float(rev.mean()), 2),
                                "hold_frames": {"median": float(np.median(holds)), "p90": float(np.percentile(holds, 90))}}}
    for b in (12_800_000, 25_600_000):
        out[f"passes_at_{b}"] = round(b / out["train"]["frames"], 1)
    (HERE / "run").mkdir(exist_ok=True)
    (HERE / "run/corpus.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
