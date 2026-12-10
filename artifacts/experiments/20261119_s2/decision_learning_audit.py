"""Audit archived return signs and expert labels for Saccade's policy design."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
LABELS = HERE.parents[1] / "eda/s0/s0_train_labels.npz"
RETURNS = importlib.import_module("artifacts.experiments.20261119_s2.first_action_returns")


def sign(gap):
    return np.where(np.abs(gap) <= RETURNS.EPS, 0, np.sign(gap))


def return_signs(rng):
    with np.load(HERE / "bank_competent.npz") as bank:
        first = np.flatnonzero(bank["kind"] == 1)
        second = first + 1
        np.testing.assert_array_equal(bank["rows"][first], bank["rows"][second])
        np.testing.assert_array_equal(bank["plans"][first, 1:], bank["plans"][second, 1:])
        assert (bank["kind"][second] == 2).all()
        assert (bank["plans"][first, 0] == 5).all() and (bank["plans"][second, 0] == 0).all()
        episode = bank["rows"][first, 0]
    with np.load(HERE / "model_competent.npz") as model, np.load(HERE / "oracle_competent.npz") as oracle:
        dream = RETURNS.returns(model["m_reward"], model["m_done"])
        actual = RETURNS.returns(oracle["lab_reward"], oracle["lab_done"])
        assert dream.shape[1] == 8 and actual.shape[1] == 16
    oracle_gap = [actual[first, split].mean(1) - actual[second, split].mean(1)
                  for split in (slice(0, 8), slice(8, 16))]
    a, b = (sign(x) for x in oracle_gap)
    out = {}
    for h in (1, 4, 15):
        at = h - 1
        use = (a[:, at] == b[:, at]) & (a[:, at] != 0)
        ref = b[use, at]
        x, y = dream[first[use], :, at], dream[second[use], :, at]
        single = sign(x[:, :, None] - y[:, None, :]) * ref[:, None, None]
        mean = sign(x.mean(1) - y.mean(1)) * ref
        out[str(h)] = {
            "consensus_starts": int(use.sum()),
            "episodes": int(len(np.unique(episode[use]))),
            "consensus_prefers_noop": int((ref < 0).sum()),
            "single_comparison": {name: RETURNS.paired_interval((single == relation).mean((1, 2)), episode[use], rng)
                                  for name, relation in (("agrees", 1), ("opposes", -1), ("tie", 0))},
            "mean_of_eight": {name: float((mean == relation).mean())
                              for name, relation in (("agrees", 1), ("opposes", -1), ("tie", 0))},
        }
    return {"pairs": len(first), "by_horizon": out}


def demonstration_support():
    with np.load(LABELS) as labels:
        lengths = labels["ep_T"]
        epsilon = labels["ep_eps"]
        expert = ~labels["t_exogenous"]
    offsets = np.r_[0, np.cumsum(lengths)]
    counts = {}
    for i, eps in enumerate(epsilon):
        flags = expert[offsets[i]:offsets[i + 1]]
        record = counts.setdefault(f"{eps:.2f}", np.zeros(6, dtype=np.int64))
        record[:2] += (len(flags), flags.sum())
        if len(flags) < 8:
            continue
        windows = sliding_window_view(flags, 8)
        windows = windows[windows[:, 0]]
        record[2:] += (len(windows), windows.all(1).sum(), windows[:, 1:].sum(), windows[:, 1:].size)
    keys = ("transitions", "expert_transitions", "full_windows_with_expert_start", "all_eight_expert",
            "expert_future_labels", "future_labels")
    out = {name: dict(zip(keys, map(int, vals))) for name, vals in counts.items()}
    out["all"] = dict(zip(keys, map(int, sum(counts.values()))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    data = {"return_signs": return_signs(np.random.default_rng(20261123)),
            "demonstration_support": demonstration_support()}
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
