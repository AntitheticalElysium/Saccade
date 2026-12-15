"""Audit first-action choices on the saved S2b DO/NOOP forks, on CPU.

Both plans share their 15 logged random continuation actions. An independent
simulator half (A) supplies a finite-draw comparator. All choices are scored
on the other simulator half (B). No policy or value head is trained here.
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MATERIALS = {5: "tree", 4: "stone", 8: "coal", 9: "iron", 10: "diamond", 3: "water"}
HORIZONS = (1, 4, 8, 16)
GAMMA = .997  # Saccade's declared P3 discount
EPS = 1e-7


def returns(reward, done):
    assert reward.shape == done.shape
    reward = reward.astype(np.float64)
    # Keep the outcome of the step on which the agent terminates.
    alive_before = np.concatenate((np.ones_like(done[..., :1]), ~np.maximum.accumulate(done[..., :-1], axis=-1)), axis=-1)
    discounted = reward * alive_before * GAMMA ** np.arange(reward.shape[-1])
    return discounted.cumsum(-1)


def probability_do(advantage):
    """Use an even tie break, without spending another random draw."""
    return np.where(advantage > EPS, 1., np.where(advantage < -EPS, 0., .5))


def paired_interval(effect, episode, rng):
    unique, inv = np.unique(episode, return_inverse=True)
    draw = rng.integers(len(unique), size=(5000, len(unique)))
    group = np.bincount(inv, weights=effect)
    counts = np.bincount(inv)
    vals = group[draw].sum(1) / counts[draw].sum(1)
    return {"mean": float(effect.mean()), "ci95": np.quantile(vals, [.025, .975]).tolist()}


def read_cohort(model_adv, oracle_a, oracle_b, ep, rng):
    m, a, b = [probability_do(x) for x in (model_adv, oracle_a, oracle_b)]
    consensus = (a == b) & (a != .5)
    selected = m * oracle_b
    return {"pairs": len(model_adv), "episodes": int(len(np.unique(ep))),
            "model_do_probability": float(m.mean()), "half_b_do_probability": float(b.mean()),
            "model_tie_fraction": float((m == .5).mean()),
            "model_return_advantage_mean": float(model_adv.mean()),
            "simulator_return_advantage_mean": float(oracle_b.mean()),
            "oracle_consensus_ordered_pairs": int(consensus.sum()),
            "always_do_agreement_on_oracle_consensus": float(a[consensus].mean()) if consensus.any() else None,
            "model_agreement_on_oracle_consensus": float(np.where(a[consensus] == 1, m[consensus], 1 - m[consensus]).mean())
            if consensus.any() else None,
            "model_gain_vs_noop": paired_interval(selected, ep, rng),
            "model_gain_vs_always_do": paired_interval(selected - oracle_b, ep, rng),
            "model_ties_do_gain_vs_always_do": paired_interval(-np.where(m == 0, oracle_b, 0.), ep, rng),
            "oracle_a_gain_vs_always_do": paired_interval((a - 1) * oracle_b, ep, rng),
            "model_gain_vs_oracle_a": paired_interval((m - a) * oracle_b, ep, rng)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(HERE / "bank_competent.npz") as b:
        rows, kind, pair, material, plans = (b[k] for k in ("rows", "kind", "pair", "material", "plans"))
    do = np.flatnonzero(kind == 1)
    no = do + 1
    np.testing.assert_array_equal(rows[do], rows[no])
    np.testing.assert_array_equal(pair[do], pair[no])
    np.testing.assert_array_equal(material[do], material[no])
    np.testing.assert_array_equal(plans[do, 1:], plans[no, 1:])
    assert (kind[no] == 2).all() and (plans[do, 0] == 5).all() and (plans[no, 0] == 0).all()
    assert len(do) == len(np.unique(pair[do])) == 764
    with np.load(HERE / "model_competent.npz") as model, np.load(HERE / "oracle_competent.npz") as oracle:
        assert len(rows) == len(model["m_reward"]) == len(oracle["lab_reward"])
        np.testing.assert_array_equal(model["m_pos"][:, 0, 0], oracle["lab_pos"][:, 0, 0])
        mf = returns(model["m_reward"], model["m_done"]).mean(1)
        oracle_rewards = returns(oracle["lab_reward"], oracle["lab_done"])
        assert oracle_rewards.shape[1] == 16
        first, second = (v.mean(1) for v in np.split(oracle_rewards, 2, axis=1))
    delta = [x[do] - x[no] for x in (mf, first, second)]
    rng = np.random.default_rng(221109)
    result = {"gamma": GAMMA, "pairs": len(do), "choice_diagnostics": {}}
    group = {"all": np.ones(len(do), dtype=bool), "except_diamond": material[do] != 10,
             **{v: material[do] == k for k, v in MATERIALS.items()}}
    for h in HORIZONS:
        result["choice_diagnostics"][str(h)] = {
            name: read_cohort(*(d[s, h - 1] for d in delta), rows[do[s], 0], rng) for name, s in group.items()
        }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v["all"] for k, v in result["choice_diagnostics"].items()}, indent=2))


if __name__ == "__main__":
    main()
