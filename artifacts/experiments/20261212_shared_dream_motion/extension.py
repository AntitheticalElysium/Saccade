import json

from .common import OUT
from .screen_stats import counts


def main():
    from .output_screen import main as complete_output_screen

    for seed in (73034, 94673):
        for w in ("ridge", "mub_min"):
            complete_output_screen(w, seed)
    rows = {}
    for k in ("none", "innovation", "stationary", "rigid", "global", "remap", "identity", "centered", "visual"):
        inputs = [counts(p) for p in sorted(OUT.glob("screen_*_" + k + ".npz"))]
        if len(inputs) != 4:
            raise ValueError((k, len(inputs)))
        rows[k] = {
            key: sum(v[key][0] for v in inputs) / sum(v[key][1] for v in inputs)
            for key in inputs[0]
            if key != "factual_mse"
        }
        rows[k]["factual_mse"] = sum(v["factual_mse"] for v in inputs) / 4
    native = rows["none"]
    valid = [
        k
        for k in ("global", "remap", "innovation", "centered", "visual")
        if all(rows[k]["factual_" + v] >= native["factual_" + v] - 0.03 for v in ("move", "stay"))
    ]
    cs = lambda k: min(rows[k]["alternate_" + v] for v in ("move", "stay"))
    eligible = [k for k in valid if cs(k) > 0.5]
    # If the more causal route fails a factual guard, still run its dream diagnostic
    # to identify the trade-off, and withhold promotion.
    choice = (
        min(eligible, key=lambda k: rows[k]["factual_mse"])
        if eligible
        else max(["global", "remap", "innovation", "centered", "visual"], key=cs)
    )
    old = json.loads((OUT / "selected.json").read_text())
    (OUT / "initial_selection.json").write_text(json.dumps(old, indent=2) + "\n")
    (OUT / "selected.json").write_text(
        json.dumps(
            dict(
                candidate=choice,
                qualifying=eligible,
                factual_guard=valid,
                criterion={k: cs(k) for k in ("global", "remap", "innovation", "centered", "visual")},
                screen=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(choice, eligible, flush=True)


if __name__ == "__main__":
    main()
