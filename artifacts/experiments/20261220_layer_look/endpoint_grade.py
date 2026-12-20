from judge import policies, choices, E, np, write, paired

if __name__ == "__main__":
    p = policies(False)
    p.update(
        end_intent=choices("end_intent"),
        end_control=choices("end_control"),
        denied=choices("end_intent", "off"),
        mean=choices("end_intent", "mean"),
        wrong=choices("end_intent", "wrong"),
    )
    measures = {}
    for k in [
        "visual",
        "joint",
        "changed",
        "death",
        "continued",
        "reward",
        "zombie",
        "skeleton",
        "expert",
        "judge",
        "pay",
    ]:
        v, use = E.metrics[k]
        measures[k] = {n: np.einsum("snw,nw->sn", q, v) for n, q in p.items()}, use
    pairs = [("end_intent", k) for k in ["plain", "end_control", "wrong", "mean", "denied"]]
    score = paired("forward", measures, pairs)
    shift = {}
    for a, b in pairs:
        v = score[a + "_vs_" + b]
        shift[b] = (0.5 * np.abs(p[a][:, E.ordinary] - p[b][:, E.ordinary]).sum(-1).mean(1)).tolist()
        print(b, shift[b], [v[k]["delta"][0] for k in ["visual", "joint", "changed", "death", "pay"]])
    write("end_shift", shift)
