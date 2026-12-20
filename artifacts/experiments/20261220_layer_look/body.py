"""The tentative distribution predicts before seeing the crop. The final distributions use private updated observations."""

from judge import E, policies, paired, np, RUN, write, SEEDS, choices


def motor():
    d = np.load(RUN / "decisions.npz", mmap_mode="r")
    w = d["index"]
    n = len(w)
    q = policies(True)
    q = {
        k: v
        for k, v in q.items()
        if k in ("plain", "layer", "intent", "control", "wrong", "mean", "uniform", "published")
    }
    q.update(
        end_intent=choices("end_intent"),
        end_control=choices("end_control"),
        end_wrong=choices("end_intent", "wrong"),
        end_mean=choices("end_intent", "mean"),
        pool=choices("pool"),
    )
    act = E.act
    prior = d["prior"].astype(float)
    after = d["branch"].astype(float)
    fixed = d["fixed"].astype(float)
    recorded = d["recorded"].astype(float)
    for a in [prior, after, fixed, recorded]:
        np.testing.assert_allclose(a.sum(-1), 1, rtol=1e-5)
    first = np.load(RUN / f"intent{SEEDS[0]}.npz")
    np.testing.assert_allclose(prior[0], first["dev"], rtol=1.0e-5, atol=1.0e-6)

    # Integrate the body policy given each gaze. The prior and the factual gaze are controls.
    def integrate(a, p):
        return np.sum(a * p, axis=2)

    def score(x):
        if x.ndim == 3:
            x = x[:, :, None]
        ll = np.log(x.clip(min=1e-30))
        truth = ll[
            np.arange(len(x))[:, None, None],
            np.arange(n)[None, :, None],
            np.arange(x.shape[2])[None, None, :],
            act[None, :, None],
        ]
        pred = x.argmax(3)
        return dict(
            logp=truth,
            accuracy=(pred == act[None, :, None]).astype(float),
            return1=np.einsum("snta,na->snt", x, E.actual),
            modeflip=(pred != prior.argmax(-1)[:, :, None]).astype(float),
            kl=np.sum(x * (ll - np.log(prior[:, :, None].clip(min=1e-30))), 3),
            tv=0.5 * np.abs(x - prior[:, :, None]).sum(-1),
        )

    p0 = score(prior)
    pd = score(after)
    factual = score(recorded)
    fixedres = score(fixed)
    panels = {}

    def add(key, tag, mask):
        base = {k: integrate(pd[key], v) for k, v in q.items()}
        base.update(pre=p0[key][..., 0], record=factual[key][..., 0])
        base["fixed"] = integrate(fixedres[key], q["intent"])
        panels[tag] = base, mask

    add("logp", "imitation", E.ordinary & E.demo)
    add("logp", "imitation_enriched", E.demo)
    add("logp", "exogenous", E.ordinary & ~E.demo)
    add("accuracy", "accuracy", E.ordinary & E.demo)
    add("return1", "reward", E.ordinary)
    add("return1", "reward_demo", E.ordinary & E.demo)
    add("return1", "reward_enriched", E.ep >= 0)
    add("modeflip", "new_mode", E.ordinary)
    add("tv", "tv", E.ordinary)
    add("kl", "kl", E.ordinary)
    pairs = [
        ("intent", b)
        for b in [
            "pre",
            "control",
            "layer",
            "wrong",
            "mean",
            "uniform",
            "plain",
            "published",
            "record",
            "fixed",
        ]
    ]
    pairs += [(k, "pre") for k in ("uniform", "published", "record", "plain", "layer", "control")] + [
        ("published", "uniform"),
        ("layer", "plain"),
    ]
    pairs += [
        ("end_intent", v) for v in ["pre", "plain", "uniform", "end_control", "end_wrong", "end_mean"]
    ] + [("pool", "plain"), ("pool", "uniform"), ("plain", "uniform")]
    results = paired("body", panels, pairs)
    # Effects when changing the gaze is the ONLY intervention.
    looks = E.ordinary
    legal = E.ordinary & E.demo
    pfull = np.einsum("snwa,snw->sna", after, q["intent"])
    pcontrol = np.einsum("snwa,snw->sna", after, q["control"])
    change = 0.5 * np.abs(pfull - pcontrol).sum(-1)
    common = np.ptp(after.argmax(3), axis=2) > 0
    oracle = pd["return1"].max(-1) - pd["return1"].mean(-1)
    sharpness = 1 - (np.eye(17)[after.argmax(3)].mean(2) ** 2).sum(-1)
    wage = pd["logp"] - pd["logp"].mean(-1, keepdims=True)
    raw = E.joint - E.joint.mean(-1, keepdims=True)
    cc = (raw[None] * wage).sum(2) / (np.linalg.norm(raw, axis=1)[None] * np.linalg.norm(wage, axis=-1)).clip(
        min=1e-15
    )
    # No use of a one-step oracle in training.
    out = {}
    for name, x, m in [
        ("any_mode", common, looks),
        ("two_views", sharpness, looks),
        ("payoff_oracle_gain", oracle, looks),
        ("tv_intent_control", change, looks),
        ("pre_denial", 0.5 * np.abs(pfull - prior).sum(-1), looks),
        ("observed_similarity", cc, legal),
    ]:
        out[name] = dict(est=E.grouped(m, x.mean(0)[:, None])[0].tolist(), fits=x[:, m].mean(1).tolist())
    write("motor_influence", out)
    for name in [
        "intent_vs_pre",
        "intent_vs_control",
        "intent_vs_wrong",
        "intent_vs_uniform",
        "published_vs_uniform",
        "record_vs_pre",
    ]:
        print(
            name,
            [(k, np.round(results[name][k]["delta"], 6).tolist()) for k in ("imitation", "reward")],
            flush=True,
        )


if __name__ == "__main__":
    motor()
