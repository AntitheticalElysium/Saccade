"""Disentangle long absences and continuing in-view evidence for cue-guided gaze."""

from .orientation import (
    torch,
    np,
    world,
    load,
    feats,
    CELLS,
    COL,
    C,
    source,
    train,
    save,
    write,
    se,
    log,
    guard,
)


@torch.no_grad()
def run():
    guard()
    z = load("orient")
    m, _, _ = world("cpu")
    w = torch.eye(16)[..., None] * m.record.b
    lin = torch.cat([w.real.flatten(1), w.imag.flatten(1)], 1) @ m.belief.record_in[0].weight.T
    d = feats("dev", z, lin)
    arch = source("dev")
    t = arch["t"][z["row"]].numpy()
    age = t[:, None] - arch["new_time"][z["row"][:, None], COL].numpy()
    overlap = (C.WIN[:, :, None] == torch.tensor(CELLS)).any(1).float()
    cover = ((torch.tensor(z["matching"]).float() @ overlap.T) > 0).numpy()
    v = d["feature"]
    e = z["ep"]
    r = np.arange(len(e))
    long = z["old"]
    valid = d["address"].squeeze(-1).numpy()
    assert (valid[long]).all()
    target = z["matching"].argmax(1)
    gen = np.random.default_rng(88021)
    other = np.where(valid & ~z["matching"], gen.random(valid.shape), -1).argmax(1)
    # An unrelated frame with matching observation time. No extra survey of the model's answer.
    pool = {}
    for i in np.flatnonzero(valid.any(1)):
        pool.setdefault(t[i], []).append(i)
    alt = []
    same = []
    slot = []
    for i in r:
        group = pool.get(t[i], [])
        possible = [j for j in group if e[j] != e[i]]
        same.append(len(possible) > 0)
        j = gen.choice(possible) if possible else i
        alt.append(j)
        slot.append(gen.choice(np.flatnonzero(valid[j])) if valid[j].any() else 0)
    donor = v[alt, slot]
    rewired = np.broadcast_to(np.arange(len(CELLS)), long.shape).copy()
    for i in r:
        j = np.flatnonzero(long[i])
        if len(j) > 1:
            rewired[i, j] = np.roll(j, 1)
    pred = {}
    for key in [
        "full",
        "remove_long",
        "remove_live",
        "permute_long",
        "replace_target",
        "replace_other",
        "hide_target",
        "hide_other",
    ]:
        x = v.clone()
        if key == "remove_long":
            x[long] = 0
        if key == "remove_live":
            x[valid & ~long] = 0
        if key == "permute_long":
            x = x[r[:, None], rewired]
        if key.startswith("replace") or key.startswith("hide"):
            x[r, target if key.endswith("target") else other] = donor if key.startswith("replace") else 0.0
        pred[key] = []
        for s in (611, 612):
            model = train("all", s, None, None)
            rng = torch.Generator().manual_seed(731089)
            q = torch.cat(
                [model({**d, "feature": x}, g, rng, 0.875) for g in torch.arange(len(e)).split(256)]
            )
            aim = (q.softmax(1) @ overlap.T).argmax(1)
            pred[key].append(aim.numpy())
        pred[key] = np.stack(pred[key])
    np.testing.assert_array_equal(pred["full"], z["all_0.875_full"])
    ans = {k: cover[r, x].mean(0) for k, x in pred.items()}
    single = (z["matching"].sum(1) == 1) & (z["ret"] == 1)
    local = single & long[r, target] & (valid & ~z["matching"]).any(1) & np.array(same)
    groups = dict(
        ordinary=z["ret"] == 0,
        returns=z["ret"] == 1,
        unique=single,
        local=local,
        over64=local & (age[r, target] > 64),
    )
    save("remove", ep=e, **pred, **groups)
    out = {}
    for label, mask in groups.items():
        names = ["remove_long", "remove_live", "permute_long"]
        if label in ("local", "over64"):
            names += ["replace_target", "replace_other", "hide_target", "hide_other"]
        response = {k: se(e, ans["full"], mask, ans[k]) for k in names}
        if "replace_target" in response:
            for mth in ["replace", "hide"]:
                response[mth + "_specific"] = se(e, ans[mth + "_other"], mask, ans[mth + "_target"])
        out[label] = response
        log(label, response.get("replace_specific", response["remove_long"]))
    write("remove", out)


if __name__ == "__main__":
    run()
