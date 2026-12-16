"""Compact paired measurements for independent verification without the local archive."""

from .core import ROOT, np, restore, read, log
from .dataset import branch, arr


def pack():
    out = {}
    for tag in ["old", "5", "7", "p", "q"]:
        x = branch("dev", tag)
        use = x["rows"][:, 2].numpy() == 0
        e = x["rows"][use, 0].numpy()
        values = x["total"][use].numpy()
        ref = "old" if tag in ("old", "5", "7") else "p"
        out[tag + "_e"] = e
        out[tag + "_pay"] = values
        for role, name in [
            ("visible", read("selection_" + ref)["visible"]),
            ("memory", "store:forecast_detach"),
        ]:
            d = restore(f"pred_{ref}_{tag}_{name}")
            for part in ["full", "empty", "screen", "wrong", "swap"]:
                if part in d:
                    out[tag + "_" + role + "_" + part] = d[part][:, use].argmax(2).astype("i1")
        if tag in ("old", "5", "7"):
            x = restore(f"pred_old_{tag}_sight:forecast_detach")
            out[tag + "_matched_sight"] = x["full"][:, use].argmax(2).astype("i1")
        ctrl = restore("omitted_" + tag)
        for name in ("screen", "empty", "swap", "blank"):
            out[tag + "_nat_control_" + name] = ctrl[name].astype("i1")
        # Frozen fit exploiting only the dataset's single action trajectory.
        d = restore("nat_" + tag)
        np.testing.assert_array_equal(d["ep"], e)
        np.testing.assert_allclose(d["y"], values, rtol=1.0e-6)
        for k in ("sight", "store", "store:forecast_detach", "sight:forecast_detach"):
            if k in d:
                out[tag + "_nat_" + k] = d[k].argmax(2).astype("i1")
    for tag in ("q", "autoregressive", "scramble"):
        z = restore("seq_" + tag)
        np.testing.assert_array_equal(z["ep"], out["q_e"])
        for k in ("sight", "store"):
            out["seq_" + tag + "_" + k] = z[k].argmax(2).astype("i1")
        out["seq_" + tag + "_pay"] = z["pay"]
        if tag != "q":
            f = restore("crossed_" + tag)
            for key, value in f.items():
                out["seq_" + tag + "_natural_" + key] = value.argmax(2).astype("i1")
    for tag in ["train", "valid", "dev"]:
        out["split_" + tag] = np.unique(arr(tag, "actor", "ep"))
    assert not set(out["split_valid"]) & set(out["split_train"])
    # One delivered example includes all intervention choices and all draws, with no hidden states.
    z = restore("drawing")
    out.update(
        {
            k: z[k]
            for k in (
                "changed",
                "rows",
                "eligible",
                "y",
                "stable",
                "clear",
                "native_draw",
                "latest_draw",
                "snapshot_draw",
                "first_draw",
                "empty_draw",
            )
        }
    )
    out["recaller_draw"] = z["latest_draw"].copy()
    out["lineage"] = restore("donor_lineage")["records"]
    out["rolling_draw"] = restore("rolling")["actual"]
    from .core import RUN

    for f in sorted(RUN.glob("tw_????.npz")):
        x = np.load(f)
        np.testing.assert_array_equal(x["native_draw"], out["native_draw"][x["idx"]])
        out["recaller_draw"][x["idx"]] = x["learned_draw"]
    general = restore("general")
    broad = restore("broad")
    np.testing.assert_array_equal(general["rows"], broad["rows"])
    assert not set(z["rows"][:, 0]) & set(general["rows"][:, 0])
    for k in ["rows", "clear", "archive_after_seen_change", "archive", "y"]:
        out["gen_" + k] = general[k].astype("i4") if k in ("rows", "y") else general[k]
    for k in ["learned_draw", "native_draw"]:
        out["gen_" + k] = broad[k].astype("i2")
    f = restore("gpu_rewards")
    k = f["table"][:, -1] < 0
    out["real_rows"] = f["table"][k]
    out["real_pred"] = f["pred"][k, :, 0]
    q = restore("gpu_bind_meta")
    t = restore("gpu_bind_store:forecast_detach")
    out["edited"] = q["edits"]
    out["reward"] = q["actual"]
    out["hypothetical"] = q["same"]
    out["edits"] = t["full"].argmax(3).astype("i1")
    out["exposed"] = q["specific"]
    out["predicted"] = t["full"].mean(0)
    o = restore("live")
    out["reset"] = o["ep"]
    for role in ("memory", "reference", "matched", "wrong", "empty"):
        for k in ("reward", "death", "act"):
            out[role + "_" + k] = o[role + "_" + k]
        out[role + "_achievement_count"] = o[role + "_achievements"]
    for part in ("full", "initial", "repeat"):
        x = restore("decision_" + part)
        for k, v in x.items():
            if k == "ep" or k.endswith("_total") or k.endswith("_moves"):
                out[part + "_" + k] = v
    for k, v in restore("use").items():
        out["use_" + k] = v
    path = ROOT / "paired.npz"
    np.savez_compressed(path, **out)
    log(path.stat().st_size)


if __name__ == "__main__":
    pack()
