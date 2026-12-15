"""Episode-paired uncertainty for camera control, branch-relative memory and factual costs."""

import json
from pathlib import Path

import numpy as np

from .common import CAM, OUT


def estimate(a, b, n, eps, relative=False):
    eps, ids = np.unique(eps, return_inverse=True)
    E = len(eps)
    A, B, N = [np.bincount(ids, weights=y, minlength=E) for y in (a, b, n)]
    if N.sum() == 0 or (relative and B.sum() == 0):
        return None
    boot = np.random.default_rng(41644).integers(E, size=(4500, E))
    aa, bb, nn = [x[boot].sum(1) for x in (A, B, N)]
    den = bb if relative else nn
    good = den > 0
    res = 100 * (aa[good] - bb[good]) / den[good]
    return dict(
        a=float(A.sum() / N.sum()),
        b=float(B.sum() / N.sum()),
        delta=float(100 * (A.sum() - B.sum()) / (B.sum() if relative else N.sum())),
        ci=np.quantile(res, [0.025, 0.975]).tolist(),
        episodes=int((N > 0).sum()),
        count=int(N.sum()),
    )


def analyse(path):
    with np.load(path) as z:
        r = dict(z)
    _, seed, panel, cand, other, *remaining = path.stem.split("_")
    if cand == "identity" or cand in (
        "remap",
        "global",
        "innovation",
        "stationary",
        "rigid",
        "centered",
        "visual",
    ):
        pass
    else:
        raise ValueError(path)
    arms = [key[: -len("_camera_t")] for key in r if key.endswith("_camera_t")]
    ep = r["episode"]
    ok = np.ones(len(ep))
    out = {}
    saw = r["step"]
    matching = (saw == r["actual_step"]).all(1)
    valid_raw = np.array([np.all(np.isfinite(r[k])) for k in r if r[k].dtype.kind == "f"])
    assert valid_raw.all()

    def metrics(arm):
        conf = r[arm + "_conf"]
        correct = (CAM.DELTA[r[arm + "_camera_t"]] == saw).all(-1)
        terrain = (CAM.DELTA[r[arm + "_camera_c"]] == saw).all(-1)
        support = r["archive"]
        new = r["new"]
        mobs = r["mobs"]
        changed = r["changed"]
        return dict(
            fine_rgb=(r[arm + "_fine_rgb"] * r["pose_match"], r["pose_match"], True),
            vanished_rgb=(r[arm + "_vanished_rgb"] * r["pose_match"], r["vanished"] * r["pose_match"], True),
            appeared_rgb=(r[arm + "_appeared_rgb"] * r["pose_match"], r["appeared"] * r["pose_match"], True),
            camera=(correct, ok, False),
            both_readers_correct=((correct & terrain), ok, False),
            confident_correct=((correct & conf), ok, False),
            coverage=(conf, ok, False),
            known_terrain=(r[arm + "_correct_known"], support, False),
            reference_reader=(r[arm + "_reference_correct_known"], support, False),
            recorded_terrain=(r[arm + "_actual_correct"] * r["pose_match"], 63 * r["pose_match"], False),
            pixel=(r[arm + "_rgb"] * r["pose_match"], r["pose_match"], True),
            onpath_pixels=(r[arm + "_rgb"] * r["trajectory_match"], r["trajectory_match"], True),
            archive_pixel=(r[arm + "_archive_rgb"] * r["pose_match"], support * r["pose_match"], True),
            entity_pixel=(r[arm + "_mob_rgb"] * r["pose_match"], mobs * r["pose_match"], True),
            novel_pixel=(r[arm + "_new_rgb"] * r["pose_match"], new * r["pose_match"], True),
            changed_correct=(r[arm + "_fresh_change_correct"] * r["pose_match"], changed * r["pose_match"], False),
            reward_nll=(r[arm + "_reward_nll"] * r["trajectory_match"], r["trajectory_match"], True),
        )

    data = {k: metrics(k) for k in arms}
    categories = {
        "all": np.ones(len(ep), bool),
        "moved": saw.any(1),
        "stayed": ~saw.any(1),
        "different_from_record": ~matching,
        "late": r["h"] > 16,
        "over256": r["load"] > 256,
        "at_most256": r["load"] <= 256,
        "off_original_pose": ~r["pose_match"],
        "on_original_pose": r["pose_match"],
        "ridge_source": r["driver"] == "ridge",
        "compact_source": r["driver"] == "mub_min",
    }
    pairs = [("mub_min_" + k, "ridge_" + k) for k in (cand, other)]
    pairs += [(w + "_" + cand, w + "_" + other) for w in ("ridge", "mub_min")]
    for companion in ("innovation", "centered", "visual"):
        if companion != cand and "ridge_" + companion in arms:
            pairs += [("mub_min_" + companion, "ridge_" + companion)]
            for w in ("ridge", "mub_min"):
                pairs += [(w + "_" + cand, w + "_" + companion), (w + "_" + companion, w + "_" + other)]
    if cand != "global" and "ridge_global" in arms:
        pairs += [("mub_min_global", "ridge_global")]
        for w in ("ridge", "mub_min"):
            pairs += [(w + "_" + cand, w + "_global"), (w + "_global", w + "_" + other)]
    if "ridge_rigid" in arms:
        pairs += [
            ("ridge_" + cand, "ridge_rigid"),
            ("ridge_" + cand, "ridge_stationary"),
            ("ridge_rigid", "ridge_" + other),
        ]
    if "ridge_cleared" in arms:
        pairs += [(w + "_" + cand, w + "_cleared") for w in ("ridge", "mub_min")]
    for policy in ("sample", "native_sample", "record", "engine"):
        use = (r["policy"] == policy) & r["judge_valid"]
        for category, filter_ in categories.items():
            mask = use & filter_
            if not mask.any():
                continue
            for a, b in pairs:
                common = mask & r[a + "_evaluated"] & r[b + "_evaluated"]
                if not common.any():
                    continue
                res = {}
                for measure, (va, n, rel) in data[a].items():
                    if category not in ("all", "late") and measure not in (
                        "camera",
                        "confident_correct",
                        "known_terrain",
                        "pixel",
                    ):
                        continue
                    vb, nb, _ = data[b][measure]
                    assert np.array_equal(nb, n)
                    res[measure] = estimate(
                        va[common].astype(float),
                        vb[common].astype(float),
                        n[common].astype(float),
                        ep[common],
                        rel,
                    )
                out[f"{policy}/{category}/{a}-vs-{b}"] = res
            if category in ("all", "ridge_source", "compact_source"):
                out_inter = {}
                for metric in (
                    "known_terrain",
                    "camera",
                    "confident_correct",
                    "pixel",
                    "archive_pixel",
                    "entity_pixel",
                ):
                    x, n, rel = data["mub_min_" + cand][metric]
                    rc = data["ridge_" + cand][metric][0]
                    xm = data["mub_min_" + other][metric][0]
                    rr = data["ridge_" + other][metric][0]
                    difference = (x.astype(float) - rc.astype(float)) - (xm.astype(float) - rr.astype(float))
                    base = rr.astype(float) if rel else np.zeros(len(rr))
                    out_inter[metric] = estimate((base + difference)[mask], base[mask], n[mask], ep[mask], rel)
                out[f"{policy}/{category}/interaction"] = out_inter
            if category == "all":
                idx = mask & (r["h"] == 32)
                out[policy + "/tape"] = dict(
                    steps=int(mask.sum()),
                    root_draws=int(idx.sum()),
                    poses_match_at_32=float(r["pose_match"][idx].mean()),
                    full_path_matches=float(r["trajectory_match"][idx].mean()),
                    steps_different=int((mask & ~matching).sum()),
                    terminal_samples=int(r["ended"][mask].sum()),
                    physical_load=[int(r["load"][mask].min()), int(r["load"][mask].max())],
                )
    return out


def main():
    cache = OUT / ".parts" / "summaries"
    cache.mkdir(parents=True, exist_ok=True)
    res = {}
    for f in sorted(OUT.glob("dream_*.npz")):
        path = cache / f"{f.stem}.json"
        if path.exists() and path.stat().st_mtime >= max(f.stat().st_mtime, Path(__file__).stat().st_mtime):
            res[f.stem] = json.loads(path.read_text())
        else:
            res[f.stem] = analyse(f)
            tmp = path.with_suffix(".partial")
            tmp.write_text(json.dumps(res[f.stem], allow_nan=False))
            tmp.replace(path)
    temp = OUT / "paired.partial"
    temp.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    temp.replace(OUT / "paired.json")


if __name__ == "__main__":
    main()
