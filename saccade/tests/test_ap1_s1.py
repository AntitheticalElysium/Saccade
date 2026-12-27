"""AP1 evaluation contracts. Run on CPU. No training artifacts or engine observations needed."""

import copy

import numpy as np
import pytest
import torch

from saccade import model as M, train as T, gaze_rollout as GR
from saccade.eval import after_p1 as A, ap1, ap1_metrics as Q, ap1_replay as R, s1
from saccade.gaze_credit import CREDIT_TARGETS


def eye_state(cfg, served):
    head = GR.LookHead(2 * cfg["denoiser"]["width"], cfg["fixation"]["predictive_eye"]["hidden"])
    return dict(
        cfg=cfg,
        fixation_controller=dict(
            settings=cfg["fixation"]["predictive_eye"],
            published=head.state_dict(),
            version=23,
            served_version=served,
            initialized=True,
            credit_targets=CREDIT_TARGETS,
            mean=torch.zeros(512),
            std=torch.ones(512),
        ),
    )


def test_published_head_only_and_no_release():
    cfg = T.load_cfg()
    ck = eye_state(cfg, 7)
    ck["fixation_controller"]["candidate"] = {"this_would_break_loading": 1}
    evaluation = ap1.Evaluation(ck, "sample.json", True, torch.device("cpu"))
    assert evaluation.version == 7 and evaluation.identity["eye"]["inference_share"] == 1
    unqualified = ap1.Evaluation(eye_state(cfg, 0), "sample.json", True, torch.device("cpu"))
    assert unqualified.identity["eye"]["policy"] == "uniform_no_release"
    with pytest.raises(ValueError):
        ap1.validate_eye({"cfg": cfg})
    ck["fixation_controller"]["served_version"] = 24
    with pytest.raises(ValueError):
        ap1.validate_eye(ck)


def test_boundary():
    r = dict(checkpoint=3, frames=5, update=4)
    st = dict(next_ckpt=4, frames=5, update=4)
    A.verify_boundary(dict(state=st), r)
    for k in st:
        with pytest.raises(ValueError):
            A.verify_boundary(dict(state={**st, k: 12}), r)


def test_visibility_respects_occlusion_change_and_age():
    T_ = 30
    pos = np.zeros((T_, 2), int) + 15
    pos[2:16] += 10
    grid = np.zeros((T_, 7, 9), int)
    grid[1, 3, 3] = 2
    view = grid * 0 + 2
    view[16:, 3, 3] = 5
    ep = dict(pos=pos, view=view, grid=grid)
    times = np.array([1, 16, 17, 16, 0, 2])
    target, ok, gap, changed, exact = Q.exposure(ep, times)
    assert not ok[0, 30] and not ok[:, 31].any()
    assert gap[:, 30].tolist() == [-1, 16, 1, 16, -1, -1]
    assert changed[:, 30].tolist() == [False, True, False, True, False, False]
    assert exact.tolist() == [False, True, True, True, False, False]
    assert target[1, 30] == 5
    # The query's own sighting cannot change whether the query had history.
    other = copy.deepcopy(ep)
    other["view"][16:] = 1
    assert np.array_equal(gap, Q.exposure(other, times)[2])


def test_zero_exposure_and_paired_intervals_by_game():
    a = np.ones((4, 6))
    ep = np.array([7, 7, 8, 8])
    assert Q.measure(a, a == 0, ep) is None
    assert Q.measure(a, a > 0, ep, a)["ci95"] == [0.0, 0.0]
    assert Q.measure(a, a > 0, ep)["episodes"] == 2
    assert Q.measure(a, a > 0, ep * 0)["ci95"] is None


def test_shift_sign_and_motionless_negative():
    old = torch.randn(5, 81, 16)
    cur = torch.randn_like(old)
    for i, (r, c) in enumerate(Q.DELTA):
        cur[i, Q.INTERIOR] = old[i, Q.INTERIOR + r * 9 + c] + 0.03
    hit, certain, _ = Q.movements(old, cur, Q.DELTA)
    assert hit.all() and certain.all()
    assert not Q.movements(old, old, Q.DELTA)[0][1:].any()
    assert not Q.movements(old * 0, old * 0, Q.DELTA)[1].any()


def fake(n):
    return dict(
        p=torch.randn(n, 81, 16),
        g=torch.randn(n, 9, 64),
        v=torch.randn(n, 8),
        b=torch.randn(n, 256),
        bp=torch.randn(n, 256),
        fix=torch.randint(1, 8, (n, 2)),
        prev_action=torch.randint(0, 17, (n,)),
        reward=torch.randn(n),
        terminated=torch.zeros(n, dtype=torch.bool),
        pos=torch.zeros(n, 2, dtype=torch.long),
    )


def test_own_fixation_is_an_outcome():
    r = fake(10)

    def context(d):
        return s1.conditioning_features([d], np.array([0]), np.array([7]), 8)

    changed = copy.deepcopy(r)
    changed["fix"][7] = torch.tensor([1, 1]) if r["fix"][7, 0] > 1 else torch.tensor([7, 7])
    assert np.array_equal(context(r), context(changed))
    changed["pos"][7, 1] = 1
    assert not np.array_equal(context(r), context(changed))

    def outcome(q):
        return s1.outcome_features(
            dict(p=q["p"], v=q["v"], g=q["g"], fix=q["fix"], r=q["reward"], term=q["terminated"])
        )

    assert not np.array_equal(outcome(r), outcome(changed))


def test_outcome_marginal_conditions_on_every_reward():
    cfg = T.load_cfg()
    m = M.M0(cfg).eval()
    bp = torch.randn(1, 3, 256)
    c = dict(terminated=torch.tensor([[False, True, False]]), reward=torch.tensor([[0.0, 1.0, 0.1]]))
    r = ap1.forecasts(m, cfg, bp, c)
    h = m.outcome.features(bp, None)
    lp = m.outcome.bin_logp(h)
    q = sum(
        lp[:, :, i].exp() * (-m.outcome.cont_logit(h, v.expand(1, 3))).sigmoid()
        for i, v in enumerate(m.outcome.bin_value)
    )
    torch.testing.assert_close(r["forecast_death"], q[0])
    torch.testing.assert_close(r["forecast_reward"], m.outcome.reward_logp(h, c["reward"])[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the memory's reader is a CUDA kernel")
@torch.no_grad()
def test_stream_matches_native_and_never_commits_a_query(monkeypatch):
    torch.manual_seed(87)
    cfg = T.load_cfg()
    model = M.M0(cfg).cuda().eval()
    T.set_location(model, cfg)
    # Nonzero read and output gates. A fresh model's zero outputs would make causal checks vacuous.
    for p in model.denoiser.parameters():
        p.add_(torch.randn_like(p) * 0.02)
    ev = ap1.Evaluation(eye_state(cfg, 2), "smoke.json", True, torch.device("cuda"))
    ev.eye = ev.rollout(model)
    monkeypatch.setattr(R, "fork_panel", lambda *_: ({}, None, None))
    r = fake(15)
    r["prev_action"][0] = -1
    t = 12
    r["pos"][t:, 0] = 1

    def replay(rec, steps):
        return R.replay(ev, model, [rec], None, np.zeros(len(steps), int), np.array(steps))[:2]

    base, arms = replay(r, [t])
    # Independent causal replay through the native stream API and direct sampler.
    bank = M.PlaceStream(model.denoiser.place, 1, ev.dev)
    cache = model.denoiser.new_cache()
    rec = model.record.zero(1, ev.dev)
    for i in range(t + 1):

        def get(k):
            return r[k][None, i : i + 1].cuda()

        came = model.outcome.surprise(get("bp"), get("reward"), get("terminated"))
        bank.settle(get("reward"), get("terminated"), get("prev_action"), came)
        bank.read(get("pos"), torch.ones((1, 1), dtype=torch.long, device=ev.dev))
        if i == t:
            break
        with T.autocast(ev.dev, cfg):                                    # as the replay runs
            cache = M.context_pass(
                model.denoiser,
                tuple(get(k) for k in ("p", "g", "v")),
                get("prev_action"),
                model.recall(get("bp"), rec[:, None]),
                get("fix"),
                cache,
                bank.frame[0],
                cfg,
                R.generator(ev.dev, 7300000 + i),
                place=bank,
                belief=get("b"),
            )
        rec = model.record.scan(get("p"), torch.zeros(1, 1, dtype=torch.bool, device=ev.dev), rec)[1][:, -1]
    with T.autocast(ev.dev, cfg):
        direct = R.draw(ev, model, cache, bank, get("prev_action"), get("bp"), rec[:, None], 5000000 + t * 5)
    for k in base:
        torch.testing.assert_close(base[k], direct[k].cpu(), atol=1e-5, rtol=1e-5)
    # Running earlier queries cannot contaminate this answer.
    out, _ = replay(r, [1, 4, 6, t])
    for k in base:
        torch.testing.assert_close(base[k][0], out[k][-1])
    other = copy.deepcopy(r)
    for k in ("p", "g", "v", "reward"):
        other[k][t:] += 20
    other["fix"][t:] = 1
    other["terminated"][t:] = True
    probe, _ = replay(other, [t])
    for k in base:
        torch.testing.assert_close(base[k], probe[k])
    other["pos"][t:] += 3
    _, control = replay(other, [t])
    torch.testing.assert_close(control["held"]["p"], arms["held"]["p"])
    for k in ("prior", "zero_record", "held"):
        assert (base["p"] - arms[k]["p"]).abs().max() > 1e-6, k
    duplicate, _ = replay(r, [t, t])
    assert not torch.equal(duplicate["p"][0], duplicate["p"][1])


def test_completed_ap1_validates_selected_early_boundary_and_digest(monkeypatch, tmp_path):
    import json
    from pathlib import Path

    cfg = T.load_cfg()
    cfg["p1"].update(frames=100, checkpoint_every_fraction=0.1)
    ck = eye_state(cfg, 3)
    provenance = {
        "source_sha256": {},
        "inputs_sha256": {},
        "torch": "v",
        "manifest_sha256": "m",
    }
    ck.update(cfg=cfg, provenance=provenance, world_seed=3)
    values = [1, 0.5, 0.6, 0.7, 0.8, 0.6, 0.5, 0.9, 0.8, 0.7]
    lines = [
        dict(
            checkpoint=n, update=n, frames=10 * n, monitor=dict(g1=g, windows=cfg["p1"]["monitor"]["windows"])
        )
        for n, g in enumerate(values, 1)
    ]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(lin) + "\n" for lin in lines))
    for i in range(1, 11):
        (tmp_path / f"ckpt_{i:02d}.pt").touch()
    monkeypatch.setattr(T, "load_cfg", lambda: cfg)
    monkeypatch.setattr(T, "run_provenance", lambda _: provenance)
    fail = True

    def fixture(path, **kwargs):
        n = int(Path(path).stem[-2:])
        return dict(ck, state=dict(frames=10 * n, update=0 if fail and n == 2 else n, next_ckpt=n + 1))

    monkeypatch.setattr(torch, "load", fixture)
    seen = []
    monkeypatch.setattr(A, "exec_s1", lambda cmd, path: seen.append(cmd))
    with pytest.raises(RuntimeError, match="source changed"):
        A.run_selected(tmp_path, 3, {}, "wrong")
    with pytest.raises(ValueError, match="numbered"):
        A.run_selected(tmp_path, 3, {}, ap1.source_digest())
    assert not seen
    fail = False
    A.run_selected(tmp_path, 3, {}, ap1.source_digest())
    assert Path(seen[0][4]).name == "ckpt_02.pt"
    with pytest.raises(RuntimeError, match="already attempted"):
        A.run_selected(tmp_path, 3, {}, ap1.source_digest())


def test_paired_mean_and_marginal_summary():
    r = fake(11)
    r.update(
        {k: torch.zeros(11) for k in ("forecast_reward", "forecast_cont", "forecast_death", "common_tsp")}
    )
    baseline = ap1.forecast_rows([r])
    out = ap1.eye_report([r], baseline)
    assert out["common_tsp_nats_per_rgb"]["delta_nll"]["est"] == 0
    assert out["outcome"]["joint"]["delta_nll"]["est"] == 0
    assert out["outcome"]["termination"]["nll"] is None
    assert ap1.eye_report([r], None)["uniform_comparison"] == "unmeasured"
    r["terminated"][4] = True
    with pytest.raises(ValueError, match="Unpaired"):
        ap1.eye_report([r], baseline)


def test_saved_rows_can_be_rejoined(tmp_path):
    r = fake(9)
    ep = np.array([0, 0])
    t = np.array([1, 1])
    L = dict(ep_shard=np.array([456]), ep_slot=np.array([8]))
    samples = {"p": r["p"][:2], "fix": r["fix"][:2]}
    result = ap1.save_samples(
        tmp_path / "summary.json",
        {"checkpoint_sha256": "anchor"},
        [r],
        L,
        ep,
        t,
        samples,
        {"held": samples},
        [],
    )
    assert T.file_sha256(result["path"]) == result["sha256"]
    with np.load(result["path"], allow_pickle=False) as z:
        assert str(z["checkpoint_sha256"]) == "anchor"
        assert np.array_equal(z["time"], t)
        assert np.array_equal(z["slot"], [8, 8])
        assert z["held_p"].dtype == np.float16
        assert np.array_equal(z["generated_fix"], samples["fix"].numpy())


def test_remembering_a_change_requires_a_later_clear_sighting():
    ep = dict(pos=np.full((25, 2), 12), view=np.full((25, 7, 9), 2), grid=np.zeros((25, 7, 9), int))
    ep["view"][4:, 3, 2] = 5
    ep["pos"][5:19] = 30
    _, clear, gap, changed, _, earlier = Q.exposure(ep, np.array([0, 4, 19, 20]), include_history=True)
    assert changed[:, 29].tolist() == [False, True, False, False]
    assert earlier[:, 29].tolist() == [False, False, True, True]
    assert clear[2, 29] and gap[2, 29] == 15
    assert not earlier[:, 30].any()


def test_supplement_is_scored_but_never_pooled(monkeypatch, tmp_path):
    ev = ap1.Evaluation(eye_state(T.load_cfg(), 1), tmp_path / "r.json", True, torch.device("cpu"))
    tab = np.array([[1, 8, 15, 1, 15, 5, 7]])
    monkeypatch.setattr(Q, "changed_returns", lambda L: tab)
    monkeypatch.setattr(R, "CONTROLS", 2)

    def stub(evaluation, model, enc, L, ep, ts, control_count):
        assert control_count == 3 and len(ep) == 8 and ep[2] == 1 and ts[2] == 8
        return {"p": torch.arange(8)}, {"prior": {"p": torch.arange(3)}}, ([], None, None)

    def score(reader, enc, L, ep, ts, gen, side, forks, dev):
        assert len(ep) == len(ts) == len(gen["p"]) == 7
        assert side["prior"]["p"].tolist() == [0, 1]
        return {}

    def extra(reader, enc, rows, gen, prior, dev):
        assert rows is tab and gen["p"].tolist() == prior["p"].tolist() == [2]
        return {"cells": 1}

    monkeypatch.setattr(R, "replay", stub)
    monkeypatch.setattr(Q, "readings", score)
    monkeypatch.setattr(Q, "changed_report", extra)
    monkeypatch.setattr(ap1, "save_samples", lambda *args: None)
    res = {}
    _, _, gen = ev.replay(
        None, [fake(11), fake(11)], {"ep_T": np.array([10, 10])}, None, 7, np.random.default_rng(1), res
    )
    assert gen["p"].tolist() == [0, 1, 3, 4, 5, 6, 7]
    assert res["s1_ap1"]["different_on_return_census"]["cells"] == 1


def test_changed_return_maps_back_to_last_clear_view(monkeypatch):
    # The same object moved two columns in the view between sightings.
    pos = np.full((20, 2), 15)
    pos[2:18] = 26
    pos[18:, 1] = 17
    view = np.full((20, 7, 9), 2)
    view[:2, 3, 3] = 5
    view[18:, 3, 1] = 7
    grid = np.zeros_like(view)
    grid[1, 3, 3] = 1
    monkeypatch.setattr(Q.G, "episode_grids", lambda _: [dict(pos=pos, view=view, grid=grid)])
    assert Q.changed_returns({}).tolist() == [[0, 18, 28, 0, 30, 5, 7]]
