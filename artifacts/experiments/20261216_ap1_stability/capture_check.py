"""Cross graph capture inputs with train/eval flags and compare each underlying release event."""

from .monitor import check_card, capture, W, OUT, HERE
from saccade import predictive_eye as pe, model as M, data as D
import json
import sys
import torch


@torch.no_grad()
def main():
    check_card()
    dev = torch.device("cuda")
    torch.manual_seed(1)
    snap = torch.load(W / "ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
    c = snap["fixation_controller"]
    cfg = snap["cfg"]
    cfg["fixation"]["predictive_eye"]["release"]["draws"] = 2
    model = M.M0(cfg).to(dev)
    model.load_state_dict(snap["model"])
    detail = "--flags" in sys.argv
    episodes = D.load_split(cfg)["monitor"][: (21 if detail else 52)]
    qualify, arrays = capture()
    ref = None
    result = {}
    modes = [
        (True, "carry"),
        (True, "fresh"),
        (False, "fresh"),
        (False, "carry"),
        (True, "half"),
        (True, "repeat"),
    ]
    if detail:
        modes = [(on, "fresh") for on in (True, False)]
    flags_to_test = [
        (mode, warm, req) for mode, warm in modes for req in ([True, False] if detail else [mode])
    ]
    for mode, warm, req in flags_to_test:
        check_card()
        model.train(mode).requires_grad_(req)
        model.denoiser.checkpoint = mode
        ctrl = pe.Controller(model, cfg, OUT, dev, 1)
        b = cfg["data"]["streams"]
        p = cfg["data"]["context_prefix"]
        if warm != "fresh":
            stream = D.Streams(episodes, b, p, 1, sensor=cfg["memory"]["sensor"])
            raw = stream.next(64)
            data = {
                k: torch.as_tensor(raw[k], device=dev)
                for k in (
                    "frames",
                    "prev_action",
                    "first",
                    "valid",
                    "reward",
                    "terminated",
                    "action",
                    "position",
                )
            }
            carry = model.belief.initial(b, dev)
            if warm == "half":
                carry = tuple(type(x)(x.angle, x.ssm, x.k.bfloat16(), x.v.bfloat16()) for x in carry)
            ctrl.rollout(
                data,
                p,
                carry,
                torch.zeros(b, p + 1, cfg["belief"]["width"], device=dev),
                model.record.zero(b, dev),
                torch.full((b, 64), 0.5, device=dev, dtype=torch.float64),
                cfg["edm"]["shortcut"]["context_signal"],
                31,
                pe.Trace(p + 63),
            )
        ctrl.candidate.load_state_dict(c["candidate"])
        for k in ("mean", "std", "scale"):
            getattr(ctrl, k).copy_(c[k])
        qualify(model, ctrl, episodes)
        flags = [str(v.dtype) for v in ctrl.rollout.buffers]
        if ref is None:
            ref = {k: v.copy() for k, v in arrays.items()}
        tag = str(mode) + "_" + warm + "_" + str(req)
        result[tag] = dict(
            buffers=flags,
            values={
                k: dict(
                    changed=int((ref[k] != arrays[k]).sum()),
                    total=int(ref[k].size),
                    maximum=float(abs(ref[k] - arrays[k]).max()),
                    mean=float(arrays[k].mean()),
                )
                for k in ["lp", "cl", "visual"]
            },
        )
        print(tag, flags[-4:], result[tag]["values"], flush=True)
        del ctrl
    (HERE / ("flag_check.json" if detail else "capture_check.json")).write_text(
        json.dumps(result, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
