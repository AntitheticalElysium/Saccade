"""At earlier ages or after training, test the added signal in its own units and at the active mixer."""

import json, time, sys, gc
from pathlib import Path
from base30 import C, D, E, F, TR, torch, np, save, sha, check, HERE, OLD, RUN, GPU
import develop30 as A
import input30 as X
import curve29 as Q
from score29 import boots, ci


def timepoints(label):
    assert not GPU
    family, name = label.split("-")
    spec = json.loads((HERE / (family + ".json")).read_text())
    data = {}
    for age in spec["keep"] + [spec["spec"]["groups"]]:
        path = RUN / label / (f"end-{age}.pt" if age in spec["keep"] else "latest.pt")
        doc, arm, plan = A.settings(family + ".json", name)
        record = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        assert record["completed"] == age and record["signature"]["arm"]["name"] == name
        assert record["signature"]["plan"] == plan
        if family == "frames":
            from interface30 import Framed

            head = Framed(arm)
        else:
            head = F.Estimate(arm.mode, arm.power)
        head.load_state_dict(record["head"])
        s = X.sensors(head.eval())
        dest = HERE / f"input_{label}.json"
        if dest.is_file() and age == spec["spec"]["groups"]:
            test = json.loads(dest.read_text())
            assert test["model"] == sha(path) and test["signal"] == s
        a = s["delivered"]
        data[age] = dict(weights=sha(path), source=s)
        print(
            label,
            age,
            "RMS,rank,share",
            np.round([a["rms"], a["rank"], a["largest_fraction"]], 3),
            flush=True,
        )
        del record
        gc.collect()
    save(
        "incoming_age_" + label,
        dict(source=sha(__file__), metrics=sha(X.__file__), rows=data),
    )


def distribution(x):
    z = np.array(x)
    take = z.mean(1)
    return dict(
        median=np.median(z),
        mean=take.mean(),
        ci=ci(boots(len(take)) @ take / len(take)),
        q=np.quantile(z, [0.1, 0.9]),
    )


@torch.no_grad()
def watch(label):
    assert GPU
    TR.pin_kernels()
    family, name = label.split("-")
    model, head, arm, idx = A.model(family + ".json", name)
    where = 0 if arm.interface in ("first", "together") else 3
    net = model.belief
    result = {}
    count = 0
    start = time.monotonic()
    for j in range(0, 24, 2):
        mode = ("clean", "good", "poor")[(j // 2 + 2) % 3]
        train = C.block([(20, j + i, mode, 28439) for i in (0, 1)], total=960)
        tokens = []
        for i in range(0, 960, 64):
            tokens.append(head.encode(C.section(train[1], i, i + 64), i)[-1])
        before = []
        actual = []
        normalized = []

        # Register before the sensor hook. Recollection returns a tensor with the same interleaved layout.
        def prior(m, args, y):
            if args[-1] == 0:
                before.append(y.detach())

        def incoming(m, args):
            before.append(args[0].detach())

        def received(m, args, y):
            actual.append(args[0].detach())
            normalized.append(y.detach())

        hooks = [
            net.register_forward_pre_hook(incoming)
            if where == 0
            else net.recollection.register_forward_hook(prior),
            net.norms[where].register_forward_hook(received),
        ]
        try:
            h = Q.without_drawing(model, head, arm, train)
        finally:
            for handle in hooks:
                handle.remove()
        assert len(before) == len(actual) == len(normalized) == len(tokens) == 15
        old = torch.cat(before, dim=1)
        full = torch.cat(actual, dim=1)
        heard = torch.cat(tokens, dim=1).to(old.dtype)
        assert torch.equal(full[:, 1::2], old[:, 1::2])
        assert torch.equal(full[:, ::2], old[:, ::2] + heard)
        with TR.autocast(C.DEV, model.cfg):
            omitted = net.norms[where](old)

        def rms(x):
            return x.float().square().mean(-1).sqrt()

        def direction(x):
            return torch.nn.functional.normalize(x.float(), dim=-1)

        prior_x = old[:, ::2]
        y = full[:, ::2]
        norm_output = torch.cat(normalized, dim=1)[:, ::2]
        rx = rms(prior_x).clamp_min(1.0e-8)
        values = dict(
            incoming=rx,
            sensor=rms(heard),
            relative=rms(heard) / rx,
            direction=(direction(y) - direction(prior_x)).norm(dim=-1),
            normalized=rms(norm_output - omitted[:, ::2])
            / rms(norm_output).clamp_min(1.0e-8),
        )
        for k, v in values.items():
            result.setdefault(k, []).append(v.cpu().numpy().astype(float))
        count += 2
        del train, h
        check()
    summary = {k: distribution(np.concatenate(v)) for k, v in result.items()}
    print(
        label,
        count,
        "at mixer",
        where + 1,
        [round(y["median"], 4) for y in summary.values()],
        round(time.monotonic() - start, 1),
        flush=True,
    )
    save(
        "residual_" + label,
        dict(
            arms=count,
            steps=960,
            sig=idx,
            source=sha(__file__),
            mixer=where + 1,
            exact_change=True,
            summary=summary,
        ),
    )


if __name__ == "__main__":
    with torch.no_grad():
        for key in sys.argv[1:]:
            (watch if GPU else timepoints)(key)
