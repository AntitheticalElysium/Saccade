"""Distil the value of acquiring evidence into one pre-look query without changing world 1."""

from .core import (
    np,
    torch,
    GR,
    C,
    sys,
    SEEDS,
    log,
    write,
    RUN,
    time,
    load,
    save,
    guard,
)
import torch.nn as nn
from copy import deepcopy

ARMS = {
    "current": ("current", "predict"),
    "temporal": ("history", "predict"),
    "integrated": ("full", "predict"),
    "pair_temporal": ("all_history", "predict"),
    "pair_integrated": ("all_full", "predict"),
    "ordinary": ("full", "uniform"),
    "sparse": ("full", "sparse"),
    "delayed": ("full", "delayed"),
    "act_current": ("current", "motor"),
    "act_integrated": ("full", "motor"),
}


def pack(role):
    dest = RUN / ("cached_" + role)
    dest.mkdir(exist_ok=True)
    rows = load("sites_" + role)["rows"]
    files = sorted(RUN.glob(f"eye_{role}_????.npz"))
    assert files
    with np.load(files[0]) as f:
        spec = {k: (f[k].dtype, f[k].shape[1:]) for k in f.files if k != "idx"}
    case = np.zeros(len(rows), int)
    z = {
        k: np.lib.format.open_memmap(dest / (k + ".npy"), mode="w+", shape=(len(rows), *shape), dtype=type1)
        for k, (type1, shape) in spec.items()
    }
    for p in files:
        with np.load(p) as x:
            j = x["idx"]
            case[j] += 1
            for k, v in z.items():
                v[j] = x[k]
    assert np.all(case == 1)
    np.testing.assert_allclose(z["multi"][:, :, 0], z["continuation"] + z["outcome"], atol=2.0e-6)
    log(role, len(rows), np.percentile(z["errs"], [50, 99, 100], axis=0))
    write(
        "audit_" + role,
        dict(
            samples=len(rows),
            crops=len(rows) * 49,
            games=len(set(rows[:, 0])),
            max_rms=z["errs"].max(0),
            median_rms=np.median(z["errs"], 0),
            max_d1=np.nanmax(abs(z["multi"][:, :, 0] - z["outcome"] - z["continuation"])),
        ),
    )


def fetch(role, key):
    return torch.from_numpy(np.load(RUN / ("cached_" + role) / (key + ".npy"), mmap_mode="c"))


def window_features(role, spec):
    deep = spec.startswith("all_")
    x = fetch(role, spec.removeprefix("all_"))
    if len(x.shape) == 4 and not deep:
        x = x[:, -1]
    n = len(x)
    # Identical windows to GR.take_windows, CSR-style average avoiding 9x copies.
    path = RUN / ("feats_" + role + "_" + spec + ".npy")
    if not path.exists():
        shape = (*x.shape[:-2], 49, 512)
        tmp = path.with_suffix(".tmp")
        dest = np.lib.format.open_memmap(tmp, mode="w+", dtype="f2", shape=shape)
        for j in range(0, n, 96):
            v = x[j : j + 96]
            t = GR.take_windows(v.reshape(-1, 81, 256).float(), C.WIN)
            dest[j : j + len(v)] = t.half().numpy().reshape(len(v), *shape[1:])
        del dest
        tmp.replace(path)
    return torch.from_numpy(np.load(path, mmap_mode="c"))


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.ModuleList([nn.Sequential(nn.Linear(512, 48), nn.GELU()) for _ in range(4)])
        self.query = nn.Parameter(torch.randn(48) * 0.02)
        self.update = nn.GRUCell(48, 48)
        self.spatial = nn.GRUCell(48, 48)
        self.head = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        b, n = len(x), x.size(2)
        q = self.query.expand(b, -1)
        h = x.new_zeros(b * n, 48)
        for i, project in enumerate(self.stem):
            k = project(x[:, i]).flatten(0, 1)
            h = self.spatial(k, h)
            u = h.view(b, n, -1)
            p = (u * q[:, None]).sum(2).div(48**0.5).softmax(1)
            q = self.update((u * p[:, :, None]).sum(1), q)
        return self.head(torch.cat([u, q[:, None].expand(-1, n, -1)], 2))


def net_for(name):
    spec, obj = ARMS[name]
    model = Recurrent() if spec.startswith("all_") else GR.LookHead(512)
    if obj == "motor":
        model.head[-1] = nn.Linear(96, 3)
        nn.init.zeros_(model.head[-1].weight)
        nn.init.zeros_(model.head[-1].bias)
    return model


def labels(role, obj):
    rows = load("sites_" + role)["rows"]
    train = role == "train"
    enabled = (
        torch.tensor((rows[:, 2] & 1) != 0)
        if obj == "uniform" and train
        else torch.ones(len(rows), dtype=torch.bool)
    )
    joint = fetch(role, "multi")
    raw = [joint[:, :, 0], fetch(role, "visual")]
    if obj == "motor":
        raw.append(fetch(role, "motor"))
    if obj == "delayed":
        raw[0] = torch.nansum(joint[:, :, :8], dim=-1)
    labels = torch.stack(raw, 2).float()
    mask = torch.ones(len(labels), len(raw))
    if obj == "motor":
        mask[:, -1] = torch.tensor(rows[:, 4])
    assert torch.isfinite(labels).all()
    return labels - labels.mean(1, keepdim=True), mask, enabled.nonzero()[:, 0]


def path(name, seed):
    return RUN / f"eye-{name}-{seed}.pt"


def normalize(a, idx):
    total = 0.0
    second = 0.0
    count = 0
    for j in idx.split(96):
        b = a[j].float()
        total = total + b.mean(-2).sum(0)
        second = second + b.square().mean(-2).sum(0)
        count += len(j)
    mu = total / count
    return mu.unsqueeze(-2), ((second / count - mu.square()).clamp_min(0.02**2).sqrt()).unsqueeze(-2)


def fit(name, seed, x, v, device, smoke=False):
    tic = time.monotonic()
    torch.manual_seed(seed)
    net = net_for(name).to(device)
    obj = ARMS[name][1]
    y, mask, train = labels("train", obj)
    w, control, val = labels("valid", obj)
    if smoke:
        train = train[:512]
        val = val[:128]
    avg, std = normalize(x, train)
    scale = (
        ((y[train].square() * mask[train, None]).mean(1).sum(0) / mask[train].sum(0))
        .sqrt()
        .clamp_min(0.00001)
    )
    y = y / scale
    w = w / scale
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.05)
    gen = torch.Generator().manual_seed(seed + 1118)
    draw = torch.Generator().manual_seed(seed + 4783)
    best = np.inf
    hist = []

    def loss(x, y, mask, b, sparse):
        z = net(((x[b].float() - avg) / std).to(device))
        r = z - y[b].to(device)
        if sparse:
            q = torch.rand((len(b), 49), generator=draw).argsort(1)[:, :4].to(device)
            r = r.gather(1, q[:, :, None].expand(-1, -1, r.size(2)))
        r = (r - r.mean(1, keepdim=True)).square().mean(1)
        mask = mask[b].to(device)
        return ((r * mask).sum(0) / mask.sum(0).clamp_min(1)).mean()

    for epoch in range(2 if smoke else 24):
        net.train()
        total = []
        for j in train[torch.randperm(len(train), generator=gen)].split(64):
            opt.zero_grad(set_to_none=True)
            f = loss(x, y, mask, j, obj == "sparse")
            f.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total.append(f.detach())
        with torch.no_grad():
            net.eval()
            err = sum(len(b) * float(loss(v, w, control, b, False)) for b in val.split(128)) / len(val)
            hist.append([epoch + 1, float(torch.stack(total).mean()), err])
            if err < best:
                state = deepcopy(net.state_dict())
                best = err
                at = epoch
        if epoch - at >= 5:
            break
    log(name, seed, hist[at], round(time.monotonic() - tic, 1))
    if not smoke:
        f = path(name, seed)
        tmp = f.with_suffix(".part")
        torch.save(
            dict(
                head={k: v.cpu() for k, v in state.items()}, avg=avg, std=std, scale=scale, hist=hist, at=at
            ),
            tmp,
        )
        tmp.replace(f)


@torch.no_grad()
def predict(name, seed, x, dev):
    a = torch.load(path(name, seed), map_location="cpu", weights_only=True)
    model = net_for(name)
    model.load_state_dict(a["head"])
    model.eval().to(dev)
    return torch.cat([model(((v.float() - a["avg"]) / a["std"]).to(dev)).cpu() for v in x.split(128)]).numpy()


def execute(task, arms, dev, smoke=False):
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.16)
    if task == "train":
        order = sorted(set(ARMS[a][0] for a in arms))
        for spec in order:
            guard()
            x = window_features("train", spec)
            v = window_features("valid", spec)
            for name in arms:
                if ARMS[name][0] != spec:
                    continue
                for seed in SEEDS[:1] if smoke else SEEDS:
                    if not path(name, seed).exists() or smoke:
                        fit(name, seed, x, v, dev, smoke)
            del x, v
    elif task == "eval":
        for name in arms:
            spec = ARMS[name][0]
            controls = {"factual": spec}
            if "full" in spec:
                controls["prior"] = spec.replace("full", "history")
            arm = {}
            for mode, k in controls.items():
                a = window_features("dev", k)
                arm[mode] = np.stack([predict(name, s, a, dev) for s in SEEDS])
                del a
            save("logits_" + name, **arm)
            log("done", name)


if __name__ == "__main__":
    task = sys.argv[1]
    args = [v for v in sys.argv[2:] if not v.startswith("--")]
    if task == "pack":
        for role in args:
            pack(role)
    else:
        execute(task, args or list(ARMS), "cpu" if "--cpu" in sys.argv else "cuda", "--smoke" in sys.argv)
