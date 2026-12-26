"""Read only closed checkpoints. Match saved identity to source and check size of the omitted Adam epsilon."""

import hashlib, json, os, sys, zipfile, subprocess
from pathlib import Path
from paired import dump, D
import numpy as np

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
ROOT = D.parents[2]
base = D.parent / "20261225_grown_together"
env = sys.argv[1]
assert env in ("craftax", "maze")
sys.path[:0] = [str(base / "arm" / env), str(base)]
from saccade import model as M, train as TR
import torch

# The older checkpoint includes this three-tensor dataclass in its unneeded streaming carry.
# Only metadata is read here. Actual replays deserialize the complete original implementation.
from dataclasses import make_dataclass

M.AssociationCarry = make_dataclass("AssociationCarry", ["base", "pending", "key"], frozen=True)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def identity(p):
    z = hashlib.sha256()
    # Hash only the content directory (including CRC, uncompressed lengths, and tensor IDs).
    # This is a quick discrimination aid, not a cryptographic digest of the checkpoint.
    with zipfile.ZipFile(p) as f:
        for n in f.infolist():
            z.update(f"{n.filename.partition('/')[2]} {n.CRC} {n.file_size}\n".encode())
    return z.hexdigest()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(z):
    stats = {}
    for kind in ("source_sha256", "inputs_sha256", "manifest_sha256"):
        bad = []
        for p, v in z.get(kind, {}).items():
            path = ROOT / p
            if kind == "manifest_sha256":
                path = path / "manifest.json"
            if not path.exists() or sha(path) != v:
                bad.append(p)
        stats[kind] = dict(count=len(z.get(kind, {})), mismatch=bad)
    same = {}
    for name in stats["source_sha256"]["mismatch"]:
        if name.startswith("saccade/"):
            orig = subprocess.check_output(["git", "show", z["git_commit"] + ":" + name], cwd=ROOT)
        elif name.endswith("20261222_maze_3d/saccade/train.py"):
            # In memory, replace only the encoder diagnostic by its previous version.
            cur = (ROOT / name).read_text()
            start = cur.index("        terms = p1_losses(model, bounded,")
            end = cur.index("\n\ndef bootstrap_rows", start)
            old = subprocess.check_output(
                ["git", "show", z["git_commit"] + ":saccade/train.py"], cwd=ROOT
            ).decode()
            before = old.index("        return encoder_grad_norms(model, p1_losses(model, bounded,")
            last = old.index("\n\ndef bootstrap_rows", before)
            orig = (cur[:start] + old[before:last] + cur[end:]).encode()
        else:
            continue
        same[name] = hashlib.sha256(orig).hexdigest() == z["source_sha256"][name]
    stats["restored_in_memory"] = same
    print("historical source", same)
    return stats


def moment(z):
    m = M.M0(z["cfg"])
    assert set(z["model"]) == set(m.state_dict())
    name = {id(v): k for k, v in m.named_parameters()}
    dist = {}
    decs = m.param_groups()
    cfg = z["opt"]["param_groups"]
    assert len(cfg) == len(decs)
    for g, n in zip(cfg, decs):
        assert len(g["params"]) == len(n["params"])
        assert g["weight_decay"] == n["weight_decay"]
        for i, p in zip(g["params"], n["params"]):
            s = name[id(p)]
            if ".fields.view." not in s:
                continue
            state = z["opt"]["state"][i]
            v = state["exp_avg_sq"].double()
            assert v.shape == p.shape
            b2 = g["betas"][1]
            rms = (v / (1.0 - b2 ** int(state["step"]))).sqrt().numpy()
            eps = g["eps"]
            factor = (rms + eps) / (rms + 1e-12)
            on = rms > 0
            dist[s.split(".")[-2]] = dict(
                elements=rms.size,
                nz=int(on.sum()),
                eps=eps,
                step=int(state["step"]),
                fraction_below=float((rms < eps).mean()),
                median=float(np.median(rms)),
                scale=np.quantile(factor[on], [0.5, 0.95, 0.99]) if on.any() else None,
            )
    assert len(dist) == 10
    return dist


def check_agent(old, k):
    parent = ("ap15" if env == "craftax" else "ap1_maze") if old else "asking_" + env
    path = ROOT / "artifacts" / ("saccade_" + parent) / "p1_world1" / f"ckpt_{k:02d}.pt"
    assert path.is_file() and path.name != "latest.pt"
    z = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    pv = z["provenance"]
    state = z["state"]
    result = dict(
        path=str(path.relative_to(ROOT)),
        zip_dir=identity(path),
        train_commit=pv["git_commit"],
        seed=z["world_seed"],
        check=check(pv),
        torch=pv["torch"],
        step=state["update"],
        frames=state["frames"],
    )
    if not old:
        result["grad"] = moment(z)
        actual = TR.run_provenance(z["cfg"])
        TR.validate_resume(z, z["cfg"], z["world_seed"], actual)
        result["validated"] = True
    print("base" if old else "pilot", k, result["train_commit"], result["seed"], result["step"], result["check"])
    return result


if __name__ == "__main__":
    report = {}
    for k in (1, 2):
        for earlier, name in ((True, "earlier"), (False, "pilot")):
            report[name + str(k)] = check_agent(earlier, k)
    dump("source_" + env, report)
    assert not torch.cuda.is_initialized()
