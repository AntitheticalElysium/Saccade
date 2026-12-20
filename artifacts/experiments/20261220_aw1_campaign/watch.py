"""Small monitoring panel, disjoint from the DEV decision panel and the training games."""

import json, time, sys
import numpy as np, torch
from importlib import import_module
from net import ROOT, RUN, save, M
from continue_world import labels, D
from evaluate import load, histories
from analysis import gather, factual


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    M.FunctionalMamba3.forward = import_module(
        "artifacts.experiments.20261119_increment_localization.localize"
    ).mamba3_cpu
    m, bodies, eye, k = load("motors", torch.device("cpu"))
    eps = D.load_split(m.cfg)["monitor"]
    meta = labels("train", eps)
    print("monitor", k, len(eps), flush=True)
    name = "curve_" + str(k)
    histories(name, m, bodies, eye, eps, meta, k, 16, 32, 128, False)
    z = gather("samples_" + name, 32)
    out = {}
    for mode in ["post", "prior", "revise", "unrevised"]:
        t = factual(z, mode)
        out[mode] = {key: float(y[:, 0].sum() / y[:, 1].sum()) for key, y in t.items() if y[:, 1].sum()}
        print(k, mode, round(out[mode]["imitate_1"], 4), round(out[mode]["accuracy"], 4), flush=True)
    save(name, dict(step=k, valid=int(z["mask"][:, :, 0].sum()), models=out))


if __name__ == "__main__":
    main()
