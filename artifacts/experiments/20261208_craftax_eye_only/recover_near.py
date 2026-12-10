"""Recover the exact December 3 two-reader ambiguity cases without changing the original experiment."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OLD = importlib.import_module("artifacts.experiments.20261203_fine_memory_danger.near")


def run():
    eps, bank, support = OLD.make_bank()
    model, cfg, _ = OLD.E.load("start")
    device = next(model.parameters()).device
    assert device.type == "cuda"
    with OLD.E.TR.autocast(device, cfg):
        d, z = OLD.capture(model, cfg, eps, bank)
    train, x, labels = OLD.Dg.load("train")
    dev = OLD.Dg.labels(d, "dev")
    use = (train["cells"] < 63).flatten()
    train_x = OLD.R.features(train, x, "g")[use]
    test_x = OLD.R.features(d, z, "g")
    p = torch.stack([OLD.Dg.fit(train_x, labels["hostile"].flatten()[use], test_x, s, True)
                     for s in (120350, 120351)])
    cls = (p >= 0).reshape(2, -1, 9, 2)
    cells = d["cells"]
    near = ((cells//9 - 3).abs() + (cells%9 - 4).abs()) <= 3
    valid = dev["hostile"] & (cells < 63) & near
    qualified = cls[:, :, :, 0].all(0) & (~cls[:, :, :, 1]).all(0) & valid
    found = []
    for row in qualified.any(1).nonzero().flatten().tolist():
        ep = eps[int(d["ep"][row])]
        for cell in cells[row, qualified[row]].tolist():
            found.append(dict(shard=ep.shard, slot=ep.slot, t=int(d["ts"][row]), cell=cell,
                              window=int(d["win"][row]), damage=bool(dev["drop_next"][row])))
    assert qualified.any(1).sum() == 8
    assert sum(bool(dev["drop_next"][i]) for i in qualified.any(1).nonzero().flatten().tolist()) == 2
    out = HERE/"run/eval/near_recovered.json"
    out.write_text(json.dumps(found, indent=2) + "\n")
    print(json.dumps({"historical_cases": int(qualified.any(1).sum()), "source_cell_rows": len(found),
                      "training_bank_support": support, "file": str(out)}), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
