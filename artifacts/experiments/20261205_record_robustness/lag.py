"""Train on a held-back newest write while preserving all older history."""
import importlib
import json

import numpy as np
import torch

from .probe import OUT, R

E=importlib.import_module("artifacts.experiments.20261205_pacman_rollout_cause.record_exposure")


def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    model.requires_grad_(False)
    native=model.denoiser
    bank=E.collect(model,cfg,lag_latest=True)
    clean,c=E.train(model,cfg,bank,False,whole=True)
    adapted,a=E.train(model,cfg,bank,True,whole=True)
    names=dict(native=native,clean=clean,untrained_lag=native,trained_lag=adapted)
    report=E.test(model,cfg,names,stem="latest_lag",arms={"untrained_lag":"lag_latest","trained_lag":"lag_latest"})
    with np.load(E.OUT/"latest_lag_rows.npz") as tape:
        idx=np.random.default_rng(121692).integers(len(tape["native"]),size=(4096,len(tape["native"])))
        diff=(tape["trained_lag"]<=8).astype(float)-(tape["clean"]<=8)
        report["trained_lag"]["against_clean"]=np.quantile(diff[idx].mean(1),[.025,.975],axis=0).T.tolist()
    (OUT/"latest_lag.json").write_text(json.dumps(dict(clean=c,adapted=a,report=report),indent=2)+"\n")
    torch.save(adapted.state_dict(),OUT/"latest_lag.pt")
    print({k:(v["hits"][-1],v["interval"][-1]) for k,v in report.items()},flush=True)


if __name__=="__main__":
    main()
