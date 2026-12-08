"""Describe the fixed paired rollout panel by observed turns and outcome of the tracker."""
import json

import numpy as np

from .grafts import D, OUT


def main():
    with np.load(OUT/"grafts_rows.npz") as grafts, np.load(OUT/"record_control_rows.npz") as control:
        sites=grafts["sites"]
        native=grafts["native"]
        corrected=control["record_into_world"]
        np.testing.assert_array_equal(native,control["native"])
    cfg={"data":{"corpus":"artifacts/pacman_v2","monitor_fraction":.05}}
    episodes=D.load_split(cfg)["dev"]
    with np.load(OUT.parents[1]/"20261204_pacman_corpus_v2/run/positions_v2.npz") as tape:
        offsets=np.r_[0,np.cumsum(tape["lengths"])]
        ind={str(k):i for i,k in enumerate(tape["keys"])}
        xy=[]
        for episode,start in sites:
            left=offsets[ind[episodes[episode].key]]+start
            xy.append(tape["pos"][left-2:left+native.shape[1]])
    delta=np.diff(np.asarray(xy),axis=1)
    delta[...,0]=(delta[...,0]+112)%224-112
    magnitudes=np.abs(delta)
    axis=magnitudes.argmax(-1)
    component=np.take_along_axis(delta,axis[...,None],axis=-1)[...,0]
    directions=2*axis+(component>0)
    moving=(magnitudes.max(-1)>=2.7)&np.isfinite(delta).all(-1)
    turns=((directions[:,1:]!=directions[:,:-1])&moving[:,1:]&moving[:,:-1]).any(-1)

    def split(mask):
        a,b=native[mask,-1],corrected[mask,-1]
        return dict(n=len(a),native_hit=int(np.sum(a<=8)),record_hit=int(np.sum(b<=8)),
                    native_missing=int(np.sum(~np.isfinite(a))),record_missing=int(np.sum(~np.isfinite(b))),
                    native_present_but_wrong=int(np.sum(np.isfinite(a)&(a>8))))

    result=dict(all=split(np.ones(len(native),bool)),turn=split(turns),no_observed_turn=split(~turns),
                missing_by_step=np.sum(~np.isfinite(native),axis=0).tolist())
    (OUT/"error_eda.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
