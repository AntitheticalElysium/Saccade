"""Change a motion sidecar under an otherwise identical temporary AP1 configuration."""
import json
from pathlib import Path
import tempfile
import numpy as np
from saccade import data as D, train as T


def main():
    cfg=T.load_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        cfg["memory"]["sensor"]=tmp
        def write(stop):
            for name,shard in (("train",0),("dev",1)):
                np.savez(root/f"s0_{name}_labels.npz",ep_T=[1],ep_shard=[shard],ep_slot=[0],s_pos=[[0,0],[stop,0]])
            D._sensor.cache_clear()
        def read():return D.position(tmp,D.Episode(0,0,1,"review"),[0,1]).tolist()
        write(1)
        before=T.run_provenance(cfg)
        first=read()
        write(2)
        last=read()
        after=T.run_provenance(cfg)
        T.validate_resume(dict(cfg=cfg,world_seed=1,provenance=before),cfg,1,after)
        assert first!=last and before==after
        result=dict(old=first,new=last,provenance_equal=(before==after),accepted=True)
    (Path(__file__).parent/"sensor_identity.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":main()
