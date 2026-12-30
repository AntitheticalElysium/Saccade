"""The same gradient instrumentation on a learned comparison with a unit-distance update."""
from objective_base import *
import paired30 as PX,lesson30 as L,calibrate30 as C,balance30 as B


def trace(name):
    epoch,_,_=PX.load(name)
    gain=json.loads((O/"distance_scale.json").read_text())["gain"]
    # Substitute the central derivative only in the diagnostic terms. Explicitly rename
    # its columns to prevent confusing the two lessons in any later comparison.
    impl=L.components
    def alt(net,b,ref,lag,y,extra=True):
        vals,p,h,z=impl(net,b,ref,lag,y,extra)
        vals["mse"]=B.metric(p,y)
        return vals,p,h,z
    with patch.object(L,"components",alt):
        rows=C.trace(epoch,D.load_split(cfg17())["train"][:24],2500,gain)
    def names(d):
        if isinstance(d,list):return [names(q) for q in d]
        if isinstance(d,dict):
            return {k.replace("mse","distance").replace("split","separated"):names(x) for k,x in d.items()}
        return d
    report("distance_pressure_"+name,names(rows))


if __name__=="__main__":
    assert GPU
    torch.use_deterministic_algorithms(True)
    with runtime():
        for arm in sys.argv[1:]:trace(arm)
