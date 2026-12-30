"""Summarise the measured block derivatives without treating correlated chunks as different fits."""
import json,math,statistics
from pathlib import Path
O=Path(__file__).resolve().parent
gain=json.loads((O/"calibration.json").read_text())["gain"]


def report(path):
    d=json.loads(path.read_text())
    assert len(d)==12
    res={}
    for target in ("raw","state","four","six","sensor","ask","trunk","last"):
        items=[x.get(target,x["layers"].get(target)) for x in d]
        def band(a):
            return dict(median=statistics.median(a),min=min(a),max=max(a))
        frame={key:band([r[key] for r in items]) for key in items[0]}
        for left,right,label in (
            ("local.center","far.center","near_to_far"),
            ("far.mse","local.mse","far_to_near_squared"),
            ("local.angle","far.angle","near_to_far_heading"),
            ("original","world","old_vs_world"),
            ("split","world","split_vs_world"),
            ("matched","center","new_vs_old_xy"),
            ("spread","center","dispersion_vs_xy")):
            if left not in items[0] or right not in items[0] or not all(i[right]>0 for i in items):continue
            frame[label]=band([i[left]/i[right] for i in items])
        frame["gain_at_distance"]=band([gain*i["far.mse"]/i["far.center"] for i in items])
        res[target]=frame
    return res


if __name__=="__main__":
    data={p.stem.removeprefix("pressure_"):report(p) for p in O.glob("pressure_*.json")}
    for k in sorted(data):
        print(k)
        for layer in ("raw","state","four","six","sensor","ask"):
            print(layer,*[round(data[k][layer][z]["median"],4) if z in data[k][layer] else "-" for z in
                         ("near_to_far","near_to_far_heading","far_to_near_squared","gain_at_distance","old_vs_world","split_vs_world")])
    (O/"gradient.json").write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")
