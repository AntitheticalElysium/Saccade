"""Summarize the recorded matched timings and same-state policy comparisons."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "run"


def timing():
    records={}
    signatures=None
    for f in sorted(OUT.glob("timing_*/*/train.jsonl")):
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        if len(rows)!=7:
            continue
        source=[z["tape"] for z in rows]
        if signatures is None:
            signatures=source
        assert source==signatures
        warm=rows[1:]
        records[f.parents[1].name.removeprefix("timing_")] = {
            "seconds":float(np.mean([r["sec"] for r in warm])),
            "step_seconds":[r["sec"] for r in warm],
            "selector_seconds":float(np.mean([r["select_s"] for r in warm])),
            "peak_gib":max(r["peak_gib"] for r in rows),
            "resets":sum(r["resets"] for r in rows),
        }
    return records


def resemblance(path):
    with np.load(path) as z:
        p,q = z["policy"],z["teacher_same_state"]
        assert np.array_equal(p[:,:,1],q[:,:,1])
        a,b = [np.pad(np.cumsum(x,axis=-1),((0,0),(0,0),(0,0),(1,0))) for x in (p,q)]
        u = np.maximum(np.minimum(a[...,1:],b[...,1:])-np.maximum(a[...,:-1],b[...,:-1]),0).sum(-1)
        v = abs(p-q).sum(-1)/2
        return {str(name):{"same_draw":float(u[:,:,i].mean()),"tv":float(v[:,:,i].mean())}
                for i,name in enumerate(z["names"]) if i!=0}


def main():
    result={"timing":timing()}
    for split in ("natural","event"):
        for path in sorted(OUT.glob(f"{split}*.npz")):
            result[f"{path.stem}_same_state"] = resemblance(path)
    (OUT/"tables.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
