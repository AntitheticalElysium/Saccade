"""Resume only tasks whose complete render specification is byte-identical."""
from hashlib import sha256
import json
from pathlib import Path

from .common import RUN


def signatures(file):
    with file.open("rb") as source:
        for i,line in enumerate(source):
            yield i,json.loads(line)["key"],sha256(line).digest()


def main():
    old_plan=RUN/"before_duration_render.jsonl"
    if not old_plan.exists():return
    dest=[RUN/f"complete_assets_{i}.jsonl" for i in range(5)]
    if any(path.exists() for path in dest):return
    old={k:digest for _,k,digest in signatures(old_plan)}
    assets={}
    for path in RUN.glob("release_assets_[0-4].jsonl"):
        with path.open("rb") as source:
            for line in source:
                if not line.endswith(b"\n"):break
                row=json.loads(line)
                if Path(row["file"]).stat().st_size==sum(row["sizes"]):assets[row["key"]]=row
    count=observations=0
    for lane,k,digest in signatures(RUN/"all_render.jsonl"):
        if k not in assets or old.get(k)!=digest:continue
        row=assets[k]
        with dest[lane%len(dest)].open("a") as out:
            out.write(json.dumps(row,separators=(",",":"))+"\n")
        count+=1
        observations+=len(row["frames"])
    print("reused byte-identical render tasks",count,"observations",observations,flush=True)


if __name__=="__main__":main()
