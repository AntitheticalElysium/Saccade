"""Pack verified sparse renders into the normal lossless Saccade episode format."""
import argparse
from bisect import bisect_left
from collections import Counter,defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import zlib

import numpy as np
import torch

from saccade import data as D
from .common import RUN,records

FRAME_BYTES=288*224*3
SHARD_BYTES=92*1024**2


class Assets:
    def __init__(self,pattern):
        self.items={}
        for f in sorted(RUN.glob(pattern)):
            for row in records(f):
                k=row["key"]
                assert k not in self.items,k
                path=Path(row["file"])
                frames,lens=row["frames"],row["sizes"]
                assert len(frames)==len(lens) and frames==sorted(set(frames)) and min(lens)>80,k
                offsets=np.r_[0,np.cumsum(lens)]
                assert offsets[-1]==path.stat().st_size,k
                self.items[k]=(path,frames,lens,offsets)
    def read(self,name,start,stop):
        path,frames,lens,offsets=self.items[name]
        first=bisect_left(frames,start);end=first+stop-start
        assert frames[first:end]==list(range(start,stop)),(name,start,stop)
        size=int(offsets[end]-offsets[first])
        with path.open("rb") as f:
            f.seek(int(offsets[first]))
            data=f.read(size)
        assert len(data)==size
        return data,lens[first:end]


def field(row,asset):
    z=bytearray();lens=[]
    for view in row["views"]:
        payload,lengths=asset.read(view["asset"],view["begin"],view["end"])
        z.extend(payload); lens.extend(lengths)
    assert len(lens)==len(row["score"])
    off=np.r_[0,np.cumsum(lens)]
    # Decode boundary and middle observations; the renderer verified the engine state for every frame.
    for i in (0,len(lens)//2,len(lens)-1):
        assert len(zlib.decompress(z[off[i]:off[i+1]]))==FRAME_BYTES
    if w:=row.get("witness"):
        t=w["anchor_frame"]
        anchor,_=asset.read(w["same_factual_asset"],t,t+1)
        replay,_=asset.read(w["alternate_asset"],t,t+1)
        assert zlib.decompress(anchor)==zlib.decompress(replay),row["key"]
    phase=torch.tensor(row["phase"],dtype=torch.uint8)
    terminal=phase[1:]==4
    assert not bool(terminal[:-1].any())
    truncated=torch.zeros(len(terminal),dtype=torch.bool);truncated[-1]=not terminal[-1]
    episode=dict(episode_id=row["key"],split=row["split"],observations=torch.frombuffer(z,dtype=torch.uint8),
        frame_offsets=torch.from_numpy(off),actions_taken=torch.tensor(row["actions"],dtype=torch.long),
        rewards=torch.diff(torch.tensor(row["score"],dtype=torch.float32)),terminated=terminal,truncated=truncated,
        lives=torch.tensor(row["lives"],dtype=torch.uint8),level=torch.tensor(row["level"],dtype=torch.uint8),
        game_state=phase,parent_seed=row["seed"],source_episode=row["parent"],stratum=row["stratum"],
        source_profile=row["profile"],job=row["job"],control=row["control"])
    if root:=row.get("root"):
        first_target=root["t"]-row["views"][0]["begin"]
        assert 0<first_target<len(phase)
        episode["matched_decision"]={**root,"target_frame":first_target,
                                     "arm":"straight" if row.get("witness") else "turn"}
    return episode


def pack(episode_files,asset,store,audit_report=None):
    manifest_path=store/"manifest.json"
    assert not manifest_path.exists() or not json.loads(manifest_path.read_text())["complete"],store
    store.mkdir(parents=True,exist_ok=True)
    shards=[];stack=[];bytes_held=0;num=0;transitions=0
    split_counts=Counter()
    lineage=defaultdict(set)
    audited=Counter()
    lengths={}
    episode_plan_hashes={}

    def flush():
        nonlocal stack,bytes_held
        if not stack:return
        path=store/f"shard-{len(shards):06d}.pt"
        torch.save({"format":"d4mj_episode_store_v1","episodes":stack},path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
        with path.open("rb") as f:digest=file_digest(f,"sha256").hexdigest()
        shards.append(dict(file=path.name,sha256=digest,episodes=len(stack),transitions=sum(len(x["actions_taken"]) for x in stack)))
        stack=[];bytes_held=0
        if len(shards)%5==0: print("shards packed",len(shards),flush=True)

    for file in episode_files:
        with file.open("rb") as f:
            digest=file_digest(f,"sha256").hexdigest()
        episode_plan_hashes[file.name]=digest
        train_input=False
        for row in records(file):
            if row["split"]=="train" and audit_report is None:
                raise ValueError("TRAIN requires a passing exposure and provenance audit")
            if row["split"]=="train" and not train_input:
                train_input=True
                assert audit_report["validation_scale"]==1 and audit_report["episode_sha256"][file.name]==digest
            lineage[row["seed"]].add(row["split"])
            assert len(lineage[row["seed"]])==1,(row["seed"],lineage[row["seed"]])
            e=field(row,asset)
            length=len(e["actions_taken"])
            num+=1;transitions+=length
            assert e["episode_id"] not in lengths
            lengths[e["episode_id"]]=length
            split_counts[e["split"]]+=1
            if row.get("witness"):audited["byte_equal_fork_anchors"]+=1
            stack.append(e)
            bytes_held+=len(e["observations"])
            if bytes_held>=SHARD_BYTES:flush()
    flush()
    manifest={"format":"d4mj_episode_store_v1","kind":"pacman_support_v4","complete":False,
        "episodes":num,"transitions":transitions,"observations":transitions+num,"codec":"zlib6_packed",
        "k_updates_per_frame":6,"frame":[288,224,3],"actions":["none","up","left","down","right"],
        "engine_revision":"7407174c1d6a38be8cd230577489e39e0873145b","split_counts":dict(split_counts),
        "episode_plan_sha256":episode_plan_hashes,"monitor_fraction":0.0,"shards":shards}
    temp=store/"manifest.part"
    temp.write_text(json.dumps(manifest,indent=2)+"\n")
    temp.replace(manifest_path)
    split=D.load_split({"data":{"corpus":str(store.relative_to(D.ROOT)),"monitor_fraction":0}})
    assert {k:len(group) for k,group in split.items() if group}==dict(split_counts)
    assert {e.key:e.T for group in split.values() for e in group}==lengths
    for name,group in split.items():
        if not group:continue
        streams=D.Streams(group,2,8,24077)
        for steps in (64,256):
            slab=streams.next(steps)
            assert slab["frames"].shape==(2,8+steps,288,288,3) and slab["valid"][:,8:].all(),name
            assert (slab["prev_action"][slab["first"]]==-1).all(),name
            del slab
    verification=dict(audited,episodes=num,observations=transitions+num,parent_families=len(lineage),
                      shards=len(shards),native_stream_checks=list(split_counts))
    if audit_report is not None:
        train_obs=sum(1+e.T for e in split["train"])
        assert train_obs==audit_report["train_observations"]
        assert len(split["train"])==audit_report["train_episodes"]
        manifest["training_coverage_passed"]=True
        (store/"training_coverage.json").write_text(json.dumps(audit_report,indent=2)+"\n")
        options={"data":{"corpus":str(store.relative_to(D.ROOT)),"monitor_fraction":0.0}}
        (store/"loader_options.json").write_text(json.dumps(options,indent=2)+"\n")
    (store/"loader_verification.json").write_text(json.dumps(verification,indent=2)+"\n")
    manifest["complete"]=True
    temp.write_text(json.dumps(manifest,indent=2)+"\n")
    temp.replace(manifest_path)
    print(verification,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode_files",nargs="+",type=Path)
    p.add_argument("--assets",required=True)
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--audit",type=Path)
    a=p.parse_args()
    report=json.loads(a.audit.read_text()) if a.audit is not None else None
    if report is not None and not report["pass"]:
        raise ValueError("The selected corpus missed release coverage gates")
    pack(a.episode_files,Assets(a.assets),a.store.resolve(),report)
