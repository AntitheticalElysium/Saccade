"""Read actual historical sources and reconstruct their initial parameter draws."""
import hashlib
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PATHS = ("saccade/model.py", "saccade/train.py", "saccade/data.py", "saccade/m0.yaml")


def git(*args):
    return subprocess.check_output(["git", *args])


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def resolve(rev, name, expected):
    checked = set()
    candidates = [rev]+git("log","--all","--format=%H","--",name).decode().splitlines()
    for c in candidates:
        if c in checked:
            continue
        checked.add(c)
        try:
            blob = git("show",f"{c}:{name}")
        except subprocess.CalledProcessError:
            continue
        if sha(blob) == expected:
            return c, blob
    return None, None


def archived_module(module, blob):
    mod = types.ModuleType(module)
    sys.modules[module] = mod
    mod.__file__ = f"{module}.py"
    exec(compile(blob,mod.__file__,"exec"),mod.__dict__)
    return mod


def model_init(module, blob, cfg, seed):
    mod = archived_module(module, blob)
    torch.manual_seed(seed)
    return mod.M0(cfg).state_dict()


def dictdiff(a,b,p=""):
    if isinstance(a,dict) and isinstance(b,dict):
        return {k:v for kk in sorted(a.keys()|b.keys()) for k,v in dictdiff(a.get(kk),b.get(kk),p+kk+".").items()}
    return {p[:-1]:[str(v) if isinstance(v,float) and not math.isfinite(v) else v for v in (a,b)]} if a!=b else {}


def main():
    output={}
    inits=[]
    cks=[]
    for arm,d in (("f4","20261106_p1f4"),("hud","20261109_p1_hud_change")):
        run=EXP / d / "run"
        ck=torch.load(run/"ckpt_10.pt",map_location="cpu",mmap=True,weights_only=False)
        cks.append(ck)
        rev=ck["provenance"]["git_commit"]
        info={"recorded_revision":rev,"resolved_files":{},"update1":json.loads((run/"log.jsonl").open().readline())}
        for name,h in ck["provenance"]["source_sha256"].items():
            found,blob=resolve(rev,name,h)
            info["resolved_files"][name]={"matching_revision":found,"expected_sha256":h}
            if name=="saccade/model.py" and blob is not None:
                inits.append(model_init("old_"+arm,blob,ck["cfg"],ck["world_seed"]))
        output[arm]=info
    a,b=cks
    output["config_diff"]=dictdiff(a["cfg"],b["cfg"])
    output["chooser_config_equal"]=a["fixation_controller"]["config"]==b["fixation_controller"]["config"]
    if len(inits)==2:
        x,y=inits
        common=x.keys()&y.keys()
        groups={}
        for k in sorted(common):
            dest=groups.setdefault(k.split(".")[0],{"equal":0,"unequal":0,"shape":0,"unequal_names":[]})
            if x[k].shape!=y[k].shape:
                dest["shape"]+=1
            elif torch.equal(x[k],y[k]):
                dest["equal"]+=1
            else:
                dest["unequal"]+=1
                dest["unequal_names"].append(k)
        output["seeded_initialization"]=groups
        output["names_only_f4"]=sorted(x.keys()-y.keys())
        output["names_only_hud"]=sorted(y.keys()-x.keys())
    (HERE/"PROVENANCE.json").write_text(json.dumps(output,indent=2,default=str)+"\n")
    print(json.dumps(output,indent=1,default=str),flush=True)


if __name__=="__main__":
    main()
