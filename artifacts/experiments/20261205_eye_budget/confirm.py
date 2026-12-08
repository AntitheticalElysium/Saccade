"""Lock validation-selected gaze updates before measuring own-history performance."""
import json

import torch

from .live_steps import DEV, L, OUT, S, V


def candidate(path,base):
    state=torch.load(path,map_location=DEV,weights_only=True)
    if "parts" not in state:
        return L.load_head(path)
    h=V.Head(len(base.mean))
    pair=[V.Head(len(base.mean)).net for _ in state["parts"]]
    for layer,weights in zip(pair,state["parts"]):
        layer.load_state_dict(weights)
    h.net=S.Split(*pair)
    h.mean,h.std,h.scale=(state[k] for k in ("mean","std","scale"))
    return h


def main():
    torch.set_num_threads(2)
    val=json.loads((OUT/"live_val.json").read_text())
    parts=OUT/"components_val.json"
    if parts.exists():
        val.update(json.loads(parts.read_text()))
    good=[k for k,(image,reward) in val.items() if image>=0 and reward>=0]
    default="4_0.0002_0.5_4"
    if good:
        best=max(good,key=lambda k:val[k][1])
    else:
        best=max(val,key=lambda k:min(val[k][0]*100,val[k][1]))
    choices=list(dict.fromkeys((default,best)))
    (OUT/"selection.json").write_text(json.dumps(dict(choices=choices,qualified_on_val=good),indent=2)+"\n")
    model,cfg,teacher=V.load_world("mature")
    heads=[L.load_head(L.B.OUT/"head_120501.pt"),L.load_head(L.OUT/"head_49_49_120501.pt")]
    heads.extend(candidate(OUT/f"live_{k}.pt",heads[-1]) for k in choices)
    panels=list(S.holdout(cfg))
    S.OUT=OUT
    S.evaluate(model,cfg,teacher,heads,["original","bootstrap",*choices],panels=lambda _:panels,stem="live_closed")


if __name__=="__main__":
    main()
