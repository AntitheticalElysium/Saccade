"""Check actor recovery by independent heatmaps on shared recorded observations."""
from .confirm import *
from .ghost import Heatmap
from .online import MODE
from .bench import distance

def add(rows,model,tokens,cut):
    idx=torch.arange(len(tokens))[:,None]+torch.arange(-2,1)
    preds=[model(tokens[i]) for i in idx.clamp_min(0).split(96)]
    logits,offsets=[torch.cat(z) for z in zip(*preds)]
    prob,cell=logits.softmax(-1)[...,:81].max(-1)
    xy=32*(torch.stack([cell%9,cell//9],-1)+offsets.gather(-2,cell[...,None,None].expand(-1,-1,1,2)).squeeze(-2))
    result=[]
    for n,row in enumerate(rows):
        ghosts=list(row["ghosts"])
        if row["phase"]!=1 and not row["frightened"]:
            for k,g in enumerate(ghosts):
                if g is None and prob[n,k]>=cut:
                    ghosts[k]=tuple(xy[n,k].tolist())
        result.append({**row,"ghosts":ghosts})
    return result


def compare_group(reader,nets,label,k,models):
    data=torch.load(OUT/f"{label}{k}.pt",map_location="cpu",weights_only=False)
    if label=="dream":
        data["pair"]=torch.load(OUT/f"long{k}.pt",weights_only=True)["pair"]
    score(data,reader,*nets)
    result={}
    for name in ("base",*models):
        timeline=data["rows"] if name=="base" else add(data["rows"],models[name],data["p"],.6)
        out=variant(MODE,dict(data,rows=timeline),reader)
        result[name]=tracks(out,None,data["truth"] if label=="real" else None,data["phase"])
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    nets=models()
    readers={}
    for name in ("current","temporal","corrupt"):
        state=torch.load(OUT/f"{name}_ghost.pt",weights_only=True,map_location="cpu")
        net=Heatmap(state["steps"])
        net.load_state_dict(state["params"])
        readers[name]=net.eval()
    report={}
    for label in ("real","dream"):
        report[label]={}
        for k in range(10):
            report[label][k]=compare_group(reader,nets,label,k,readers)
            print(label,k,flush=True)
        (OUT/"recovery.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
