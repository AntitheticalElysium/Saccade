"""Precommitted final reader versus current display on an additional set of recordings."""
from .compare import *
from .online import MODE, OnlineReader
from .samples import T


def models():
    return (load("dense_gru"),[event_models(),event_models("onset"),timing.networks()],
            [trainmodel(n) for n in ("track","robust","dense_track","dense_robust")])


@torch.inference_mode()
def evaluate_folder(folder,reader,nets):
    assert len(list(folder.glob("site*.npz")))==len(json.loads((folder/"cases.json").read_text()))
    cache=folder/"readings.pt"
    if cache.exists():
        sites=torch.load(cache,map_location="cpu",weights_only=False)
    else:
        sites=prepare(folder,reader)
        torch.save(sites,cache)
    for j,s in enumerate(sites):
        if "p" not in s:
            item=np.load(folder/f"site{j:03d}.npz")
            s["p"]=torch.from_numpy(np.concatenate([item["factual"][:20],item["predicted"]]))
        score(s,reader,*nets)
    result=evaluate(sites,reader,["old",MODE],"track")
    (folder/"final.json").write_text(json.dumps(result,indent=2))
    # Check the streaming computation for a selection of real and generated steps.
    stream=OnlineReader(reader,T.SUP/"phase-reader.pt",OUT/"response.pt")
    max_error=0.
    for site in sites[::10]:
        stream.reset()
        output=[]
        for i,frame in enumerate(site["p"]):
            h=site["h"][i-1] if i else None
            g,q=stream.observe(frame,h)
            target=site["event"][i]
            if target is not None and stream.presentation.life.phase==0:
                target=(target+site["onset"][i])/2
            max_error=max(max_error,float(abs(g-site["gru"][i]).max()),abs(target-q) if q is not None else 0.)
            output.append(stream.presentation.step(site["rows"][i],h,site["terminal"] and i==len(site["p"])-1,
                          lambda:site["evidence"][i],g,q))
        offline=variant(MODE,site,reader)
        assert all(a["phase"]==b["phase"] for a,b in zip(output,offline))
    print("streaming maximum probability difference",max_error,flush=True)
    return result


if __name__=="__main__":
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    nets=models()
    evaluate_folder(OUT/"verify",reader,nets)
    evaluate_folder(OUT/"external",reader,nets)
