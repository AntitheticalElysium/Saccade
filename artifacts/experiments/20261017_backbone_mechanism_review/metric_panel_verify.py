"""Compare the saved panel with original pure-data function bodies, CPU/mmap.

Extracting the functions avoids importing training/inference modules. No model
is constructed, fitted or called. The original `_panel` body is executed intact.
"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import metric_cpu as M


def functions(path,names,namespace):
    parsed=ast.parse(path.read_text())
    nodes=[x for x in parsed.body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace


def main():
    torch.set_num_threads(2)
    ns=functions(M.LAYOUT_SOURCE,{'layout','shift_of','sources'},dict(torch=torch,SH=M.SHIFTS))
    oa=SimpleNamespace(**{n:ns[n] for n in ['layout','shift_of','sources']},DIAG=M.DEFAULT_DIAG)
    source=functions(M.LEGACY,{'_panel'},dict(torch=torch,json=json,OA=oa,EV=SimpleNamespace(OUT=M.DEFAULT_SPLIT.parent)))
    load=torch.load
    def mmap_load(*args,**kwargs):
        kwargs.setdefault('map_location','cpu');kwargs.setdefault('mmap',True)
        return load(*args,**kwargs)
    torch.load=mmap_load
    try:pairs,frames,labels=source['_panel']()
    finally:torch.load=load
    panel=load(M.DEFAULT_OUT/'panel.pt',map_location='cpu',mmap=True,weights_only=False)
    assert len(pairs)==len(panel['pair_indices'])
    for i,(fr,src,mask) in enumerate(pairs):
        assert torch.equal(fr,panel['frames'][panel['pair_indices'][i]])
        assert torch.equal(src,panel['pair_sources'][i])
        assert torch.equal(mask,panel['pair_mask'][i])
    assert torch.equal(frames,panel['frames'][panel['static_indices']])
    y=torch.stack([torch.stack([lab[0],lab[1]],-1) for lab in labels])
    group=torch.stack([lab[2] for lab in labels])
    assert torch.equal(y,panel['static_labels'])
    assert torch.equal(group,panel['content_groups'])
    result=dict(actual_pairs=len(pairs),actual_static_frames=len(frames),
                exact_pair_pixels_sources_masks=True,exact_static_pixels_labels_coarsegroups=True,
                no_model_calls=True,original_function_bodies_executed=True,
                source_sha256={str(x):M.sha256(x) for x in [Path(__file__),M.LEGACY,M.LAYOUT_SOURCE]})
    (M.DEFAULT_OUT/'metric_panel_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
