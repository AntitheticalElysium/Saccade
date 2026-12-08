"""Time the unchanged optimizer loop with the chosen exact rollout."""
import argparse
import importlib
from pathlib import Path
import sys

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
B=importlib.import_module("artifacts.experiments.20261204_eye_runtime.bench")
T=B.T
OUT=Path(__file__).resolve().parent/"run"


def run(mode,output=None):
    T.OUT=OUT/(output or mode)
    T.UPDATES=7
    if mode!="chooser":
        graph=None

        def look(model,cfg,chunk,data,obs,carry,belief,record,u,head,update,smoke):
            nonlocal graph
            if graph is None:
                graph=B.graph_for(mode,model,cfg,head)
            return B.rollout(model,cfg,chunk,carry,belief,record,u,head,update,mode,
                             graph=graph,training_inputs=(data,obs))

        T.live_looks=look
    T.run("chooser" if mode=="chooser" else "learned",False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("chooser","graph","resident","foreach","masked_graph","pruned_graph"))
    ap.add_argument("--output")
    a=ap.parse_args(ARGS)
    run(a.mode,a.output)
