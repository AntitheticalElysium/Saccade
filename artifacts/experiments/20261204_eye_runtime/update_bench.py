"""Run the actual pilot world optimizer with the selected eye implementation."""
import argparse
import importlib
import sys

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
B=importlib.import_module("artifacts.experiments.20261204_eye_runtime.bench")
T,R=B.T,B.R


def run(variant,output):
    T.OUT=B.OUT/(output or f"update_{variant}")
    T.UPDATES=5
    if variant!="native":
        graph=None

        def adapt(model,cfg,chunk,data,obs,carry,belief,record,u,head,update,smoke):
            nonlocal graph
            if variant=="graph" and graph is None:
                graph=R.GraphedEye(model,cfg,head)
            return B.rollout(model,cfg,chunk,carry,belief,record,u,head,update,variant,
                             graph=graph,training_inputs=(data,obs))

        T.live_looks=adapt
    T.run("learned",False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("native","layout","graph"))
    p.add_argument("--output",help="fresh output name for a timing repeat")
    a=p.parse_args(ARGS)
    run(a.mode,a.output)
