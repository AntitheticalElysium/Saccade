"""CPU logical checks of the exact chooser branch in the reviewed, changing source. Not a learned-model trial."""
import ast,hashlib,json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
SOURCE=ROOT/'artifacts/experiments/20261031_learned_fixation_sweep/selection.py'


def main():
    code=SOURCE.read_text();module=ast.parse(code)
    fn=next(x for x in module.body if isinstance(x,ast.FunctionDef) and x.name=='train')
    loop=next(x for x in fn.body if isinstance(x,ast.For) and any(isinstance(y,ast.If) and ast.unparse(y.test)=="arm == 'need'" for y in x.body))
    branch=next(x for x in loop.body if isinstance(x,ast.If) and ast.unparse(x.test)=="arm == 'need'")
    text=ast.unparse(branch);exec_code=compile(ast.Module(body=[branch],type_ignores=[]),str(SOURCE),'exec')
    def choose(arm,need,student,reference,coin=None):
        n=len(need)
        def loss_all(*args):return reference if args[0]=='reference' else student
        env={'arm':arm,'X':{'need':need},'idx':torch.arange(n),'DEV':'cpu','coin':torch.zeros(n,dtype=torch.bool) if coin is None else coin,
             'w':torch.arange(n)%49,'torch':torch,'loss_all':loss_all,'tsp':'student','pixd':None,'il':('reference',None),
             'mode':'sr','cfg':{},'ema':None}
        exec(exec_code,env)
        return env['w']
    n=10000;need=torch.ones(n,49);loss=torch.ones(n,49)
    gen=torch.Generator().manual_seed(611220);coin=torch.rand(n,generator=gen)<.2
    tied=choose('need',need,loss,loss,coin)
    # Same source branch, with all learnability scores negative. Window 1 is the high-need, MORE learnable one.
    need=torch.ones(1,49);need[0,1]=5
    student=torch.ones(1,49);ref=student+.03;ref[0,0]=1.02;ref[0,1]=1.01
    plain=choose('learnability',need,student,ref);product=choose('need_learnability',need,student,ref)
    assert plain.item()==1 and product.item()==0
    # Removing absolute scale does not make an uninformed, nonzero contingency map uniform.
    c=torch.zeros(49);c[12]=1e-9;norm=1+c/c.mean().clamp(min=1e-12)
    rows=np.load(ROOT/'artifacts/eda/s0/s0_train400_labels.npz');off=np.r_[0,np.cumsum(rows['ep_T'])]
    actions=np.concatenate([rows['t_action'][off[e]:off[e+1]] for e in range(0,400,2)])
    early=sum(min(7,int(rows['ep_T'][e])) for e in range(0,400,2))
    # Separate population counterexample: curator chooses f=Y except for an epsilon-uniform draw.
    # Y is unseen under the intended pre-outcome contract; a passive crop has no causal effect on Y.
    joint=np.zeros((2,2));epsilon=.2
    for y in (0,1):
        for f in (0,1):joint[y,f]=.5*((1-epsilon)*int(f==y)+epsilon/2)
    observational=joint[1,1]/joint[:,1].sum()
    assert abs(observational-.9)<1e-12
    out={'scope':'Exact AST chooser branch on synthetic CPU tensors, not performance on the learned world.',
         'source_sha256':hashlib.sha256(code.encode()).hexdigest(),'source_branch':text,
         'tied_need':{'draws':n,'uniform_floor':.2,'first_window_fraction':float((tied==0).float().mean()),'expected_fraction':.8+.2/49},
         'signed_product':{'plain_learnability_choice':int(plain),'need_product_choice':int(product),
                           'window01_need':need[0,:2].tolist(),'window01_learnability':(student-ref)[0,:2].tolist()},
         'tiny_contingency':{'raw_max':float(c.max()),'normalized_max':float(norm.max()),'normalized_mean':float(norm.mean())},
         'retrospective_selection_counterexample':{'scope':'Separate exact population construction, not a measured H/P1-F2 effect.',
             'exploration_floor':epsilon,'logged_reward_probability_at_query1':float(observational),'passive_query_truth':.5},
         'fit_corpus':{'frames':len(actions),'noop_frames':int((actions==0).sum()),'noop_fraction':float((actions==0).mean()),
                       'before_eight_frame_context':early,'early_fraction':early/len(actions)}}
    (HERE/'selection_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    (HERE/'selection_branch_snapshot.txt').write_text(text+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='source_branch'},indent=2))


if __name__=='__main__':main()
