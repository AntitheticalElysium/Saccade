"""CPU mathematical/source checks for H3's floor and rank statistic; not a learned-model experiment."""
import ast,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
from saccade import model as M

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def model_moments(mu,scale):
    pix=torch.arange(256,dtype=torch.uint8)
    y=pix.float()/127.5-1
    pr=(-M.pixel_nll(torch.full((256,),mu),torch.full((256,),math.log(scale)),pix)).exp().double()
    assert abs(float(pr.sum())-1)<2e-6
    mean=float((pr*y).sum());var=float((pr*(y-mean)**2).sum())
    return {'parent_variance':math.pi**2*scale**2/3,'observed_pixel_mean':mean,'observed_pixel_variance':var,'mass':float(pr.sum())}


def main():
    torch.set_num_threads(2)
    fits=[]
    for mu in (0.,.1):
        pix=torch.tensor([153],dtype=torch.uint8) # exact normalized target .2, repeated deterministically
        target=float(pix.float()/127.5-1)
        def objective(ls):return float(M.pixel_nll(torch.tensor([mu]),torch.tensor([ls]),pix).mean())
        opt=minimize_scalar(objective,bounds=(-6,1),method='bounded',options={'xatol':1e-7})
        s=math.exp(float(opt.x));mse=(target-mu)**2;v=math.pi**2*s*s/3
        assert mse>0 and v>mse and mse-v<0
        fits.append({'target':target,'predictive_mean':mu,'true_conditional_noise_variance':0.,'mse':mse,
                     'nll_optimal_scale':s,'h3_subtracted_parent_variance':v,'h3_excess':mse-v,
                     'variance_to_error_ratio':v/mse,'native_nll':float(opt.fun)})
    cases={f'mu{m}_s{s}':model_moments(m,s) for m,s in ((0.,.1),(0.,1.),(.9,.3),(2.,.1))}
    flat=np.ones((2,49));fake_rank=flat.argsort(1).argsort(1).astype(float)
    reported=float(np.corrcoef(fake_rank[0],fake_rank[1])[0,1]);assert abs(reported-1)<1e-12
    average=rankdata(flat,method='average',axis=1);assert np.std(average)==0
    src=ROOT/'artifacts/experiments/20261031_learned_fixation_sweep/selection.py'
    tree=ast.parse(src.read_text());mainfn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    prior_if=next(n for n in ast.walk(mainfn) if isinstance(n,ast.If) and ast.unparse(n.test)=="'priority' in stats")
    evaluate=next(n for n in prior_if.body if isinstance(n,ast.With))
    class FakePriority:
        def __call__(self,X,idx):return torch.zeros(len(idx),49)
    env={'torch':torch,'stats':{'priority':FakePriority()},'E_all':{},'eval_idx':torch.arange(300)}
    failure=None
    try:exec(compile(ast.Module(body=[evaluate],type_ignores=[]),str(src),'exec'),env)
    except KeyError as e:failure=str(e)
    assert failure=="'priority'",failure
    fixed={'torch':torch,'stats':{'priority':FakePriority()},'E_all':{},'eval_idx':torch.arange(300)}
    exec("priority = stats.pop('priority')\nwith torch.no_grad():\n    pred = torch.cat([priority(E_all,b).cpu() for b in eval_idx.split(256)]).numpy()",fixed)
    assert fixed['pred'].shape==(300,49)
    z={'scope':'Exact native pixel-likelihood calculations and logical diagnostics; no H3 run, no claim about its eventual trained performance.',
       'selection_source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
       'native_pixel_model_sha256':hashlib.sha256((ROOT/'saccade/model.py').read_bytes()).hexdigest(),
       'deterministic_wrong_mean_scale_fits':fits,'parent_vs_observed_variance':cases,
       'flat_ranking':{'code_reported_correlation':reported,'correct_average_rank_standard_deviation':float(np.std(average)),
                       'correct_correlation':'undefined: both rows are constant, no ranking information'},
       'full_evaluation_blocker':{'scope':'Exact main-function AST with a fake CPU priority head and 300 evaluation rows.',
           'evaluation_batches':2,'exception':'KeyError: '+failure,'source_fragment':ast.unparse(evaluate),
           'pop_once_fix_cpu_shape':list(fixed['pred'].shape)},
       'gaussian_scale_identity':'With a fixed imperfect mean, Gaussian residual NLL has optimum variance = conditional variance + squared mean bias.'}
    (HERE/'checks.json').write_text(json.dumps(z,indent=2)+'\n');print(json.dumps(z,indent=2))


if __name__=='__main__':main()
