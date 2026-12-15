"""Analytic checks that distribution scores reward the intended probability law."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import math,importlib.util
sp=importlib.util.spec_from_file_location('generation_scores',HERE/'score_cpu.py');S=importlib.util.module_from_spec(sp);sp.loader.exec_module(S)
def run():
    torch.set_num_threads(2);errors=[]
    for p in (.02,.1,.5,.9):
        for y in (0.,1.):
            total=0.
            for k in range(9):
                ph=k/8;prob=math.comb(8,k)*p**k*(1-p)**(8-k)
                total+=prob*((ph-y)**2-ph*(1-ph)/7)
            errors.append(abs(total-(p-y)**2))
    assert max(errors)<1e-12
    x=torch.zeros(2,8,3);y=torch.zeros(2,3);assert torch.count_nonzero(S.energy(x,y))==0
    # For a binary count with p=.5, the true mixture strictly beats either collapsed outcome in expected energy.
    true=torch.tensor([[[0.],[1.]]]);z0=torch.zeros(1,2,1);z1=torch.ones(1,2,1)
    def expected(v):return float((S.energy(v,torch.tensor([[0.]]))+S.energy(v,torch.tensor([[1.]])))/2)
    # Enumerate all independent M2 draws from the true binary law; do not use antithetic samples to game the spread term.
    mixture_expected=.25*expected(z0)+.5*expected(true)+.25*expected(z1)
    assert mixture_expected<expected(z0) and mixture_expected<expected(z1)
    result=dict(complete=True,finite_M_Brier_max_error=max(errors),perfect_prediction_ES_zero=True,mixture_beats_collapsed_counts=True,
        source_sha256=pins([Path(__file__),HERE/'score_cpu.py',HERE/'PROTOCOL.md']))
    write(HERE/'metrics.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':run()
