"""Enumerate every deterministic 1-bit encoder of S,N1,N2. No neural fit."""
import itertools,json,math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def entropy(mass):
    p=np.asarray(mass);p=p[p>0]
    return float(-(p*np.log2(p)).sum())


def main():
    inputs=list(itertools.product((0,1),repeat=3));future=inputs
    joint=np.zeros((8,8))
    for i,(s,n1,n2) in enumerate(inputs):
        for j,(sp,m1,m2) in enumerate(future):
            if (n1,n2)==(m1,m2):joint[i,j]=.125*(.9 if s==sp else .1)
    assert abs(joint.sum()-1)<1e-12
    rows=[]
    for mapping in itertools.product((0,1),repeat=8):
        yz=np.zeros((2,8))
        for i,z in enumerate(mapping):yz[z]+=joint[i]
        hz=entropy(yz.sum(1));joint_loss=entropy(yz.ravel())-hz
        marginal_loss=0.;decision=0.
        for coord in range(3):
            part=np.zeros((2,2))
            for j,y in enumerate(future):part[:,y[coord]]+=yz[:,j]
            marginal_loss+=entropy(part.ravel())-hz
            if coord==0:decision=float(part.max(1).sum())
        rows.append(dict(mapping=mapping,joint_future_entropy=joint_loss,
            sum_marginal_future_entropy=marginal_loss,optimal_guess_success=decision))
    result={'enumerated_deterministic_encoders':len(rows),'proof_not_neural_training':True}
    for metric in ('joint_future_entropy','sum_marginal_future_entropy'):
        best=min(r[metric] for r in rows);winners=[r for r in rows if abs(r[metric]-best)<1e-12]
        result[metric]=dict(optimum_bits=best,global_optima=len(winners),
            decision_successes=sorted({round(r['optimal_guess_success'],12) for r in winners}),
            example_mapping=winners[0]['mapping'])
        assert abs(best-2)<1e-12
        assert all(abs(r['optimal_guess_success']-.5)<1e-12 for r in winners)
    keep_signal=next(r for r in rows if list(r['mapping'])==[x[0] for x in inputs])
    result['keep_signal']=keep_signal
    assert abs(keep_signal['optimal_guess_success']-.9)<1e-12
    result['invalid_view_collapse']={'observation': 'fair physical bit',
        'invalid_invariance':'encode(0)=encode(1)',
        'best_guess_with_bit':1.,'best_guess_after_invariance':.5}
    (HERE/'exact_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
