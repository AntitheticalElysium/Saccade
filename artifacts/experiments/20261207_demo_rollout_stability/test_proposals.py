"""Check proposal batching, the fine-pass boundary and the native random stream."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from saccade import model as M

from .proposals import Proposals
from .viewer import qualified_eye


class Denoiser:
    def __init__(self):
        self.k_max=8
        self.out=[torch.nn.Identity()]
        self.calls=[]

    def step(self,x,code,action,memory,fix,cache,keep=None):
        self.calls.append(len(x[0]))
        return (self.out[0](x[0]*.25),x[1]*.5,x[2]*.25), []

    def glimpse_step(self,g,code,action,fix,cache,kept):
        self.calls.append(len(g))
        return g*.5


def setup():
    shapes=[(81,3),(9,4),(4,)]
    cfg={"edm":{"shortcut":{"k_max":8,"context_signal":7},"sampler":{"steps":4}},
         "perception":{"periphery":{"tanh_clamp":3.}}}
    action=torch.ones(1,1,dtype=torch.long)
    mem=torch.zeros(1,1,3,3),torch.zeros(1,1,81,4)
    fix=torch.ones(1,1,2,dtype=torch.long)
    return shapes,action,mem,fix,{"kv":[],"t":0},cfg


class ProposalTest(unittest.TestCase):
    def test_one_proposal_matches_native_sample_bit_for_bit(self):
        args=setup()
        src,dst=[torch.Generator().manual_seed(1337) for _ in range(2)]
        alt=Proposals(None,1,torch.device("cpu"),1337,correlation=0.)
        for _ in range(3):
            wanted=M.sample(Denoiser(),*args,src)
            have=alt.sample(Denoiser(),*args,dst)
            for a,b in zip(wanted,have,strict=True):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            self.assertTrue(torch.equal(src.get_state(),dst.get_state()))

    def test_only_selected_frame_enters_the_fine_sampler(self):
        class Last:
            def select(self,p,h,command):
                self.selected=p[-1:].clone()
                return len(p)-1

        args=setup()
        model=Denoiser()
        g=torch.Generator().manual_seed(1557)
        ref=torch.Generator().manual_seed(1557)
        M.sample(Denoiser(),*args,ref)
        judge=Last()
        alt=Proposals(judge,4,torch.device("cpu"),1557)
        calls=[]

        def choose(p,v):
            calls.append(p.clone())
            return args[3]

        (p,fine,lighting),fix=alt.sample(model,*args,g,choose=choose)
        self.assertEqual(model.calls,[4]*4+[1]*4)
        self.assertEqual(len(calls),1)
        self.assertEqual(len(fine),1)
        torch.testing.assert_close(p,judge.selected,atol=0,rtol=0)
        torch.testing.assert_close(p,calls[0],atol=0,rtol=0)
        self.assertTrue(torch.equal(g.get_state(),ref.get_state()))

    def test_extra_null_lane_cannot_be_selected_or_committed(self):
        class Checked:
            def support(self,p):
                assert len(p)==2
                return torch.ones(1,1,81,1)

            def select(self,p,h,command):
                assert len(p)==len(h)==4 and command==1
                return 3

        model=Denoiser()
        trial=Proposals(Checked(),4,torch.device("cpu"),179,branch_guidance=.75)
        trial.command=1
        result=trial.sample(model,*setup(),torch.Generator().manual_seed(179))
        self.assertEqual(model.calls,[5]*4+[1]*4)
        self.assertEqual([len(t) for t in result],[1,1,1])

    def test_viewer_selects_only_the_exact_qualified_candidate(self):
        with TemporaryDirectory() as folder:
            checkpoint=Path(folder)/"checkpoint.pt"
            empty=torch.zeros(2)
            eye=dict(candidate={"query":torch.ones(2)},published={"query":empty},version=12,
                     mean=empty,std=torch.ones(2),settings={"temperature":.125})
            torch.save(dict(state={"frames":500},fixation_controller=eye),checkpoint)
            report=checkpoint.with_name("eye_qualification.jsonl")
            row=dict(accepted=True,frames=500,version=11,fraction_tested=.8)
            report.write_text(json.dumps(row)+"\n")
            with self.assertRaisesRegex(ValueError,"exact version"):
                qualified_eye(checkpoint)
            row["version"]=12
            report.write_text(json.dumps(row)+"\n")
            chosen,*_,fraction=qualified_eye(checkpoint)
            torch.testing.assert_close(chosen["query"],eye["candidate"]["query"])
            self.assertEqual(fraction,.8)


if __name__=="__main__":
    unittest.main()
