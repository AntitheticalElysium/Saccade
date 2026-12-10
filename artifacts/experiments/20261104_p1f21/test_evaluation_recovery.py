"""Queue recovery semantics; synthetic jobs only, no CUDA, model or metric changes."""
import importlib
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

E = importlib.import_module('artifacts.experiments.20261104_p1f21.evaluation')
R = importlib.import_module('artifacts.experiments.20261104_p1f21.resume_evaluation')


def fixture(tmp_path):
    here = tmp_path/'experiments/current'; here.mkdir(parents=True)
    run = here/'run'; run.mkdir(); ck = run/'ckpt_10.pt'; ck.write_bytes(b'weights')
    (run/'selection.json').write_text(json.dumps(dict(checkpoint_path=str(ck), checkpoint_sha256='selected')))
    (run/'s1').mkdir()
    (run/'s1/results.json').write_text('{"checkpoint_sha256":"selected"}')
    (run/'s1/results.reader.pt').write_bytes(b'reader')
    for folder, slot in [('20261031_learned_fixation_sweep','locus/w1_10'),
                         ('20261031_learned_fixation_sweep','locus/p1f_10'),
                         ('20261101_p1f15','readings/locus/p1f15'),
                         ('20261102_p1f16','readings/locus/p1f16'),
                         ('20261103_p1f2','readings/locus/p1f2')]:
        p=here.parent/folder/(slot+'.npz');p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'reference')
    (here/'readings').mkdir()
    q=[('s1',['fake','s1',str(ck)],False),('uptake',['fake','uptake',str(ck)],True),('m05',['fake','m05',str(ck)],False)]
    status=dict(checkpoint=str(ck),phase='evaluation',steps={
        's1':dict(phase='complete',command=q[0][1]),
        'uptake':dict(phase='running',pid=123,command=q[1][1]),
        'm05':dict(phase='running',command=q[2][1])})
    E.save(here/'readings/STATUS.json',status)
    return here,ck,q


@pytest.mark.parametrize('fails',[False,True])
def test_resume_skips_completed_serialises_and_persists_failure(tmp_path,fails):
    here,ck,q=fixture(tmp_path);calls=[]
    def child(cmd,**kw):
        calls.append((cmd,kw['env']))
        if fails:raise subprocess.CalledProcessError(1,cmd)
    with patch.object(E,'HERE',here),patch.object(E,'commands',return_value=q), \
         patch.object(E,'validate_sources'),patch.object(E.subprocess,'run',side_effect=child):
        if fails:
            with pytest.raises(subprocess.CalledProcessError):E.main(ck,resume=True)
        else:E.main(ck,resume=True)
    state=json.loads((here/'readings/STATUS.json').read_text())
    assert calls[0][0]==q[2][1]
    assert state['steps']['s1']['phase']=='complete'
    if fails:
        assert len(calls)==1 and state['phase']=='failed'
        assert state['steps']['m05']['phase']=='failed'
        assert state['steps']['uptake']['phase']=='interrupted'
    else:
        assert calls[1][0]==['nice','-n','10',*q[1][1]]
        assert calls[1][1]['CUDA_VISIBLE_DEVICES']==''
        assert state['phase']=='complete'
        assert all(s['phase']=='complete' for s in state['steps'].values())


def test_resume_rejects_changed_completed_output(tmp_path):
    here,ck,q=fixture(tmp_path)
    (ck.parent/'s1/results.json').write_text('{"checkpoint_sha256":"other weights"}')
    state=json.loads((here/'readings/STATUS.json').read_text())
    with patch.object(E,'HERE',here),pytest.raises(RuntimeError,match='another checkpoint'):
        E.completed_step(state,'s1',q[0][1],ck)


def test_hard_kill_hook_unblocks_followup_with_failed_status(tmp_path):
    here,ck,q=fixture(tmp_path)
    E.save(here/'STATUS.json',dict(phase='evaluation'))
    with patch.object(R,'HERE',here),patch.dict(os.environ,SERVICE_RESULT='oom-kill',EXIT_STATUS='KILL'):
        R.unit_exit()
    for path in (here/'STATUS.json',here/'readings/STATUS.json'):
        assert json.loads(path.read_text())['phase']=='failed'


def test_completed_command_change_is_rejected(tmp_path):
    here,ck,q=fixture(tmp_path)
    state=json.loads((here/'readings/STATUS.json').read_text())
    with patch.object(E,'HERE',here),pytest.raises(RuntimeError,match='command changed'):
        E.completed_step(state,'s1',['different'],ck)


def test_m05_changes_only_object_lifetimes():
    root=Path(__file__).resolve().parents[3]
    relative='artifacts/experiments/20261030_m05_guided_fovea/evaluate.py'
    before=ast.parse(subprocess.check_output(['git','show',f'5bbe2a2c:{relative}'],cwd=root,text=True))
    after=ast.parse((root/relative).read_text())
    def named(tree,name):return next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    class Cleanup(ast.NodeTransformer):
        def visit_Import(self,node):
            return None if all(n.name in ('gc','ctypes') for n in node.names) else node
        def visit_Expr(self,node):
            return None if ast.unparse(node) in ('gc.collect()','ctypes.CDLL(None).malloc_trim(0)') else node
        def visit_Delete(self,node):
            return None if ast.unparse(node)=="del enc['guided']" else node
    a,b=copy.deepcopy(named(before,'main')),copy.deepcopy(named(after,'main'))
    assert ast.dump(a,include_attributes=False)==ast.dump(Cleanup().visit(b),include_attributes=False)
    # Moving entity_counts out of the dict changes no call or argument. Only
    # dead-table cleanup separates it from the preceding retention calculation.
    a,b=copy.deepcopy(named(before,'s1_readings')),copy.deepcopy(named(after,'s1_readings'))
    assignment=next(n for n in b.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=="out['entity_counts']")
    out=next(n.value for n in b.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='out')
    out.keys.append(ast.Constant('entity_counts'));out.values.append(assignment.value);b.body.remove(assignment)
    class Inner(Cleanup):
        def visit_Delete(self,node):return None
    assert ast.dump(Inner().visit(a),include_attributes=False)==ast.dump(Inner().visit(b),include_attributes=False)
