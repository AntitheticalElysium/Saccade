"""Structural actor-integration audit, not an actor training run."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import gc,json,collections
import torch
from shared import ROOT,HERE,OUT,BASE,CORE,CHECKPOINTS,load,write,pins,sha
import paired_model as PM
import transport_model as TM
import pi_model as PI

def run():
    torch.set_num_threads(2);rows={};api=('start','prefill','observe','advance','features','fork','detach_state','repeat_state','state_tensors')
    old=json.loads((ROOT/'artifacts/eda/encoder_recipe_audit_v1/historical_lineage.json').read_text())['checkpoints']
    # D was initialized from a fresh seed7 TWorld; check the inherited readout
    # rather than mistaking an existing, unfitted implementation for no module.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        initial=PM.D.L.TW.TWorld('corrt',None,'fmamba','all',0,False,6)
    initial_readout={k:v.clone() for k,v in initial.state_dict().items() if k.startswith('readout.')}
    del initial
    for name in CORE:
        w=(PM.PairedWorld() if name=='D_parent_ref' else (PI.PIWorld() if name.startswith('pi') else TM.TransportWorld('operator')))
        cp=load(CHECKPOINTS[name]);w.load_state_dict(cp['world']);w.eval()
        actual=sha(CHECKPOINTS[name]);assert actual==old['D_DV16_wrapper' if name=='D_parent_ref' else name]['sha256']
        rows[name]=dict(checkpoint_sha256=actual,native_class=type(w).__name__,parameter_count=sum(p.numel() for p in w.parameters()),
            has_config=hasattr(w,'config'),actor_api_methods={k:callable(getattr(w,k,None)) for k in api},
            policy_reward_continuation_modules=[k for k,_ in w.named_modules() if any(s in k.split('.') for s in ('policy','reward','continuation','value','agent_readout'))],
            inherited_readout=dict(agent_method_present=callable(getattr(w,'agent',None)),module_present=hasattr(w,'readout'),
                parameter_count=sum(v.numel() for v in initial_readout.values()),
                all_tensors_equal_to_scratch_seed7_initialization=all(torch.equal(v,cp['world'][k]) for k,v in initial_readout.items()),
                interpretation='A per-token Linear(state192 + previous-history256)->LayerNorm->GELU readout exists. Its checkpoint tensors are exactly unchanged from scratch initialization; no trained agent readout is established.'),
            BN_modules=sum(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in w.modules()),time_table=list(w.time.shape),
            checkpoint_top_level_keys=list(cp),readout_stage='backbone_full output at t already consumes outgoing action a_t; successor token is a separate generated state')
        del w,cp;gc.collect()
    dataset=ROOT/'artifacts/lewm_m4_canonical/raw/dataset.json';d=json.loads(dataset.read_text());counts=collections.Counter();steps=collections.Counter()
    for ep in d['contract']['audit']['episodes']:
        key=f"{ep['split']}/BCeligible={ep['bc']}";counts[key]+=1;steps[key]+=ep['steps']
    inputs=[HERE/'actor_contract_cpu.py',dataset,ROOT/'d4mj/train.py',ROOT/'d4mj/world_api.py',ROOT/'d4mj/imagination.py',
        ROOT/'d4mj/agent.py',ROOT/'d4mj/actor_critic.py',ROOT/'d4mj/lewm.py',ROOT/'artifacts/experiments/20260921_readout_ladder/spatial.py',ROOT/'artifacts/experiments/20260927_levers/tworld.py',
        ROOT/'artifacts/experiments/20261012_oracle/direct_model.py',ROOT/'artifacts/experiments/20261015_whiteboard/pi_model.py',*CHECKPOINTS.values()]
    write(OUT/'actor_contract.json',dict(worlds=rows,BC_data=dict(episode_counts=dict(counts),steps=dict(steps),
        eligibility='Use TRAIN expert BC-eligible episodes for policy cloning; support-v2 exploration remains dynamics/reward data, not expert action targets'),
        findings=dict(native_adapter_present=False,native_trained_policy_reward_continuation_heads_present=False,
            reusable_libraries=['d4mj.agent.Heads','d4mj.actor_critic.lambda_returns','d4mj.actor_critic.actor_loss','d4mj.actor_critic.critic_loss'],
            missing_integration=['spatial rolling-window WorldAPI adapter','fitting the inherited readout and wiring pre-action policy/value timing',
                'TRAIN-fitted native reward/continuation heads and BC prior','generated-state reward/continuation transfer measurement',
                'paired real-environment BC and actor evaluation']),
        interpretation='Missing research-campaign integration is not a defect in the native world model, and not evidence that actor training cannot work. No canonical gate is bypassed.',
        source_sha256=pins(inputs)))
    print(json.dumps(dict(worlds=rows,BC_TRAIN_episodes=counts['train/BCeligible=True'],BC_TRAIN_steps=steps['train/BCeligible=True'])),flush=True)

if __name__=='__main__':run()
