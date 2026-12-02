"""Verify the checkpointed writer against the same graph without recomputation."""

import json

import torch

from .train import HERE, M, P, T3, OnePass


def main():
    source = T3.OUT/'model_3000.pt'
    model, cfg, _ = T3.load(source, lambda m, c: T3.install(m, c, memory_factory=OnePass))
    model.train()
    den = model.denoiser
    bank = den.t3
    width = 29
    rows = 2
    device = T3.DEV
    gen = torch.Generator(device=device).manual_seed(17393)
    rand = lambda *shape: torch.randn(*shape, device=device, generator=gen)
    x = (rand(rows, width, M.N, 16).tanh(), rand(rows, width, M.G, 64).tanh(), rand(rows, width, 8).tanh())
    memory = (rand(rows, width, den.K, den.W), model.record.zero(rows, device)[:, None].expand(-1,width,-1,-1))
    pa = torch.zeros(rows, width, device=device, dtype=torch.long)
    fix = torch.full((rows, width, 2), 4, device=device, dtype=torch.long)
    ep = torch.arange(rows, device=device)[:,None].expand(-1,width)
    valid = torch.ones_like(ep,dtype=torch.bool)
    pos = rand(rows, width, 2).cumsum(1)
    sc = cfg['edm']['shortcut']
    boot = torch.ones(rows, device=device, dtype=torch.bool)
    levels = [M.shortcut_levels((rows,width),sc['k_max'],boot,device,gen) for _ in range(2)]
    epsilon = tuple(rand(*p.shape) for p in x)

    def replay(checked, seq, bf16=True):
        model.zero_grad(set_to_none=True)
        den.checkpoint = checked
        ctx = {'state':bank.empty(rows),'pos':pos}
        begin = len(P.LAYERS)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
            loss = bank.shortcut_pass(M.t3_inner,den,ctx,seq,pa,memory,fix,ep,valid,sc,boot,
                                      True,levels=levels,noise=epsilon)
        loss[:,T3.CTX_P:].mean().backward()
        assert len(P.LAYERS) - begin == len(bank.banks)
        state = ctx['run']['new_state']
        expected = 0.1 + 0.9 * levels[0][0][:, width-T3.CTX_P-bank.window:].float() / sc['k_max']
        torch.testing.assert_close(state['pend_scale'], expected.cpu(), rtol=0, atol=2e-7)
        gradients = {name: p.grad.detach().clone() for name,p in den.named_parameters() if p.grad is not None}
        assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0 for p in bank.parameters())
        return loss.detach(), gradients, state

    with torch.no_grad(), T3.TR.autocast(device, cfg):
        original = [b.gate.detach().clone() for b in bank.banks]
        for b in bank.banks:
            b.gate.zero_()
        den.checkpoint = False
        baseline = M.t3_inner(den,x,pa,memory,fix,ep,valid,sc,boot,True,levels=levels,noise=epsilon)
        ctx = {'state':bank.empty(rows),'pos':pos}
        dormant = bank.shortcut_pass(M.t3_inner,den,ctx,x,pa,memory,fix,ep,valid,sc,boot,
                                     True,levels=levels,noise=epsilon)
        torch.testing.assert_close(dormant,baseline,rtol=0,atol=0)
        for b, g in zip(bank.banks, original):
            b.gate.copy_(g)
    direct, gd, sd = replay(False,x)
    recomputed, gr, sr = replay(True,x)
    torch.testing.assert_close(recomputed, direct, rtol=0, atol=0)
    assert gd.keys() == gr.keys()
    diffs = {k: (float((gd[k]-gr[k]).abs().max()),
                 float((gd[k]-gr[k]).norm() / gd[k].norm().clamp(min=1e-8))) for k in gd}
    maxima = max(a for a,b in diffs.values())
    print('checkpoint gradient deltas', sorted(diffs.items(),key=lambda row: row[1][1],reverse=True)[:12], flush=True)
    bank_relative = max(b for k,(a,b) in diffs.items() if k.startswith('t3.'))
    all_relative = (sum(float((gd[k]-gr[k]).square().sum()) for k in gd) /
                    sum(float(gd[k].square().sum()) for k in gd))**0.5
    bank_absolute = max(a for k,(a,b) in diffs.items() if k.startswith('t3.'))
    assert all_relative < 0.008
    for key in sd:
        torch.testing.assert_close(sd[key],sr[key],rtol=0,atol=0,msg=key)
    altered = tuple(torch.cat([a[:, :22], -a[:, 22:]],1) for a in x)
    changed, _, _ = replay(True,altered)
    torch.testing.assert_close(changed[:, :22], recomputed[:, :22], rtol=0, atol=0)
    bank.layer = lambda *args: P.TimedMemory.layer(bank, *args)
    torch.backends.cuda.matmul.allow_tf32 = False
    fp_direct, fp_gd, _ = replay(False,x,False)
    fp_checkpoint, fp_gr, _ = replay(True,x,False)
    torch.testing.assert_close(fp_direct, fp_checkpoint, atol=0, rtol=0)
    fp_error = max(float((fp_gd[k]-fp_gr[k]).abs().max()) for k in fp_gd)
    for name in fp_gd:
        torch.testing.assert_close(fp_gd[name], fp_gr[name], atol=2e-6, rtol=1e-3, msg=name)
    report = dict(identical_loss=True, identical_carry=True, causal=True, zero_gate_native_loss_exact=True,
                  max_gradient_difference=maxima, bank_parameter_gradients=sum(1 for _ in bank.parameters()),
                  max_bank_relative_l2=bank_relative, max_bank_absolute=bank_absolute,
                  total_relative_l2=all_relative, fp32_max_gradient_difference=fp_error,
                  solves_per_call=len(bank.banks), all_bootstrap=True)
    (HERE/'parity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
