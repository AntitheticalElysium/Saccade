"""Read the native fine-prediction path independently of the physical route."""
import importlib
import json

import numpy as np
import torch

A = importlib.import_module("artifacts.experiments.20261203_fine_route_need.replay")
M, E, D, C, R, OUT = A.M, A.E, A.D, A.C, A.R, A.OUT
Panel = importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.analyse").Panel


def pair(z):
    return z.expand(2, *z.shape[1:])


def predict(model, cfg, data, obs, rin, rst, b, carry, t, cell, ep_id):
    den = model.denoiser
    w = A.RECENT.S.fixation(cell)
    fix = C.CENTRES[[w]]
    cells = M.window(fix)
    local = int(torch.nonzero(cells[0] == cell)[0, 0])
    px = M.crop(data["frames"][:, t], fix)
    # Only the old visual crop varies. Recurrent context comes from blur.
    gs = E.fovea(model.perception, torch.cat((px,E.blurred_crop(px,model.perception.acuity))))
    blur = M.Percept(obs.p[:, t], gs[1:2], obs.v[:, t], fix)
    emb = model.belief.percept_embed(blur, rst[:, t])
    tok = model.belief.tokens(emb[:, None], *(data[k][:,t:t+1] for k in ("reward","terminated","action")))
    q, _ = model.belief(tok, carry)
    m = pair(model.belief.memory(q[:, 1:2])), pair(rin[:, t+1:t+2])

    k, tc = den.k_max, cfg["edm"]["shortcut"]["context_signal"]
    tau = tc / k
    rng = A.generator(120460 + ep_id)
    noisy = lambda x: x*tau + (1-tau)*torch.randn(x.shape, generator=rng)
    pre = slice(t-8,t)
    src = tuple(noisy(z[:,pre]) for z in obs.parts())
    code = M.shortcut_code(tc,k.bit_length()-1,k)
    cache = A.RECENT.prefix_cache(den,src,torch.full((1,8),code),data["prev_action"][:,pre],
                                  (b[:,pre],rin[:,pre]),obs.fix[:,pre])
    cache = dict(t=cache["t"],kv=[tuple(pair(z) for z in kv) for kv in cache["kv"]])
    # Use independent but branch-shared context noise with identical stream shapes.
    cache = den.commit(cache, den.step((pair(noisy(obs.p[:,t:t+1])),
                                      gs[:,None]*tau + (1-tau)*pair(torch.randn(gs[1:2,None].shape,generator=rng)),
                                      pair(noisy(obs.v[:,t:t+1]))), torch.full((2,1),code),
                                      pair(data["prev_action"][:,t:t+1]),(pair(b[:,t:t+1]),pair(rin[:,t:t+1])),
                                      pair(fix[:,None]),cache)[1])

    target_pixels = M.crop(data["frames"][:,t+1],fix)
    target = E.fovea(model.perception,target_pixels).float()
    pixels = pair(M.cell_pixels(target_pixels))
    real_v = pair(obs.v[:, t+1])
    codes, step, d = M.shortcut_ladder(cfg)
    init = lambda x: pair(torch.randn(x.shape, generator=rng))
    prev = pair(data["prev_action"][:, t+1:t+2])
    fix2 = pair(fix[:, None])
    results = []
    for _ in range(2):
        p = pair(noisy(obs.p[:, t+1:t+2]))
        v = pair(noisy(obs.v[:, t+1:t+2]))
        g = init(gs[1:2,None])
        keep = []
        for i, (s, level) in enumerate(codes):
            ct = torch.full((2,1),M.shortcut_code(s,step,k))
            if i == 0:
                out, _ = den.step((p,g,v),(torch.full((2,1),code),ct),prev,m,fix2,cache,keep)
                value = out[1]
                torch.testing.assert_close(out[0][0],out[0][1],atol=0,rtol=0)
            else:
                value = den.glimpse_step(g,ct,prev,fix2,cache,keep)
            clamp = cfg["perception"]["periphery"]["tanh_clamp"]
            g = g + (value.float().clamp(-clamp,clamp)-g) / (1-level) * d
        lat = (g[:,0]-target).square().mean(-1)
        guess, sigma = model.pixels(model.tsp.reconstruct(g[:,0],real_v,pair(cells)),real_v,pair(cells))
        pixel = M.pixel_nll(guess,sigma,pixels).mean(-1)
        results.append(torch.stack((lat[:,local],pixel[:,local],lat.mean(-1),pixel.mean(-1))))
    return torch.stack(results).mean(0).float().numpy()


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    assert R.DEV.type == "cpu"
    M.FunctionalMamba3.forward = A.PC.REF.mamba3_cpu
    model, cfg = R.load(A.W.PATH, False)
    sub, eps, grids, offsets, _ = E.readout_panel(cfg, False)
    rows = A.RECENT.panel(grids, sub, offsets)
    results = []
    for j, (ep,t,cell) in enumerate(rows):
        rr = np.random.default_rng([120465,ep])
        history = C.CENTRES[rr.integers(49,size=t+2)].numpy()
        data = R.TR.tensors(D.gather(eps, [[(ep,1,i,*history[i]) for i in range(t+2)]]), R.DEV)
        with A.W.amp():
            obs = model.perception(data["frames"],data["fixation"])
            rin, rst = model.record.scan(obs.p,data["first"],model.record.zero(1))
            emb = model.belief.percept_embed(obs,rst)
            tok = model.belief.tokens(emb,*(data[k] for k in ("reward","terminated","action")))
            y, carry = model.belief(tok[:,:2*t],model.belief.initial(1))
            b = model.belief.memory(torch.cat((torch.zeros_like(y[:,:1]),y[:,1::2]),1))
            value = predict(model,cfg,data,obs,rin,rst,b,carry,t,cell,ep)
        results.append(value)
        if j%8==0 or j+1==len(rows):
            print("glimpse",j+1,len(rows),flush=True)
    z = np.stack(results)
    assert np.isfinite(z).all()
    ep = np.array(rows)[:,0]
    p = Panel(ep)
    ans = {k:p.paired(*z[:,i].T, np.ones(len(z),bool)) for i,k in enumerate(
           ("latent_cell","pixels_cell","latent_window","pixels_window"))}
    np.savez(OUT/"glimpse.npz",rows=rows,loss=z)
    (OUT/"glimpse.json").write_text(json.dumps(ans,indent=2)+"\n")
    print(json.dumps(ans,indent=2),flush=True)


if __name__ == "__main__":
    run()
