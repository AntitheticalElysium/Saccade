"""User-steered fifth comparison: logistic scale-weighted TSP, faithful reconstruction."""
import importlib
import json
import torch

F = importlib.import_module('artifacts.experiments.20261031_grounding_loss_review.followup.forks')
original = F.losses


def losses(model, chunk, carry, cache, targets, cfg, arm):
    captured = []
    h = model.pixels.register_forward_hook(lambda m, x, y: captured.append(y))
    try:
        terms, carry, cache = original(model, chunk, carry, cache, targets, cfg, 'MM')
    finally:
        h.remove()
    if arm == 'BM':
        mu, scale = captured[0]
        P = cfg['data']['context_prefix']
        pix = F.M.cell_pixels(F.M.crop(torch.as_tensor(chunk['frames'][:,P:],device=F.DEV),
                                       torch.as_tensor(chunk['fixation'][:,P:],device=F.DEV)))
        terms['tsp'] = (scale.float().clamp(min=-7).exp().detach()
                        *F.M.pixel_nll(mu, scale.detach(), pix)).mean()
    return terms, carry, cache


if __name__ == '__main__':
    torch.set_num_threads(4)
    F.losses = losses
    F.run('BM', 256)
    p = F.HERE/'BM/identity.json'
    ident = json.loads(p.read_text())
    ident['beta_adaptation'] = 'stopgrad(logistic scale) * discretized logistic NLL; Gaussian beta=0.5 analogue, not Gaussian loss'
    ident['beta_wrapper_sha256'] = F.TR.file_sha256(__file__)
    p.write_text(json.dumps(ident, indent=2))
