"""Synthetic process and neural architecture; all computations explicitly CPU."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ALPHA = np.array([.08, .02], dtype=np.float64)
BETA = np.array([.02, .08], dtype=np.float64)
LAGS = np.array([1, 2, 4, 8])
SEEDS = (11, 29, 47)
ARMS = ('multi64', 'next64', 'multi1')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def generate(n, seed):
    rng = np.random.default_rng(seed)
    regime = rng.integers(2, size=n, dtype=np.int8)
    state = np.empty((n, 72), dtype=np.int8)
    state[:, 0] = rng.integers(2, size=n, dtype=np.int8)
    for t in range(1, 72):
        state[:, t] = state[:, t-1] ^ (rng.random(n) < ALPHA[regime])
    observed = state ^ (rng.random(state.shape) < BETA[regime, None])
    return observed.astype(np.int8), state, regime


def posterior(observed):
    """Evaluation-only filter: P(regime, last hidden state | observed history)."""
    p = np.full((len(observed), 2, 2), .25, dtype=np.float64)
    for obs in observed.T:
        p = (1 - ALPHA[None, :, None])*p + ALPHA[None, :, None]*p[..., ::-1]
        match = obs[:, None, None] == np.arange(2)[None, None, :]
        p *= np.where(match, 1-BETA[None, :, None], BETA[None, :, None])
        p /= p.sum((1, 2), keepdims=True)
    return p


def oracle_forecasts(p):
    signed = p[..., 1] - p[..., 0]
    return np.stack([.5 + .5 * (signed * (1-2*BETA)[None] *
                               (1-2*ALPHA)[None]**k).sum(1) for k in LAGS], axis=1)


def oracle_joint_logloss(observed):
    p = posterior(observed[:, :64])
    losses = []
    for t in range(64, 72):
        after = (1-ALPHA[None, :, None])*p + ALPHA[None, :, None]*p[..., ::-1]
        x = observed[:, t]
        match = x[:, None, None] == np.arange(2)[None, None, :]
        likelihood = np.where(match, 1-BETA[None, :, None], BETA[None, :, None])
        mass = (after*likelihood).sum((1, 2))
        losses.append(-np.log(mass))
        p = after*likelihood / mass[:, None, None]
    return np.stack(losses, axis=1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 32, batch_first=True)
        self.decoder = nn.Sequential(nn.Linear(36, 32), nn.Tanh(), nn.Linear(32, 1))

    def encode(self, x, h=None):
        _, h = self.gru(x, h)
        return h[0]

    def decode(self, h, query):
        lag = torch.nn.functional.one_hot(query, num_classes=4).to(h.dtype)
        return self.decoder(torch.cat((h, lag), dim=1)).squeeze(-1)

    def forward(self, x, query):
        return self.decode(self.encode(x), query)


def state_sha(state):
    digest = hashlib.sha256()
    for k, v in state.items():
        digest.update(k.encode())
        digest.update(v.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def checks():
    maxerr = 0.
    for obs in itertools.product((0, 1), repeat=4):
        brute = np.zeros((2, 2))
        for r in (0, 1):
            for states in itertools.product((0, 1), repeat=4):
                prob = .25
                for t, (s, x) in enumerate(zip(states, obs)):
                    if t:
                        prob *= ALPHA[r] if s != states[t-1] else 1-ALPHA[r]
                    prob *= BETA[r] if s != x else 1-BETA[r]
                brute[r, states[-1]] += prob
        brute /= brute.sum()
        maxerr = max(maxerr, float(np.abs(brute-posterior(np.array([obs]))[0]).max()))
    assert maxerr < 1e-12
    matrix_errors = []
    for a, b in zip(ALPHA, BETA):
        transition = np.array([[1-a, a], [a, 1-a]])
        signs = np.array([-1., 1.])
        cs = []
        for k in (1, 2, 4, 8):
            exact = .5 * ((signs[:, None] * signs[None]) *
                          np.linalg.matrix_power(transition, k)).sum() * (1-2*b)**2
            matrix_errors.append(abs(exact-(1-2*b)**2 * (1-2*a)**k))
            cs.append(exact)
        assert abs((1-cs[1]/cs[0])/2-a) < 1e-12
        assert abs((1-np.sqrt(cs[0]**2/cs[1]))/2-b) < 1e-12
    # Same last bit but different pasts: the optimum must distinguish them.
    histories = np.array([[0,0,0,1], [0,1,0,1]], dtype=np.int8)
    forecasts = oracle_forecasts(posterior(histories))[:, 0]
    assert abs(forecasts[0]-forecasts[1]) > .05
    return dict(enumeration_maxerr=maxerr, correlation_matrix_maxerr=max(matrix_errors),
                observed_history_witness=histories.tolist(), witness_forecasts=forecasts.tolist(),
                equal_weight_Brier_merge_penalty=float(np.diff(forecasts)[0]**2/4),
                trainable_parameters=sum(v.numel() for v in Predictor().parameters()))


if __name__ == '__main__':
    out = HERE / 'data'
    out.mkdir(exist_ok=True)
    manifest = dict(checks=checks(), splits={})
    for split, n, seed in [('train',131072,2026101921), ('dev',8192,2026101922),
                           ('test',32768,2026101923)]:
        obs, state, regime = generate(n, seed)
        observed_path = out/f'{split}_observed.npy'
        audit_path = out/f'{split}_audit.npz'
        np.save(observed_path, obs)
        np.savez_compressed(audit_path, state=state, regime=regime)
        manifest['splits'][split] = dict(episodes=n, generator_seed=seed,
            observed_sha256=sha(observed_path), audit_sha256=sha(audit_path),
            id_namespace=split, observations_per_episode=72)
    json_write(HERE/'data_manifest.json', manifest)
    print(json.dumps(manifest), flush=True)
