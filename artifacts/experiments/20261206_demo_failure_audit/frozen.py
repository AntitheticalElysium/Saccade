"""CPU diagnosis of v2 visibility, lifecycle transitions and self-fed feedback."""
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.readers import StateReader, ghost_read
from artifacts.pacman_display.world import load_world

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
FIRST = importlib.import_module('artifacts.experiments.20261206_v3_result_audit.first_step')
READER = EXP / '20261205_remake_display/run/display_ghosts.pt'
V2 = EXP / '20261204_ap1_pacman_v2/run/world/ckpt_10.pt'
CPU = torch.device('cpu')


def groups(episodes):
    candidates = {k: [] for k in ('death', 'ready', 'energizer', 'play', 'dying')}
    for i, ep in enumerate(episodes):
        fields = D.episode_fields(ep)
        s = fields['game_state'].numpy()
        r = np.r_[0, fields['rewards'].numpy()]
        tests = {'death': (s[1:] == 2) & (s[:-1] == 0),
                 'ready': (s[1:] == 1) & (s[:-1] == 2),
                 'energizer': (r[1:] % 100 == 50) & (s[1:] == 0) & (s[:-1] == 0),
                 'play': (s[1:] == 0) & (s[:-1] == 0) & (r[1:] == 0),
                 'dying': (s[1:] == 2) & (s[:-1] == 2)}
        for event, mask in tests.items():
            times = np.flatnonzero(mask) + 1
            times = times[(times >= 96) & (times < ep.T)]
            if len(times):
                # Negative phases are read from the latest available real window.
                candidates[event].append((i, int(times[-1] if event == 'dying' else times[len(times)//2])))
    rng = np.random.default_rng(26601)
    return {k: [v[j] for j in rng.choice(len(v), min(24, len(v)), replace=False)] for k, v in candidates.items()}


@torch.inference_mode()
def snapshot(model, cfg, episodes, rows):
    out = {}
    indices = sorted({i for i, _ in rows})
    for i in indices:
        starts = {t for e, t in rows if e == i}
        out.update({(i, t): v for t, v in FIRST.P.warm_game(model, cfg, episodes, i, starts).items()})
    return out


@torch.inference_mode()
def replay(model, cfg, episodes, rows, warms, length, factual_feedback, seed):
    cache, carry, belief, state, _, shapes = FIRST.P.stack_snaps(warms)
    assert not cfg['record'].get('noisy_denoiser')
    denominator = len(rows)
    looks = D.fixation_prior(np.random.default_rng(seed), (denominator, length))
    factual = [[(e, e + 1, q + h, *looks[i, h]) for h in range(length)] for i, (e, q) in enumerate(rows)]
    step = T.tensors(D.gather(episodes, factual), CPU)
    target = model.perception(step['frames'], step['fixation'])
    first = torch.zeros(denominator, 1, dtype=torch.bool)
    rng = torch.Generator().manual_seed(seed)
    guessed, ready, factual_ready = [], [], []
    for t in range(length):
        sel = slice(t, t + 1)
        memory = model.belief.memory(belief), state[:, None]
        action, look = step['prev_action'][:, sel], step['fixation'][:, sel]
        sampled = M.sample(model.denoiser, shapes, action, memory, look, cache, cfg, rng)
        parts = tuple(x[:, sel] for x in target.parts())
        guessed.append(sampled[0][:, 0])
        ready.append(FIRST.P.DIAG.ready_cells(model, belief[:, 0], sampled[0][:, 0], sampled[2][:, 0]))
        factual_ready.append(FIRST.P.DIAG.ready_cells(model, belief[:, 0], parts[0][:, 0], parts[2][:, 0]))
        commit = parts if factual_feedback else sampled
        cache = M.context_pass(model.denoiser, commit, action, memory, look, cache, cfg, rng)
        _, states = model.record.scan(model.record.input(*commit[:2], look), first, state)
        state = states[:, 0]
        embed = model.belief.percept_embed(M.Percept(*commit, look), states)
        outcome = model.outcome.features(belief[:, 0], embed[:, 0])
        reward = model.outcome.sample_reward(outcome, rng)
        done = torch.rand(denominator, generator=rng) > model.outcome.cont_logit(outcome, reward).float().sigmoid()
        if factual_feedback:
            reward, done = step['reward'][:, t], step['terminated'][:, t]
        belief, carry = model.belief(model.belief.tokens(embed, reward[:, None], done[:, None], step['action'][:, sel]), carry)
        belief = belief[:, -1:]
    return torch.stack(guessed, 1), target.p, np.stack(ready, 1), np.stack(factual_ready, 1)


@torch.inference_mode()
def readings(reader, tokens):
    p = tokens.reshape(-1, 81, 16).float()
    parts = [reader.ghosts(x) for x in p.split(128)]
    ghost_parts = [torch.cat(x) for x in zip(*parts)]
    xy, scared = ghost_read(ghost_parts, reader.ghost_thresholds[:4], float(reader.ghost_thresholds[4]))
    status = torch.cat([reader.heads.status(x.flatten(1)) for x in p.split(128)])
    shape = tokens.shape[:2]
    presence = (1 - ghost_parts[0].softmax(-1)[..., -1]).numpy().reshape(*shape, 4)
    return dict(named=xy.isfinite().all(-1).numpy().reshape(*shape, 4),
                ghosts=xy.numpy().reshape(*shape, 4, 2),
                uncertain=((presence > .2) & (presence < .8)),
                frightened=np.array([len(x) for x in scared]).reshape(shape),
                phase=status[:, :6].argmax(-1).numpy().reshape(shape))


def interval(x):
    x = np.asarray(x)
    rng = np.random.default_rng(26679)
    return [float(x.mean()), *np.quantile(x[rng.integers(len(x), size=(4000, len(x)))].mean(1), (.025,.975)).tolist()]


def visibility(reads):
    factual = reads['factual']['named']
    report = {}
    for arm, view in reads.items():
        named = view['named']
        report[arm] = {'first_named_misses': float((~named[:, 0] & factual[:, 0]).sum()/factual[:, 0].sum()),
                       'late_named_misses': float((~named[:, 8:] & factual[:, 8:]).sum()/factual[:, 8:].sum()),
                       'flicker_per_frame': interval((named[:, 1:] != named[:, :-1]).sum(-1).mean(1)),
                       'uncertain_ghost_frame_share': float(view['uncertain'].mean())}
    teacher, self_fed = (reads[x]['named'] for x in ('factual_feedback', 'self_fed'))
    jumps = lambda x: (x[:, 1:] != x[:, :-1]).sum(-1).mean(1)
    report['extra_flicker_from_self_feed'] = interval(jumps(self_fed)-jumps(teacher))
    report['extra_flicker_in_one_step_predictions'] = interval(jumps(teacher)-jumps(factual))
    return report


def main():
    torch.set_num_threads(3)
    FIRST.P.DIAG.DEV = CPU
    reader = StateReader(READER)
    model, cfg = load_world(V2, CPU, reader.world_sha256)
    episodes = D.load_split(cfg)['dev']
    rng = np.random.default_rng(26653)
    roots = []
    for i in rng.permutation(len(episodes)):
        state = D.episode_fields(episodes[i])['game_state'].numpy()
        valid = np.flatnonzero(np.convolve(state == 0, np.ones(32,dtype=int), mode='valid') == 32) + 16
        valid = valid[(valid >= 96) & (valid + 16 <= episodes[i].T)]
        if len(valid): roots.append((int(i),int(rng.choice(valid))))
        if len(roots) == 24: break
    t0 = perf_counter()
    warm = snapshot(model, cfg, episodes, roots)
    read = {k: [] for k in ('factual', 'factual_feedback', 'self_fed')}
    for j in range(0, len(roots), 8):
        rows = roots[j:j+8]
        w = [warm[r] for r in rows]
        teacher = replay(model,cfg,episodes,rows,w,16,True,26654+j)
        dream = replay(model,cfg,episodes,rows,w,16,False,26654+j)
        torch.testing.assert_close(teacher[0][:, 0], dream[0][:, 0], rtol=0, atol=0)
        for k, toks in zip(read, (teacher[1],teacher[0],dream[0])): read[k].append(readings(reader,toks))
    read = {k: {p: np.concatenate([x[p] for x in v]) for p in v[0]} for k, v in read.items()}
    result = {'open_starts': roots, 'ghosts': visibility(read)}
    path = HERE / 'run' / 'frozen_v2.json'
    path.write_text(json.dumps(result, indent=2)+'\n')
    print('ghosts',json.dumps(result['ghosts']),int(perf_counter()-t0),flush=True)
    result['events'] = {}
    for name, rows in groups(episodes).items():
        observations = []
        warm = snapshot(model,cfg,episodes,rows)
        for j in range(0, len(rows), 8):
            span = rows[j:j+8]
            pred, factual, ready, ready_factual = replay(model,cfg,episodes,span,[warm[r] for r in span],1,True,26664+j)
            a,b = readings(reader,pred),readings(reader,factual)
            observations.extend(dict(phase_pred=int(a['phase'][k,0]), phase_factual=int(b['phase'][k,0]),
                        fright_pred=int(a['frightened'][k,0]),fright_factual=int(b['frightened'][k,0]),
                        ready_pred=bool(ready[k,0]),ready_factual=bool(ready_factual[k,0])) for k in range(len(span)))
        result['events'][name] = {'n':len(rows),'rows':rows,'readings':observations}
        path.write_text(json.dumps(result,indent=2)+'\n')
        print(name,len(rows),int(perf_counter()-t0),flush=True)


if __name__ == '__main__':
    main()
