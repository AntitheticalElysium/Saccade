"""Is the canonical place memory (saccade/model.py, 12-03) the trained four-store arm's computation? The same weights,
inputs and random draws go through the experiment's code (20261202_t3_shared_stores, run against today's saccade
package) and the canonical code. PLAN.md: what each reading checks. Readings: run/<mode>.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261203_place_canonical.parity reference | training | context
"""
import copy
import importlib
import json
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]                                  # historical modules read the command line at import

import numpy as np                                       # noqa: E402
import torch                                             # noqa: E402

X = importlib.import_module('artifacts.experiments.20261202_t3_shared_stores.run')
T3 = X.T3
from saccade import data as D, model as M, train as TR   # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'run'
WEIGHTS = X.HERE / 'run/main/model_3000.pt'
DEV, P, STREAMS = T3.DEV, T3.CTX_P, 16
STATE = ('P', 'Wd', 'uid', 'pend_h', 'pend_fix', 'pend_pos', 'pend_ok', 'pend_uid', 'pend_scale')


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(data, indent=1) + '\n')
    print(json.dumps(data)[:3000], flush=True)


def mapped(sd):
    """The experiment's state dict in the canonical names: bank 2s writes store s; every bank keeps its read-in, gate."""
    out = {}
    for k, v in sd.items():
        if not k.startswith('denoiser.t3.'):
            out[k] = v
            continue
        rest = k[len('denoiser.t3.'):]
        if rest == 'code':
            out['denoiser.place.location.W'] = v
            continue
        _, i, name = rest.split('.', 2)
        i = int(i)
        if name == 'gate':
            out[f'denoiser.place.gate.{i}'] = v
        elif name == 'out.weight':
            out[f'denoiser.place.read_in.{i}.weight'] = v
        else:
            assert i % 2 == 0, k
            out[f'denoiser.place.stores.{i // 2}.{name}'] = v
    return out


def canonical(saved, weights):
    """P1.5's recipe plus the canonical memory section, the four-store weights, stage A's location (its W checked
    against the weights' own copy)."""
    cfg = copy.deepcopy(saved['cfg'])
    cfg['memory'] = TR.load_cfg()['memory']
    torch.manual_seed(0)
    model = M.M0(cfg).to(DEV)
    TR.set_location(model, cfg)
    loc = {k: v.clone() for k, v in model.denoiser.place.location.state_dict().items()}
    sd = mapped(weights)
    assert torch.equal(sd['denoiser.place.location.W'].to(DEV), loc['W'])
    sd.update({f'denoiser.place.location.{k}': v for k, v in loc.items()})
    model.load_state_dict(sd)
    return model, cfg


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def compare_terms(a, b):
    return {k: {'a': float(a[k]), 'b': float(b[k]), 'rel': abs(float(a[k]) - float(b[k])) / max(abs(float(b[k])), 1e-30)}
            for k in b}


def compare_states(a, b):
    """Two carried states (the experiment's and the canonical): bit equality and relative difference per field."""
    return {k: {'equal': bool(torch.equal(a[k].to(DEV), b[k].to(DEV))),
                'rel': rel(a[k].to(DEV).double(), b[k].to(DEV).double()) if a[k].is_floating_point() else None}
            for k in STATE}


def routes(packet, supported_e, aligned, unsupported_c, unsupported_e):
    """The experiment's compiled route against the canonical one: (lane, time, world cell, donor cell) rows, the donors'
    phases on the shared rows, and the slots left empty."""
    a = set() if not packet.rows else set(zip(*(np.asarray(z).tolist() for z in (
        packet.coords[0], packet.coords[1], packet.coords[4], packet.coords[3]))))
    b = set() if aligned is None else set(zip(*(z.tolist() for z in (aligned.lane, aligned.time, aligned.dst, aligned.src))))
    phase_gap = None
    if packet.rows and aligned is not None:
        pa = {(l, t, d): p for l, t, d, p in zip(packet.coords[0].tolist(), packet.coords[1].tolist(),
                                                 packet.coords[4].tolist(), packet.phases[packet.group].tolist())}
        pb = {(l, t, d): p for l, t, d, p in zip(aligned.lane.tolist(), aligned.time.tolist(), aligned.dst.tolist(),
                                                 aligned.g_phase[aligned.group].tolist())}
        common = pa.keys() & pb.keys()
        phase_gap = max((max(abs(x - y) for x, y in zip(pa[k], pb[k])) for k in common), default=0.0)
    return {'experiment_rows': len(a), 'canonical_rows': len(b), 'shared': len(a & b), 'donor_phase_max_gap': phase_gap,
            'empty_slots_equal': bool(torch.equal(unsupported_c, unsupported_e)),
            'empty_slots': [int(unsupported_e.sum()), int(unsupported_c.sum())],
            'supported_given_experiment': None if supported_e is None else int(supported_e.sum())}


def positions(chunk, eps, sensor):
    """The canonical sensor's positions for a PosStreams chunk (each valid frame's episode and time)."""
    out = np.zeros((*chunk['valid'].shape, 2), np.int64)
    for b, t in zip(*np.nonzero(chunk['valid'])):
        out[b, t] = D.position(sensor, eps[chunk['ep_index'][b, t]], [chunk['ts'][b, t]])[0]
    return out


def aligned_from(packet):
    """The experiment's compiled route as the canonical Aligned rows."""
    if not packet.rows:
        return None
    lanes, first = np.unique(packet.group_lane, return_index=True)
    ends = list(first[1:]) + [len(packet.group_lane)]
    return M.Aligned(packet.lane, packet.time, packet.dst, packet.src, packet.group,
                     [(int(l), int(a), int(b)) for l, a, b in zip(lanes, first, ends)], packet.group_time, packet.phases)


@contextmanager
def given_route(place, supported, aligned):
    """The canonical memory with the experiment's route and support substituted (everything else its own)."""
    place.route = lambda *a: (supported, aligned)
    try:
        yield
    finally:
        del place.route


def reference():
    """The experiment's code, run against today's saccade package, reproduces its own first logged update from P1.5
    (gates at zero, its fresh memory, the compiled route)."""
    T3.OUT = OUT / 'reference'
    T3.train(updates=1, steps=64, saves=[], install_fn=X.install(4), route_provider=X.SupportedShards(shard=1), label='train')
    new = json.loads((T3.OUT / 'train_log.json').read_text())[0]
    old = json.loads((X.HERE / 'run/main/train_log.json').read_text())[0]
    skip = {'sec_per_update', 'sec_last', 'peak_gib'}
    save('reference', {k: {'logged': old[k], 'now': new[k], 'equal': old[k] == new[k]} for k in old if k not in skip})


def training(updates=4):
    """The training pass at the trained weights, microbatch by microbatch, from the same chunk, incoming world state and
    draws: the experiment's (route compiled ahead, SupportedShards), the experiment again (its own floor), the
    canonical. Each memory path carries its own state from a cold start; the world's carry follows the experiment."""
    saved = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    weights = torch.load(WEIGHTS, map_location='cpu', weights_only=False)['model']
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='parity-', dir=str(OUT)) as scratch:
        model, opt, stream, ctrl, carry, cache, record, micro, _ = T3.build(saved, cfg, scratch, 64, install_fn=X.install(4))
        del opt
        model.load_state_dict(weights)
        model_c, cfg_c = canonical(saved, weights)
        model_c.train()
        model_c.denoiser.checkpoint = model.denoiser.checkpoint
        den, mem, place = model.denoiser, model.denoiser.t3, model_c.denoiser.place
        eps = D.load_split(cfg)['train']
        spos, start = T3.PR.label_positions(eps)
        sensor = cfg_c['memory']['sensor']
        rows_all = np.array_split(np.arange(STREAMS), micro)
        provider = X.SupportedShards(shard=updates)
        provider.prepare(mem, stream, 64, updates, rows_all, spos, start)
        check = D.Streams(eps, STREAMS, P, seed=saved['world_seed'], targets_offsets=D.frame_offsets(eps), sensor=sensor)
        check.load_state(stream.state())
        a, b = copy.deepcopy(stream).next(64), check.next(64)            # the canonical data: same chunk, same positions
        data = {'shared_keys_equal': all(np.array_equal(a[k], b[k]) for k in b if k in a),
                'positions_equal': bool(np.array_equal(b['position'], T3.positions(a, spos, start).cpu().numpy()))}
        state = {k: v.cpu() for k, v in mem.empty(STREAMS).items()}   # on the host, as the run carried it
        state_c, state_g = ({k: v.cpu() for k, v in place.empty(STREAMS, P, DEV).items()} for _ in range(2))   # host
        name_of = mapped({k: k for k in model.state_dict() if k.startswith('denoiser.t3.')})   # canonical -> experiment
        world_seed, base, gen, out = saved['world_seed'], saved['state']['update'], torch.Generator(device=DEV), []
        for u in range(1, updates + 1):
            provider.before_update(u)
            update = base + u
            chunk = stream.next(64)
            ctrl.prepare(chunk, stream)
            pos = T3.positions(chunk, spos, start)
            canon = dict(chunk, position=positions(chunk, eps, sensor))
            boot = TR.bootstrap_rows(cfg, world_seed, update)
            fw = np.random.default_rng([cfg['heads']['forecast']['seed'], world_seed, update]).integers(49, size=(STREAMS, 64))
            for mi, rows in enumerate(rows_all):
                r, view = torch.as_tensor(rows, device=DEV), slice(int(rows[0]), int(rows[-1]) + 1)
                gaze = TR.gaze_rows(ctrl, rows, 64)
                inputs = lambda: (M.carry_rows(carry, rows), cache[rows].clone(), None, cfg, boot[rows], update, fw[rows],
                                  record[rows].clone(), gaze)
                seed = int(1_000_003 * update + 1009 * mi + 17)
                arms, route = {}, None
                for arm in ('experiment', 'repeat', 'canonical', 'given_route'):
                    torch.manual_seed(seed)
                    gen.manual_seed(seed)
                    if arm == 'given_route':
                        with given_route(place, route.native_supported, aligned_from(route)):
                            res = TR.p1_losses(model_c, D.select(canon, rows), *inputs(), {k: v[rows].to(DEV) for k, v in state_g.items()})
                        m_, new = model_c, res[-1]
                    elif arm == 'canonical':
                        rows_c = {k: v[rows].to(DEV) for k, v in state_c.items()}
                        c_run = place.run(rows_c, *(torch.as_tensor(canon[k][rows], device=DEV) for k in ('position', 'ts')),
                                          torch.as_tensor(chunk['fixation'][rows], device=DEV),
                                          torch.as_tensor(chunk['episode'][rows], device=DEV),
                                          torch.as_tensor(chunk['valid'][rows], device=DEV), P)
                        res = TR.p1_losses(model_c, D.select(canon, rows), *inputs(), rows_c)
                        m_, new = model_c, res[-1]
                    else:
                        dest = {k: v[view].clone() for k, v in state.items()}
                        mem.run = None
                        route = provider.lookup(chunk, rows) if arm == 'experiment' else route
                        den.t3_ctx = {'pos': pos[r], 'state': {k: v[view].to(DEV) for k, v in state.items()}, 'gen': gen,
                                      'to_host': True, 'profile_section': nullcontext, 'carry_destination': dest,
                                      'route': route}
                        res = TR.p1_losses(model, D.select(chunk, rows), *inputs())
                        m_, new = model, dest
                        e_run = den.t3_ctx['run']
                    terms = res[0]
                    m_.zero_grad(set_to_none=True)
                    ((m_.harmoniser(TR.groups(terms)) + terms['noise']) / micro).backward()
                    grads = {name_of.get(n, n) if m_ is model_c else n: p.grad.detach().cpu()
                             for n, p in m_.named_parameters() if p.grad is not None}
                    m_.zero_grad(set_to_none=True)
                    arms[arm] = ({k: v.detach() for k, v in terms.items()}, grads,
                                 {k: v.detach().cpu() for k, v in new.items()}, (None, res[1], res[2].detach(), res[3].detach()))
                    del res, terms
                    if m_ is model:
                        mem.run, den.t3_ctx = None, None
                    torch.cuda.empty_cache()
                (te, ge, se, re_), (tr, gr, _, _), (tc, gc, sc_, rc) = arms['experiment'], arms['repeat'], arms['canonical']
                tg, gg, sg, rg = arms['given_route']
                memory = [n for n in ge if n.startswith('denoiser.t3.')]
                world = [n for n in ge if not n.startswith('denoiser.t3.')]
                flat = lambda g, names: torch.cat([g[n].flatten().double() for n in names])
                out.append({'update': u, 'microbatch': mi,
                            'terms_repeat': compare_terms(tr, te), 'terms_canonical': compare_terms(tc, te),
                            'grad_rel_repeat': {'memory': rel(flat(gr, memory), flat(ge, memory)),
                                                'world': rel(flat(gr, world), flat(ge, world))},
                            'grad_rel_canonical': {'memory': rel(flat(gc, memory), flat(ge, memory)),
                                                   'world': rel(flat(gc, world), flat(ge, world)),
                                                   'worst_parameter': max((rel(gc[n], ge[n]), n) for n in ge)},
                            'terms_given_route': compare_terms(tg, te),
                            'grad_rel_given_route': {'memory': rel(flat(gg, memory), flat(ge, memory)),
                                                     'world': rel(flat(gg, world), flat(ge, world)),
                                                     'worst_parameter': max((rel(gg[n], ge[n]), n) for n in ge)},
                            'state_given_route': compare_states(se, sg),
                            'grad_names_equal': sorted(gc) == sorted(ge),
                            'world_outputs_equal': [bool(torch.equal(x, y)) for x, y in
                                                    zip((re_[2], re_[3]), (rc[2], rc[3]))],
                            'state': compare_states(se, sc_),
                            'route': routes(route, getattr(route, 'native_supported', None), c_run.aligned,
                                            c_run.unsupported, e_run['unsupported'])})
                print(json.dumps(out[-1]['terms_given_route']['g1']), out[-1]['grad_rel_given_route'], out[-1]['route'], flush=True)
                M.place_put(state_c, rows, sc_)
                M.place_put(state_g, rows, sg)
                for k, v in se.items():
                    state[k][view] = v
                M.carry_put(carry, rows, re_[1])
                cache[rows], record[rows] = re_[2], re_[3]
                del arms, te, ge, se, re_, tr, gr, tc, gc, sc_, rc, tg, gg, sg, rg
            ctrl.learn(int(chunk['valid'][:, P:].sum()))
    save('training', {'data': data, 'microbatches': out})


def context(chunks=4):
    """The context-role pass (life, dreams, the monitor: decision 6 item 5) on the DEV evaluator's streams: the
    experiment's high-signal writer (T3.context_pass with Grouped(context=True)) against place_context, the same inputs
    and draws; every frame's reads at every layer, the route and the carried state."""
    model, cfg, saved = T3.load(WEIGHTS, install_fn=X.install(4, context=True))
    weights = torch.load(WEIGHTS, map_location='cpu', weights_only=False)['model']
    model_c, cfg_c = canonical(saved, weights)
    model_c.eval()
    model_c.gaze_forecast = None
    den, mem, place = model.denoiser, model.denoiser.t3, model_c.denoiser.place
    E_ = T3.CFG['eval']
    eps = [e for e in D.load_split(cfg)['dev'] if e.T >= 256]
    eps = [eps[i] for i in np.random.default_rng(E_['seed']).choice(len(eps), size=E_['episodes'], replace=False)]
    streams = T3.PR.PosStreams(eps, STREAMS, P, seed=E_['seed'], targets_offsets=D.frame_offsets(eps))
    spos, start = T3.AU.parts_from_dev(eps)
    sensor = cfg_c['memory']['sensor']
    micro = cfg['data']['accumulate_at_64']
    carry, cache = model.belief.initial(STREAMS, DEV), torch.zeros_like(saved['cache'], device=DEV)
    record = model.record.zero(STREAMS, DEV)
    state, state_c, state_g = mem.empty(STREAMS), place.empty(STREAMS, P, DEV), place.empty(STREAMS, P, DEV)
    gen, base, got, out = torch.Generator(device=DEV), saved['state']['update'], {}, []

    def experiment(den_, x0, prev_action, memory, fix, episode, valid, *a, **kw):
        ctx = den_.t3_eval
        run = T3.context_pass(den_, x0, prev_action, memory, fix, episode, valid, ctx['pos'], ctx['state'], None, gen,
                              grad=False)
        got['e'] = run
        mem.run = None
        return torch.zeros_like(valid, dtype=torch.float32)

    def canonical_pass(den_, x0, prev_action, memory, fix, episode, valid, *a, **kw):
        got['c'] = M.place_context(den_, x0, prev_action, memory, fix, episode, valid,
                                   place.run(got['state'], got['pos'], got['ts'], fix, episode, valid, P), cfg_c, gen)
        return torch.zeros_like(valid, dtype=torch.float32)

    prev = M.shortcut_loss
    for u in range(1, chunks + 1):
        chunk = streams.next(64)
        pos = T3.positions(chunk, spos, start)
        canon = dict(chunk, position=positions(chunk, eps, sensor))
        assert np.array_equal(canon['position'], pos.cpu().numpy())
        boot = TR.bootstrap_rows(cfg, saved['world_seed'], base + u)
        for mi, rows in enumerate(np.array_split(np.arange(STREAMS), micro)):
            r, view = torch.as_tensor(rows, device=DEV), slice(int(rows[0]), int(rows[-1]) + 1)
            seed = int(1_000_003 * u + 1009 * mi + 17)
            den.t3_eval = {'pos': pos[r], 'state': {k: v[view] for k, v in state.items()}, 'score': False, 'u': u, 'mi': mi,
                           'foreign': None, 'ep': chunk['ep_index'][rows], 'ts': chunk['ts'][rows]}
            got.update(state={k: v[rows] for k, v in state_c.items()}, pos=torch.as_tensor(canon['position'][rows], device=DEV),
                       ts=torch.as_tensor(chunk['ts'][rows], device=DEV))
            outs = {}
            for arm, fn, m_, ch in (('e', experiment, model, chunk), ('c', canonical_pass, model_c, canon),
                                    ('g', canonical_pass, model_c, canon)):
                gen.manual_seed(seed)
                M.shortcut_loss = fn
                if arm == 'g':                                           # the experiment's route and support, given
                    got['c_plain'], got['state'] = got['c'], {k: v[rows] for k, v in state_g.items()}
                    world = place.location.world
                    sup = torch.as_tensor(chunk['valid'][rows], device=DEV) & ~(got['e']['unsupported'][..., :T3.M.N] & world).any(-1)
                try:
                    with torch.no_grad(), (given_route(place, sup, aligned_from(got['e']['complete_route'])) if arm == 'g'
                                           else nullcontext()):
                        outs[arm] = TR.p1_losses(m_, D.select(ch, rows), M.carry_rows(carry, rows), cache[rows].clone(), None,
                                                 cfg, boot[rows], base + u, None, record[rows].clone(), None)
                finally:
                    M.shortcut_loss = prev
            e, c, gr_ = got['e'], got['c_plain'], got['c']
            B = len(rows)
            reads = [(e['reads'][i][B], c.reads[i // place.share]) for i in range(8)]
            new_c, new_g = c.next_state(), gr_.next_state()
            given = [(e['reads'][i][B], gr_.reads[i // place.share]) for i in range(8)]
            out.append({'chunk': u, 'microbatch': mi,
                        'reads_equal': [bool(torch.equal(a, b)) for a, b in reads],
                        'reads_rel': [rel(b, a) for a, b in reads],
                        'reads_max_abs': [float((a.float() - b.float()).abs().max()) for a, b in reads],
                        'state': compare_states(e['new_state'], new_c),
                        'given_route_reads_equal': [bool(torch.equal(a, b)) for a, b in given],
                        'given_route_reads_max_abs': [float((a.float() - b.float()).abs().max()) for a, b in given],
                        'given_route_empty_slots_equal': bool(torch.equal(gr_.unsupported, e['unsupported'])),
                        'given_route_state': compare_states(e['new_state'], new_g),
                        'route': routes(e['complete_route'], None, c.aligned, c.unsupported, e['unsupported'])})
            print(out[-1]['given_route_reads_max_abs'], out[-1]['given_route_empty_slots_equal'], out[-1]['route'], flush=True)
            T3.put_state(state, view, e['new_state'])
            M.place_put(state_c, rows, new_c)
            M.place_put(state_g, rows, new_g)
            M.carry_put(carry, rows, outs['e'][1])
            cache[rows], record[rows] = outs['e'][2], outs['e'][3]
    save('context', {'chunks': out})


if __name__ == '__main__':
    {'reference': reference, 'training': training, 'context': context}[ARGS[0]]()
