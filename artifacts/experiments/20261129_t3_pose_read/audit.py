"""CPU audit of T3's trained pose keys and ridge coefficients on the saved DEV requests."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch
from torch.nn import functional as F


T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
HERE = Path(__file__).resolve().parent
OFFSETS = np.stack((T3.KR, T3.KC), -1)


def phase_features(positions, frequencies):
    phase = positions @ frequencies.T
    return np.concatenate([np.cos(phase), np.sin(phase)], -1)


def projected_features(raw, checkpoint, bank):
    def parameter(name):
        return checkpoint[f'denoiser.t3.banks.{bank}.{name}']

    raw = torch.from_numpy(raw).float()
    hidden = F.gelu(F.linear(raw, parameter('phi_k.0.weight'), parameter('phi_k.0.bias')))
    key = F.linear(hidden, parameter('phi_k.2.weight'), parameter('phi_k.2.bias'))
    return F.gelu(F.linear(key, parameter('W1.weight'))).double().numpy()


def slot_map(target_positions, donor_poses):
    delta = target_positions[None] - donor_poses[:, None]
    on_screen = (np.abs(delta) <= [3, 4]).all(-1)
    slots = (delta[..., 0] + 3) * 9 + delta[..., 1] + 4
    return slots.clip(0, T3.MAP - 1), on_screen


def coefficients(features, weights, query_features):
    """One coefficient per pose after pooling the weights of identical-key writes."""
    sqrt_w = np.sqrt(weights)
    weighted = features * sqrt_w[:, None]
    gram = weighted @ weighted.T
    gram.flat[::len(gram) + 1] += T3.CFG['memory']['lambda']
    return sqrt_w[:, None] * cho_solve(cho_factor(gram), weighted @ query_features.T)


def load_panel(update, rows_path=None):
    saved = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', weights_only=False)
    entries = [e for e in T3.D.load_split(saved['cfg'])['dev'] if e.T >= 256]
    cfg = T3.CFG['eval']
    panel = np.random.default_rng(cfg['seed']).choice(len(entries), size=cfg['episodes'], replace=False)
    entries = [entries[i] for i in panel]
    positions, starts = T3.AU.parts_from_dev(entries)
    with np.load(T3.W.S.LABELS / 's0_dev_labels.npz') as labels:
        terrain = labels['s_view'].reshape(-1, T3.MAP)
    data = T3.label_tables(entries, starts, T3.CFG['memory']['window'] + 1, cfg['reach'])
    frames = [positions[s:s + e.T + 1] for s, e in zip(starts, entries)]
    assert all(np.array_equal(p, d['pos']) for p, d in zip(frames, data))
    with np.load(rows_path or T3.OUT / f'eval_update_{update}.npz') as rows:
        return dict(rows), data, starts, terrain


def learned_slots(relative, frequencies, offsets, src_ts, query, cells):
    tgt = relative[query] @ frequencies.T + offsets[cells]
    src = relative[src_ts] @ frequencies.T
    scores = np.cos(tgt[:, None] - (src[:, None] + offsets[None])).mean(-1)
    return scores.argmax(-1), scores


def cosine(poses, query):
    return (poses @ query) / (np.linalg.norm(poses, axis=-1) * np.linalg.norm(query)).clip(1e-12)


def main(update):
    rows, labels, starts, terrain = load_panel(update)
    ckpt = torch.load(T3.OUT / f'model_{update}.pt', map_location='cpu', weights_only=True)['model']
    pose = T3.PL.load()['code']
    assert torch.equal(ckpt['denoiser.t3.code'], pose.W)
    frequencies = pose.W.numpy().astype(np.float64)
    offsets = pose.psi.numpy()[:T3.MAP].astype(np.float64)
    terrain_codes = np.eye(int(terrain.max()) + 1)
    lag = T3.CFG['memory']['window'] + 1
    detail = []
    geometry = []
    for eid in np.unique(rows['ep']):
        lab = labels[eid]
        positions = lab['pos']
        relative = positions - positions[0]
        feature_raw = phase_features(relative, frequencies)
        features = [projected_features(feature_raw, ckpt, i) for i in range(rows['w'].shape[-1])]
        labels_written = terrain_codes[terrain[starts[eid]:starts[eid] + len(positions)].astype(np.int64)]
        has_w = rows['w_ep'] == eid
        order = np.argsort(rows['w_ts'][has_w])
        write_times = rows['w_ts'][has_w][order]
        frame_weights = rows['w'][has_w][order]
        assert np.array_equal(write_times, np.arange(len(write_times))), eid
        query_rows = np.flatnonzero((rows['ep'] == eid) & (rows['count_archived'] > 0))
        for request in query_rows:
            t = int(rows['ts'][request])
            cells = np.flatnonzero(lab['kind'][t] == 2)
            exact = lab['exact_at'][t] >= 0
            count_name = 'count_archived_exact_pose' if exact else 'count_archived_unseen_pose'
            assert len(cells) == rows[count_name][request]
            n = np.searchsorted(write_times, t - lag, side='right')
            assert n > 0
            unique, from_first, by_pose = np.unique(relative[:n], axis=0, return_index=True, return_inverse=True)
            target_positions = relative[t] + OFFSETS[cells]
            slots, on_screen = slot_map(target_positions, unique)
            covered = on_screen.sum(-1)
            dist = np.abs(unique - relative[t]).sum(-1)
            donor = int(np.lexsort((dist, -covered))[0])
            best = on_screen[donor]
            assert on_screen.any(0).all()
            ts_last = lab['last_at'][t, cells]
            src_slot, ok = slot_map(target_positions, relative[ts_last])
            correct_slots = src_slot.diagonal()
            assert ok.diagonal().all() and (ts_last < n).all()
            estimated, sim = learned_slots(relative, frequencies, offsets, ts_last, t, cells)
            donor_ts = np.full(len(cells), from_first[donor])
            estimated_donor, donor_sim = learned_slots(relative, frequencies, offsets, donor_ts, t, cells)
            raw_cos = cosine(feature_raw[from_first], feature_raw[t])
            most_recent = np.zeros(len(unique), np.int64)
            np.maximum.at(most_recent, by_pose, write_times[:n])
            closest_pose = np.lexsort((-most_recent, dist))[0]
            closest_oracle = np.lexsort((-covered, dist))[0]
            geom = {'episode': int(eid), 'frame': t, 'exact': bool(exact), 'cells': len(cells),
                    'best_cover': int(best.sum()), 'near_cover': int(covered[closest_pose]),
                    'near_oracle_cover': int(covered[closest_oracle]),
                    'raw_cover': int(covered[raw_cos.argmax()]), 'learned_slot_hits': int((estimated == correct_slots).sum()),
                    'learned_best_donor_slot_hits': int(((estimated_donor == slots[donor]) & best).sum()),
                    'weakest_supported_donor_cos': float(donor_sim[best].max(-1).min()),
                    'strongest_unsupported_donor_cos': float(donor_sim[~best].max()) if not best.all() else -1.0,
                    'same_site_cos': float(sim[np.arange(len(cells)), correct_slots].mean()),
                    'n_history_poses': len(unique), 'nearest_distance': int(dist.min()),
                    'raw_top_distance': int(dist[raw_cos.argmax()]), 'best_cover_distance': int(dist[donor])}
            geometry.append(geom)
            truth = labels_written[t, cells].argmax(-1)
            inside = np.arange(len(cells))
            idx = np.arange(len(unique))[:, None]
            historical = labels_written[:n]
            flat = historical.reshape(n, -1)
            for bank, phi in enumerate(features):
                w = frame_weights[:n, bank]
                pose_weights = np.bincount(by_pose, weights=w)
                pooled = np.zeros((len(unique), flat.shape[-1]))
                np.add.at(pooled, by_pose, w[:, None] * flat)
                pooled = (pooled / pose_weights[:, None]).reshape(len(unique), T3.MAP, -1)
                key_cos = cosine(phi[from_first], phi[t])
                scale = np.linalg.norm(phi[from_first]) / np.linalg.norm(feature_raw[from_first])
                for description, feat in (('projected', phi), ('phase', feature_raw * scale)):
                    alpha, alpha_donor = coefficients(feat[from_first], pose_weights, feat[[t, from_first[donor]]]).T
                    direct = np.einsum('u,uck->ck', alpha, pooled)
                    from_donor = np.einsum('u,uck->ck', alpha_donor, pooled)
                    # Keep exactly the same signed ridge coefficients. Only read the historical
                    # slot belonging to the queried world cell, discarding donors without it.
                    aligned_mix = np.einsum('uc,uck->ck', alpha[:, None] * on_screen, pooled[idx, slots])
                    hits = {}
                    for name, pred in (('direct', direct[cells]), ('donor_same_slots', from_donor[cells]),
                                       ('donor_aligned', from_donor[slots[donor]]), ('mix_aligned', aligned_mix)):
                        hits[name] = int(((pred.argmax(-1) == truth) & best).sum())
                    abs_alpha = np.abs(alpha)
                    supported_mass = (abs_alpha @ on_screen / abs_alpha.sum().clip(1e-12)).mean()
                    detail.append({**geom, 'bank': bank, 'key': description, 'projected_cover': int(covered[key_cos.argmax()]),
                                   'projected_top_distance': int(dist[key_cos.argmax()]),
                                   'effective_cover': int(covered[abs_alpha.argmax()]),
                                   'effective_top_distance': int(dist[abs_alpha.argmax()]),
                                   'abs_mass_on_cover': float(supported_mass),
                                   'signed_sum': float(alpha.sum()), 'sum_abs': float(abs_alpha.sum()), **hits})
    return summarise(geometry, detail)


def summarise(geometry, detail):
    result = {}
    for exact in (True, False):
        geom = [r for r in geometry if r['exact'] == exact]
        n = sum(r['cells'] for r in geom)
        totals = lambda name, arm: sum(r[name] for r in arm)
        case = {'requests': len(geom), 'episodes': len({r['episode'] for r in geom}), 'cells': n,
                'geometry': {name: totals(name, geom) / n
                             for name in ('best_cover', 'near_cover', 'near_oracle_cover', 'raw_cover', 'learned_slot_hits')},
                'oracle_donor_correspondence': totals('learned_best_donor_slot_hits', geom) / totals('best_cover', geom),
                'max_cosine_supported_min': min(r['weakest_supported_donor_cos'] for r in geom),
                'max_cosine_unsupported_max': max(r['strongest_unsupported_donor_cos'] for r in geom),
                'matching_slot_cos': totals('same_site_cos', geom) / len(geom),
                'p50_p90_pose_distances': {name: np.quantile([r[name] for r in geom], [0.5, 0.9]).tolist()
                                           for name in ('nearest_distance', 'raw_top_distance', 'best_cover_distance')}}
        for key in ('projected', 'phase'):
            all_banks = [r for r in detail if r['exact'] == exact and r['key'] == key]
            by_bank = []
            for bank in sorted({r['bank'] for r in all_banks}):
                arm = [r for r in all_banks if r['bank'] == bank]
                covered = totals('best_cover', arm)
                mean = lambda name: totals(name, arm) / len(arm)
                entry = {'bank': bank, 'projected_top_cover': totals('projected_cover', arm) / n,
                         'effective_top_cover': totals('effective_cover', arm) / n,
                         'abs_mass_on_cover': mean('abs_mass_on_cover'),
                         'mean_signed_sum': mean('signed_sum'), 'mean_sum_abs': mean('sum_abs'),
                         'p50_projected_top_distance': float(np.median([r['projected_top_distance'] for r in arm])),
                         'p50_effective_top_distance': float(np.median([r['effective_top_distance'] for r in arm]))}
                for name in ('direct', 'donor_same_slots', 'donor_aligned', 'mix_aligned'):
                    entry[name] = totals(name, arm) / covered
                by_bank.append(entry)
            case[key] = by_bank
        projected = [r for r in detail if r['exact'] == exact and r['key'] == 'projected']
        case['episode_bootstrap'] = bootstrap(projected)
        result['exact' if exact else 'unwritten'] = case
    return result


def bootstrap(rows):
    episodes, lookup = np.unique([r['episode'] for r in rows], return_inverse=True)
    draw = np.random.default_rng(291126).integers(len(episodes), size=(6000, len(episodes)))
    pooled = lambda key: np.bincount(lookup, weights=[r[key] for r in rows])
    count = pooled('best_cover')
    base = pooled('direct')
    out = {}
    for name in ('donor_same_slots', 'donor_aligned', 'mix_aligned'):
        total = pooled(name)
        win = total - base
        est = win.sum() / count.sum()
        ci = np.quantile(win[draw].sum(1) / count[draw].sum(1), [0.025, 0.975])
        out[name + '_minus_direct'] = [float(est), *ci.tolist()]
    win = pooled('donor_aligned') - pooled('donor_same_slots')
    ci = np.quantile(win[draw].sum(1) / count[draw].sum(1), [0.025, 0.975])
    out['donor_aligned_minus_same_slots'] = [float(win.sum() / count.sum()), *ci.tolist()]
    return out


def training_mix():
    """Count exposure in the corpus used for training, before stream sampling."""
    saved = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', weights_only=False)
    train = T3.D.load_split(saved['cfg'])['train']
    with np.load(T3.W.S.LABELS / 's0_train_labels.npz') as raw:
        keys = {(int(sh), int(sl)): i for i, (sh, sl) in enumerate(zip(raw['ep_shard'], raw['ep_slot']))}
        starts = np.r_[0, np.cumsum(raw['ep_T'] + 1)]
        positions = raw['s_pos']
    result = dict(episodes=len(train), frames=0, archived=0, archived_exact=0, archived_unwritten=0)
    reach = T3.CFG['eval']['reach']
    lag = T3.CFG['memory']['window'] + 1
    for episode in train:
        e = keys[episode.shard, episode.slot]
        pos = positions[starts[e]:starts[e + 1]]
        t = np.arange(len(pos))
        screen = pos[:, None] + OFFSETS[None]
        on_map = ((screen >= 0) & (screen < 64)).all(-1)
        addr = (screen[..., 0] * 64 + screen[..., 1])[on_map]
        when = np.broadcast_to(t[:, None], on_map.shape)[on_map]
        order = np.argsort(addr * len(t) + when)
        addr, when = addr[order], when[order]
        observed = np.diff(addr) == 0
        archived = observed & (np.diff(when) > reach)
        first_pose = np.full(64 * 64, len(t), dtype=np.int64)
        camera = pos[:, 0] * 64 + pos[:, 1]
        np.minimum.at(first_pose, camera, t)
        exact = first_pose[camera] + lag <= t
        past = int(archived.sum())
        n_exact = int(exact[when[1:][archived]].sum())
        result['frames'] += len(t)
        result['archived'] += past
        result['archived_exact'] += n_exact
        result['archived_unwritten'] += past - n_exact
    result['archived_unwritten_share_map_cells'] = result['archived_unwritten'] / (T3.MAP * result['frames'])
    return result


if __name__ == '__main__':
    setting = sys.argv[1] if len(sys.argv) > 1 else '3000'
    if setting == 'train_mix':
        result, dest = training_mix(), HERE / 'training_mix.json'
    else:
        step = int(setting)
        result, dest = main(step), HERE / f'key_audit_{step}.json'
    dest.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
