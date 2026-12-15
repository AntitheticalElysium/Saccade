"""Bounded, CPU-only R58 input-distribution audit; no encoder or learned reader.

TRAIN: first eight native JointSampler B128/T4 draws at seed+1. Diagnosis:
corrected split's first120 FIT roots and all113 TEST roots, context-end plus
alive factual-future steps4/8/12/16. HUD values use exact source renderer PNG
templates, never evaluation-label calibration. Tile/mob labels are unavailable
for TRAIN and are deliberately not inferred from pixels. Episode indices supply
a source-derived light level (default day_length300); stored diagnostic light
labels validate this calculation but are never used to tune it. RGB camera
shift and sleep signatures are explicitly named image-derived measurements.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from d4mj.config import load_recipe
from d4mj.data import EpisodeCorpus, JointSampler, load_episodes

OUT = ROOT / 'artifacts/eda/spatial_bn_audit_v1/distribution.json'
SPLIT = ROOT / 'artifacts/eda/spatial_encoder_v1/split_v2.json'
CORPUS = [ROOT / 'artifacts/craftax_expert_store_v1', ROOT / 'artifacts/craftax_support_v2']
RECIPE = ROOT / 'd4mj/recipes/lewm_mamba_raw.json'
ASSETS = ROOT / '.venv/lib/python3.12/site-packages/craftax/craftax_classic/assets'
STAT_NAMES = ('health', 'food', 'drink', 'energy')
SHIFTS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(x):
    x = torch.as_tensor(x).double().flatten()
    if not len(x):
        return None
    return dict(n=len(x), mean=float(x.mean()), std=float(x.std(unbiased=False)),
                quantiles={str(q): float(x.quantile(q)) for q in (0., .1, .25, .5, .75, .9, 1.)})


def light_at(step):
    # game_logic.calculate_light_level; episode starts at timestep0 and defaults day_length300.
    return 1 - torch.cos(torch.pi * ((step.double() / 300) % 1 + .3)).abs().pow(3)


def png(name, size, clamp_alpha=True):
    raw = np.array(Image.open(ASSETS / name).convert('RGBA'))
    if clamp_alpha:
        raw[..., 3] //= 255
    return np.array(Image.fromarray(raw).resize((size, size), resample=Image.Resampling.NEAREST))


def hud_templates():
    # Matches constants.load_texture and renderer._render_number, without JAX/cache writes.
    result = []
    for name in ('health.png', 'food.png', 'drink.png', 'energy.png'):
        icon = png(name, 5)[..., :3].astype(np.float32)
        each = []
        for value in range(10):
            frame = np.zeros((7, 7, 3), np.float32)
            if value > 0:
                frame[:5, :5] = icon
                number = png(str(value) + '.png', 4)
                alpha = number[..., 3:4].astype(np.float32)
                frame[2:6, 2:6] = frame[2:6, 2:6] * (1-alpha) + number[..., :3] * alpha
            each.append(frame.astype(np.uint8))
        result.append(np.stack(each))
    return np.stack(result)


def decode_hud(frames, templates):
    values, counts = [], []
    for column in range(4):
        patch = frames[:, 49:56, column*7:(column+1)*7].numpy()
        match = (patch[:, None] == templates[column][None]).reshape(len(frames), 10, -1).all(-1)
        count = match.sum(-1)
        counts.append(dict(unique=int((count == 1).sum()), missing=int((count == 0).sum()), ambiguous=int((count > 1).sum())))
        value = match.argmax(-1)
        value[count != 1] = -1
        values.append(torch.from_numpy(value.copy()))
    return torch.stack(values, -1), dict(zip(STAT_NAMES, counts))


def pixels(frames):
    x = frames[:, :49].float() / 255
    lum = (x * torch.tensor([.299, .587, .114])).sum(-1)
    rgb_means = x.mean((1, 2))
    sleep_signature_share = ((frames[:, :49, :, 0] == frames[:, :49, :, 1]) &
                             (frames[:, :49, :, 2].int() - frames[:, :49, :, 0].int() == 8)).float().mean((1, 2))
    return dict(map_luminance_per_frame=stats(lum.mean((1, 2))),
                map_luminance_spatial_std_per_frame=stats(lum.std((1, 2), unbiased=False)),
                map_rgb_mean={c: stats(rgb_means[:, i]) for i, c in enumerate(('r', 'g', 'b'))},
                map_channel_range_mean_per_frame=stats((x.max(-1).values-x.min(-1).values).mean((1, 2))),
                sleep_rgb_signature_share=stats(sleep_signature_share),
                renderer_sleep_signature_fraction=float((sleep_signature_share >= .99).float().mean())), sleep_signature_share >= .99


def camera_proxy(previous, current, actions):
    """Argmin of mean tile pixel-MAE after five shifts. This is NOT simulator egomotion."""
    if not len(previous):
        return None
    def patch(x):
        return x[:, :49].reshape(-1, 7, 7, 9, 7, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, 63, 147).float()
    a, b = patch(previous), patch(current)
    costs = []
    for dr, dc in SHIFTS:
        dest, src = [], []
        for cell in range(63):
            r, c = divmod(cell, 9)
            if 0 <= r+dr < 7 and 0 <= c+dc < 9:
                source = (r+dr)*9+c+dc
                if cell != 31 and source != 31:
                    dest.append(cell); src.append(source)
        costs.append((b[:, dest] - a[:, src]).abs().mean((-1, -2)))
    costs = torch.stack(costs, -1)
    best = costs.argmin(-1)
    sorted_cost = costs.sort(-1).values
    return dict(pair_count=len(a), interpretation='RGB alignment heuristic, no exact position labels; no calibrated threshold',
                argmin_shift_counts={str(SHIFTS[i]): int((best == i).sum()) for i in range(5)},
                inferred_nonzero_shift_fraction=float((best != 0).float().mean()),
                identity_cost=stats(costs[:, 0]), best_cost=stats(sorted_cost[:, 0]),
                best_vs_second_margin=stats(sorted_cost[:, 1]-sorted_cost[:, 0]),
                incoming_action_counts=dict(sorted(Counter(actions.tolist()).items())))


def summary(frames, steps, hud, hud_checks, vis=None):
    pixel, sleeping = pixels(frames)
    light = light_at(steps)
    out = dict(frames=len(frames), episode_frame_index=stats(steps), pixels=pixel,
               source_derived_light=dict(mean=float(light.mean()), night_lt_0p5=float((light < .5).double().mean()),
                                         bright_ge_0p99=float((light >= .99).double().mean())),
               hud_template_checks=hud_checks,
               shown_hud={name: dict(stats=stats(hud[:, i][hud[:, i] >= 0]),
                                    counts={str(k):int((hud[:, i] == k).sum()) for k in range(10)})
                          for i, name in enumerate(STAT_NAMES)},
               exact_tile_mob_labels_available=vis is not None)
    if vis is not None:
        tiles = vis[:, :1071].reshape(-1, 63, 17).argmax(-1)
        mob = vis[:, 1071:1512].reshape(-1, 63, 7)
        stored_hud = (vis[:, 1512:1516].float() * 9).round().long()
        exact_sleep = vis[:, 1520] > 0
        light_error = (light-vis[:, 1521].double()).abs()
        out['diagnostic_exact_labels'] = dict(tile_class_counts=torch.bincount(tiles.flatten(), minlength=17).tolist(),
            mob_cells_by_channel=(mob > 0).sum((0,1)).tolist(),
            mob_cell_prevalence_by_channel=(mob > 0).float().mean((0,1)).tolist(),
            mob_count_per_frame_by_channel=mob.float().sum(1).mean(0).tolist(),
            sleep_fraction=float(exact_sleep.float().mean()),
            stored_light=stats(vis[:, 1521]),
            light_source_formula_max_abs_vs_stored=float(light_error.max()),
            hud_template_disagreement_by_stat=(hud != stored_hud).sum(0).tolist(),
            sleep_rgb_signature_disagreements=int((sleeping != exact_sleep).sum()))
    return out


def progress_standardized_train(train_frames, train_steps, train_hud, target_steps):
    """Descriptive metadata weighting only. Never calibrates a model or BN statistics."""
    keep = train_steps <= 304
    frames, steps, hud = train_frames[keep], train_steps[keep], train_hud[keep]
    train_bin, target_bin = steps // 32, target_steps // 32
    counts = torch.bincount(train_bin, minlength=10)
    target = torch.bincount(target_bin, minlength=10).double() / len(target_bin)
    unsupported = (counts == 0) & (target > 0)
    if bool(unsupported.any()):
        return dict(available=False, unsupported_target_bins=torch.where(unsupported)[0].tolist())
    weights = target[train_bin] / counts[train_bin]
    weights /= weights.sum()
    rgb = frames[:, :49].float()/255
    lum = (rgb*torch.tensor([.299,.587,.114])).sum(-1).mean((1,2))
    sleep_share = ((frames[:, :49, :, 0] == frames[:, :49, :, 1]) &
                   (frames[:, :49, :, 2].int()-frames[:, :49, :, 0].int() == 8)).float().mean((1,2))
    average = lambda x: float((weights*torch.as_tensor(x).double()).sum())
    return dict(available=True, meaning='TRAIN-only frames reweighted by observed episode-index bins to diagnosis metadata; descriptive only, never applied to BN/readers',
                source_frames=len(steps), bin_width=32, final_bin_includes_288_through_304=True,
                source_bin_counts=counts.tolist(), target_bin_fractions=target.tolist(),
                effective_frame_count=float(1/weights.square().sum()),
                mean_episode_index=average(steps), mean_source_light=average(light_at(steps)),
                mean_map_luminance=average(lum), sleep_rgb_signature_fraction=average(sleep_share >= .99),
                shown_hud_means={name:average(hud[:,i]) for i,name in enumerate(STAT_NAMES)})


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    started = time.time()
    config = load_recipe(RECIPE)
    sources = [load_episodes(p, verify=False) for p in CORPUS]
    corpus = EpisodeCorpus(ep for src in sources for ep in src)
    ep_lookup = {ep.episode_id: ep for ep in corpus}
    sampler = JointSampler(corpus, config, torch.Generator().manual_seed(config.seed+1))
    train_frames, train_steps, train_prev, train_cur, train_actions = [], [], [], [], []
    train_addresses, composition = [], Counter()
    for batch_id in range(8):
        batch = sampler.sample()
        train_frames.append(batch.frames.flatten(0, 1))
        train_steps.append((batch.starts[:, None] + torch.arange(4)).flatten())
        train_prev.append(batch.frames[:, :-1].flatten(0, 1)); train_cur.append(batch.frames[:, 1:].flatten(0, 1))
        train_actions.append(batch.actions.flatten())
        for episode_id, start in zip(batch.episode_ids, batch.starts.tolist()):
            ep = ep_lookup[episode_id]
            kind = 'expert_v1' if episode_id.startswith('expert_v1:') else 'support_v2'
            composition[(kind, str(ep.epsilon))] += 1
            train_addresses.append(dict(batch=batch_id, episode_id=episode_id, start=start, episode_steps=len(ep), epsilon=ep.epsilon))
    tf = torch.cat(train_frames); ts = torch.cat(train_steps)
    template = hud_templates()
    th, tc = decode_hud(tf, template)
    split = json.loads(SPLIT.read_text())
    all_rows = [r for p in sorted((ROOT/'artifacts/eda/diagnosis_futures_v1').glob('seed-*.pt'))
                for r in torch.load(p, map_location='cpu', mmap=True, weights_only=False)]
    result = dict(protocol=__doc__, device='cpu', threads=torch.get_num_threads(),
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__), RECIPE, SPLIT,
            ROOT/'d4mj/data.py', ROOT/'artifacts/collect_support.py', ROOT/'artifacts/collect_support_v2.py',
            ROOT/'artifacts/eda/collect_broad_forks.py', ROOT/'artifacts/experiments/20260926_diagnosis/futures.py',
            ROOT/'artifacts/experiments/20260921_readout_ladder/observe.py']},
        renderer_source_hashes={str(p.relative_to(ROOT)):digest(p) for p in
            [ASSETS.parent/'constants.py', ASSETS.parent/'renderer.py', ASSETS.parent/'game_logic.py',
             ASSETS.parent/'envs/craftax_state.py']},
        hud_asset_hashes={p.name:digest(p) for p in [ASSETS/name for name in
            ['health.png','food.png','drink.png','energy.png']+[str(i)+'.png' for i in range(1,10)]]},
        manifests={str(p.relative_to(ROOT)):dict(sha256=digest(p/'manifest.json'),
                   metadata={k:v for k,v in json.loads((p/'manifest.json').read_text()).items() if k != 'shards'}) for p in CORPUS},
        full_shard_hash_verification=False, sampler_seed=config.seed+1,
        train_addresses=train_addresses,
        train_source_window_counts=[dict(source=k[0], epsilon=k[1], windows=v) for k,v in sorted(composition.items())],
        data_availability=dict(train='Episode stores contain pixels/actions/reward/events/end flags/ID/split/epsilon; no exact tile/mob/sleep/light simulator sidecar.',
             diagnosis='Exact visible labels plus seed/root step and factual action sequence. No absolute player coordinates.',
             light='Source-derived, not independently recorded TRAIN simulator state; default day_length300 and reset timestep0.',
             hud='Exact full-7x7 glyph template match from source PNG assets; no fitted semantic reader or eval-label calibration.',
             camera='Image-derived five-shift heuristic, not simulator motion.',
             collector='TRAIN support_v2 uses epsilon-noisy PPO expert_v2 and expert_v1 is PPO archive; diagnosis uses old BC policy, max320 steps, roots every20 from8.'),
        groups={})
    result['groups']['train_joint_sampler'] = summary(tf, ts, th, tc)
    result['groups']['train_joint_sampler']['sampled_episode_steps'] = stats([a['episode_steps'] for a in train_addresses])
    result['groups']['train_joint_sampler']['camera_rgb_proxy'] = camera_proxy(torch.cat(train_prev), torch.cat(train_cur), torch.cat(train_actions))
    for cutoff in (128, 304):
        m = ts <= cutoff
        if bool(m.any()):
            _, check = decode_hud(tf[m], template)
            result['groups']['train_progress_le_'+str(cutoff)] = summary(tf[m], ts[m], th[m], check)
    for part, root_indices in (('fit', split['fit'][:120]), ('test', split['test'])):
        frames, visible, steps, addresses, prev, cur, acts = [], [], [], [], [], [], []
        for ri in root_indices:
            r = all_rows[ri]
            alive = int((~r['future_dead'][0].bool()).long().cumprod(0).sum())
            for t in (0, 4, 8, 12, 16):
                if t > alive:
                    continue
                frame = r['context'][-1] if t == 0 else r['future_frames'][0, t-1]
                vis = r['root_visible'] if t == 0 else r['future_visible'][0, t-1]
                frames.append(frame); visible.append(vis); steps.append(int(r['step'])+t)
                addresses.append(dict(root_index=ri, seed=int(r['seed']), root_step=int(r['step']), future=0, offset=t))
                if t > 0:
                    prev.append(r['context'][-1] if t == 1 else r['future_frames'][0, t-2])
                    cur.append(frame); acts.append(int(r['future_actions'][t-1]))
        frames, visible, steps = torch.stack(frames), torch.stack(visible), torch.tensor(steps)
        hud, check = decode_hud(frames, template)
        entry = summary(frames, steps, hud, check, visible)
        entry['root_count'] = len(root_indices)
        entry['episode_count'] = len({a['seed'] for a in addresses})
        entry['addresses'] = addresses
        entry['camera_rgb_proxy'] = camera_proxy(torch.stack(prev), torch.stack(cur), torch.tensor(acts))
        entry['progress_standardized_train_reference'] = progress_standardized_train(tf, ts, th, steps)
        result['groups']['diagnosis_'+part] = entry
    result['elapsed_seconds'] = time.time()-started
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({name:dict(frames=g['frames'], progress=g['episode_frame_index']['mean'],
          lum=g['pixels']['map_luminance_per_frame']['mean'],
          sleep_signature=g['pixels']['renderer_sleep_signature_fraction'],
          light=g['source_derived_light'], hud={k:v['stats']['mean'] for k,v in g['shown_hud'].items()})
          for name,g in result['groups'].items()}, indent=2))
    print('saved',OUT,'seconds',round(result['elapsed_seconds'],2),flush=True)


if __name__ == '__main__':
    main()
