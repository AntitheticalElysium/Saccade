"""CPU-only exact-pixel sleep-onset coverage on existing replay-labelled TRAIN rows.

No new simulator replay/forks, learned model calls, or sealed-set reads. Readiness
is explicitly unavailable: layouts.npy stores occupancy, not attack cooldowns.
"""
import collections
import json
from pathlib import Path

import numpy as np
import torch

from sleep_coverage import ROOT, OUT, LEDGER, MASKS, POOL, SUPPORT, ADJ, load, sha, sleep_pixels


def main():
    torch.set_num_threads(2)
    ledger = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    p = load(POOL / 'labels.pt')
    lays = np.load(ROOT / 'artifacts/eda/oracle_v1/layouts.npy', mmap_mode='r')
    valid = np.load(ROOT / 'artifacts/eda/oracle_v1/layouts_valid.npy', mmap_mode='r')
    exact_adj = torch.from_numpy(np.array(lays[:, :-1, ADJ, 0].any(-1)))
    candidate = (p['actions'] == 6) & p['alive'][:, :-1] & exact_adj & torch.from_numpy(valid)[:, None]
    occurrences = []
    by = collections.defaultdict(list)
    for row, local_t in torch.nonzero(candidate).tolist():
        r = ledger[row]
        item = dict(pool_row=row, local_t=local_t, episode_id=r['episode_id'],
                    absolute_t=r['start'] + local_t, next_alive=bool(p['alive'][row, local_t + 1]),
                    terminal_pool_row=r['terminal'])
        occurrences.append(item)
        by[item['episode_id']].append(item)
    manifest = json.loads((SUPPORT / 'manifest.json').read_text())
    for eid, recs in sorted(by.items()):
        _, _, sh, sl = eid.split(':')
        payload = load(SUPPORT / manifest['shards'][int(sh)]['file'])
        f = payload['episodes'][int(sl)]
        assert f['episode_id'] == eid and f['split'] == 'train'
        unique_t = sorted({r['absolute_t'] for r in recs})
        wanted = sorted(set(unique_t) | {t + 1 for t in unique_t})
        px = f['observations'][wanted].numpy()
        asleep = dict(zip(wanted, sleep_pixels(px).tolist()))
        for r in recs:
            t = r['absolute_t']
            assert int(f['actions_taken'][t]) == 6
            r.update(pixel_awake=not asleep[t], pixel_sleeping_next=asleep[t + 1],
                     actual_sleep_onset=(not asleep[t]) and asleep[t + 1], epsilon=float(f['epsilon']))
        del payload
    onsets = [r for r in occurrences if r['actual_sleep_onset']]
    unique = {(r['episode_id'], r['absolute_t']): r for r in onsets}
    episodes = {r['episode_id'] for r in onsets}
    allfork, sameepisode, exact = [], [], []
    no_cd_field = set()
    for path in sorted((ROOT / 'artifacts/eda/latent_forks').glob('shard-*.pt')):
        for f in load(path):
            no_cd_field.update(f.keys())
            eid = f"support-v2:20270731:{int(f['shard'])}:{int(f['slot'])}"
            info = dict(episode_id=eid, t=int(f['t']), sleeping=bool(f['sleeping']),
                        zombie_distance=int(f['mob_distance']['zombie']),
                        skeleton_distance=int(f['mob_distance']['skeleton']),
                        health_change=f['health'].tolist(), dead=f['dead'].tolist())
            if not info['sleeping'] and info['zombie_distance'] == 1:
                allfork.append(info)
            if eid in episodes:
                sameepisode.append(info)
            if (eid, info['t']) in unique:
                exact.append(info)
    def fsummarize(rows):
        return dict(roots=len(rows), episodes=len({r['episode_id'] for r in rows}),
            sleep_minus_noop_health_histogram=dict(collections.Counter(r['health_change'][6] - r['health_change'][0] for r in rows)),
            noop_health_histogram=dict(collections.Counter(r['health_change'][0] for r in rows)),
            move_best_minus_sleep_health_histogram=dict(collections.Counter(max(r['health_change'][1:5]) - r['health_change'][6] for r in rows)),
            sleep_deaths=sum(r['dead'][6] for r in rows), noop_deaths=sum(r['dead'][0] for r in rows))
    result = dict(schema='independent_sleep_onset_coverage_v1', cpu_only=True,
        input_population='Existing support-v2 TRAIN long-pool occurrences; current alive, exact replayed adjacent-zombie occupancy, recorded action SLEEP.',
        source_pixels='source-derived sleep colour rule, verified independently on original raw frames; not simulator is_sleeping',
        candidates=len(occurrences), candidates_both_frames_alive=sum(r['next_alive'] for r in occurrences),
        actual_awake_to_sleep_occurrences=len(onsets), actual_awake_to_sleep_unique_episode_times=len(unique),
        actual_awake_to_sleep_episodes=len(episodes),
        onset_occurrences_next_dead=sum(not r['next_alive'] for r in onsets),
        onset_unique_next_dead=sum(not r['next_alive'] for r in unique.values()),
        unique_episode_time_epsilon=dict(collections.Counter(r['epsilon'] for r in unique.values())),
        exact_readiness={'known_states': 0, 'reason': 'Existing layouts store four mob occupancy channels only; no attack_cooldown or full state. No new replay performed.'},
        existing_train_latent_forks=dict(
            stored_root_fields=sorted(no_cd_field),
            all_awake_adjacent_zombie=fsummarize(allfork),
            same_episode_roots=fsummarize(sameepisode),
            exact_onset_state_matches=fsummarize(exact), exact=exact,
            readiness_known_roots=0,
            limitations=['All-action health outcomes are one-step with one shared key per state (collect_latent_forks.py:125-144).',
                'No root attack cooldown, energy or next sleeping flag is stored, so ready-zombie and successful SLEEP initiation cannot be selected exactly.',
                'SLEEP starts in update_player_intrinsics, after update_mobs; immediate outcomes do not measure the later sleeping vulnerability.',
                'Other roots in the same episode are not matched alternatives from the same state.']),
        event_file='sleep_onset_coverage_events.json',
        inputs_sha256={str(x.relative_to(ROOT)):sha(x) for x in (LEDGER, POOL / 'labels.pt',
            SUPPORT / 'manifest.json', ROOT / 'artifacts/eda/latent_forks/manifest.json', Path(__file__))})
    (OUT / 'sleep_onset_coverage.json').write_text(json.dumps(result, indent=1) + '\n')
    (OUT / 'sleep_onset_coverage_events.json').write_text(json.dumps(onsets, indent=1) + '\n')
    print(json.dumps(result, indent=1), flush=True)


if __name__ == '__main__':
    main()
