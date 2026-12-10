"""Verify replayed CPU-only PI index draws against saved training RNG states."""
import json
from pathlib import Path

import torch

from sleep_coverage import ROOT, OUT, WINDOWS, load, sha


def main():
    windows = load(WINDOWS)
    result = {}
    coverage = json.loads((OUT / 'sleep_coverage.json').read_text())
    events = json.loads((OUT / 'sleep_coverage_events.json').read_text())
    lookup = {(r['pool_row'],r['local_t']):(r['episode_id'],r['absolute_t']) for r in events}
    seen = []
    for seed_set in (1,2):
        d = ROOT / f'artifacts/eda/oracle_v1/transport/pi_seed{seed_set}'
        c, state = json.loads((d / 'contract.json').read_text()), load(d / 'state.pt')
        g = torch.Generator().manual_seed(c['seeds']['windows'])
        torch.randint(len(windows), (3000,16), generator=g)
        same = bool(torch.equal(g.get_state(), state['order']))
        assert state['update'] == 3000 and same
        result[str(seed_set)] = dict(update=state['update'], seed=c['seeds']['windows'],
            reproduced_main_sampler_final_order_state_identical=same,
            data_contract_id=c['data_contract_id'], contract_sha256=sha(d/'contract.json'),
            exposure=coverage['pi_main_sampler_exposure'][str(c['seeds']['windows'])])
        seen.append({lookup[(row,t)] for row,t,n in result[str(seed_set)]['exposure']['per_pool_occurrence']})
    result['unique_episode_time_overlap'] = dict(union=len(seen[0]|seen[1]), intersection=len(seen[0]&seen[1]))
    (OUT / 'sleep_pi_sampler_verification.json').write_text(json.dumps(result,indent=1)+'\n')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='exposure'} for k,v in result.items()},indent=1))


if __name__ == '__main__':
    main()
