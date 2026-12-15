"""Observed-only optimization. Does not load audit labels or call any filter."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
import argparse
import datetime
import hashlib
import json
import time
import numpy as np
import torch
from common import HERE, ARMS, LAGS, Predictor, sha, state_sha, json_write


@torch.no_grad()
def dev_score(model, observations, arm):
    model.eval()
    sums = np.zeros(4)
    for start in range(0, len(observations), 256):
        obs = observations[start:start+256]
        x = obs[:, 63:64] if arm == 'multi1' else obs[:, :64]
        h = model.encode(torch.from_numpy((2*x-1).astype(np.float32))[...,None])
        for j, k in enumerate(LAGS):
            if arm == 'next64' and j:
                continue
            logits = model.decode(h, torch.full((len(x),), j, dtype=torch.long))
            target = torch.from_numpy(obs[:, 63+k].astype(np.float32))
            sums[j] += torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target, reduction='sum').item()
    model.train()
    return {str(k):float(sums[j]/len(observations)) for j,k in enumerate(LAGS)
            if arm != 'next64' or j == 0}


def train(seed, arm):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = Predictor().cpu()
    assert all(p.device.type == 'cpu' for p in model.parameters())
    initial_sha = state_sha(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    train_obs = np.load(HERE/'data/train_observed.npy', mmap_mode='r')
    dev_obs = np.load(HERE/'data/dev_observed.npy', mmap_mode='r')
    batch_rng = np.random.default_rng(100000+seed)
    query_rng = np.random.default_rng(200000+seed)
    batch_sha, query_sha = hashlib.sha256(), hashlib.sha256()
    folder = HERE/'runs'/f'{arm}_seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    source_paths = ['PROTOCOL.md','PROOF.md','common.py','train.py','evaluate.py','data_manifest.json']
    pins = {name:sha(HERE/name) for name in source_paths}
    json_write(folder/'identity.json', dict(seed=seed,arm=arm,initial_sha256=initial_sha,
        source_sha256=pins,train_observation_sha256=sha(HERE/'data/train_observed.npy'),
        test_never_loaded_by_optimizer=True,device='cpu',threads=2))
    start_time = time.monotonic()
    window = []
    with (folder/'curve.jsonl').open('w') as log:
        for update in range(1,4001):
            indexes = batch_rng.integers(len(train_obs), size=128)
            scheduled_queries = query_rng.integers(4, size=128)
            batch_sha.update(indexes.tobytes())
            query_sha.update(scheduled_queries.tobytes())
            obs = train_obs[indexes]
            queries = np.zeros(128,dtype=np.int64) if arm=='next64' else scheduled_queries
            x = obs[:,63:64] if arm=='multi1' else obs[:,:64]
            target = obs[np.arange(128), 63+LAGS[queries]]
            x = torch.from_numpy((2*x-1).astype(np.float32))[...,None]
            target = torch.from_numpy(target.astype(np.float32))
            logits = model(x, torch.from_numpy(queries))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            assert torch.isfinite(loss) and torch.isfinite(grad_norm)
            optimizer.step()
            window.append(loss.item())
            if update%250==0:
                row=dict(update=update,train_BCE=float(np.mean(window)),
                         seconds=time.monotonic()-start_time,grad_norm=float(grad_norm))
                window=[]
                if update in (500,1500,4000):
                    row['dev_BCE']=dev_score(model,dev_obs,arm)
                    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                        torch_rng=torch.get_rng_state(),batch_rng=batch_rng.bit_generator.state,
                        query_rng=query_rng.bit_generator.state,update=update,seed=seed,arm=arm,
                        source_sha256=pins,batch_order_sha256=batch_sha.hexdigest(),
                        query_schedule_sha256=query_sha.hexdigest()),folder/f'step{update}.pt')
                log.write(json.dumps(row)+'\n'); log.flush()
                print(json.dumps(dict(seed=seed,arm=arm,**row)),flush=True)
    json_write(folder/'complete.json',dict(update=4000,seed=seed,arm=arm,
        batch_order_sha256=batch_sha.hexdigest(),query_schedule_sha256=query_sha.hexdigest(),
        final_model_sha256=state_sha(model.state_dict()),
        checkpoint_sha256=sha(folder/'step4000.pt'),source_sha256=pins,
        seconds=time.monotonic()-start_time,
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True)
    args=p.parse_args()
    for arm in ARMS:
        train(args.seed,arm)
