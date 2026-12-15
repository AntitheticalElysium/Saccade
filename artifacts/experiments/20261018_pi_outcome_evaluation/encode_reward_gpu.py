"""Frozen Raw encoding for paired observed native-reward reader controls."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import torch,json
from common import *
import dv16 as DV
import direct_train as BT

def encoder_digest(w):
    # The unused encoder projector contains scalar BN counters. Flatten before
    # byte-viewing; the world-only digest helper has no scalar buffers to hash.
    import hashlib
    h=hashlib.sha256()
    for k,v in sorted(w.state_dict().items()):
        x=v.detach().cpu().contiguous();h.update(k.encode());h.update(str(x.dtype).encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def run():
    torch.set_num_threads(4);BT.settings();data=load(OUT/'reward_dev.pt');enc=DV.RS.Encoder();before=encoder_digest(enc.enc)
    chunks=[]
    for frames in data['frames'].flatten(0,1).split(64):chunks.append(enc.recontext(enc.content(frames)).half().cpu())
    x=torch.cat(chunks).reshape(200,17,81,192);assert encoder_digest(enc.enc)==before
    save(OUT/'real_reward_tokens.pt',dict(tokens=x,encoder_digest=before,
        source_sha256=pins([HERE/'encode_reward_gpu.py',HERE/'REWARD_AMENDMENT.md',*implementation_inputs(),OUT/'reward_dev.pt',
         ROOT/'artifacts/experiments/20261015_whiteboard/recontext_stale.py'])))
    history=load(OUT/'context15.pt');dev=load(OUT/'dev.pt');older=[]
    for frames in history['older_frames'].flatten(0,1).split(64):older.append(enc.recontext(enc.content(frames)).half().cpu())
    tokens=torch.cat([torch.cat(older).reshape(200,7,81,192),dev['tokens']],1)
    assert torch.equal(tokens[:,-8:],dev['tokens']) and encoder_digest(enc.enc)==before
    save(OUT/'context15_tokens.pt',dict(tokens=tokens,encoder_digest=before,preserved_last8_exact=True,
        source_sha256=pins([HERE/'encode_reward_gpu.py',HERE/'CONTEXT_AMENDMENT.md',OUT/'context15.pt',OUT/'dev.pt',
         ROOT/'artifacts/experiments/20261015_whiteboard/recontext_stale.py'])))
    first=enc.recontext(enc.content(dev['roots'][0]['frames'])).half().cpu();assert torch.equal(first,dev['tokens'][0])
    deep=[]
    for frames in dev['real_h1_frames'].flatten(0,1).split(64):deep.append(enc.recontext(enc.content(frames)).half().cpu())
    save(OUT/'real_h1_tokens.pt',dict(tokens=torch.cat(deep).reshape(200,17,81,192),encoder_digest=before,
        root_cache_exact_first_root=True,source_sha256=pins([HERE/'encode_reward_gpu.py',HERE/'CONTEXT_AMENDMENT.md',
            OUT/'dev.pt',ROOT/'artifacts/experiments/20261015_whiteboard/recontext_stale.py'])))
    assert encoder_digest(enc.enc)==before
    write(OUT/'reward_encoding.json',dict(complete=True,encoder_unchanged=True,encoder_digest=before,roots=200,
        real_reward_tokens_sha256=sha(OUT/'real_reward_tokens.pt'),context15_tokens_sha256=sha(OUT/'context15_tokens.pt')))
    for name in NAMES:assert json.loads((OUT/f'features_{name}.json').read_text())['complete']
    write(OUT/'features_complete.json',dict(complete=True,names=list(NAMES),finalizer='encode_reward_gpu.py',
        source_sha256=pins([HERE/'encode_reward_gpu.py',HERE/'features_gpu.py',*implementation_inputs(),
            *[OUT/f'features_{name}.json' for name in NAMES],OUT/'real_h1_tokens.pt',OUT/'real_reward_tokens.pt',OUT/'context15_tokens.pt'])))
    print(json.dumps(dict(complete=True,roots=200)),flush=True)

if __name__=='__main__':run()
