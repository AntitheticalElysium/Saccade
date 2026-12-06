"""Build and check a pilot-only packed store with the production loader."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import zlib

import numpy as np
import torch

from saccade import data as D

from .compare import HERE,RUN,read

STORE=HERE/"preview_store"
BYTES=288*224*3


def main():
    specs=json.loads((RUN/"pixel_jobs.json").read_text())
    captures={r["key"]:r for f in sorted(RUN.glob("pixels_[01].jsonl")) for r in read(f)}
    assert len(specs)==len(captures)==14
    episodes=[]
    for s in specs:
        cap=captures[s["key"]]
        raw=Path(cap["file"]).read_bytes()
        lens=np.asarray(cap["sizes"],dtype=np.int64)
        off=np.r_[0,lens.cumsum()]
        assert len(lens)==len(s["actions"])+1 and off[-1]==len(raw)
        assert all(len(zlib.decompress(raw[a:b]))==BYTES for a,b in zip(off,off[1:]))
        phase=torch.tensor(s["phase"])
        terminated=phase[1:]==4
        truncated=torch.zeros(len(lens)-1,dtype=torch.bool)
        truncated[-1]=not terminated[-1]
        assert not terminated[:-1].any()
        episodes.append(dict(episode_id=s["key"],split="dev",job=s["job"],
            observations=torch.frombuffer(bytearray(raw),dtype=torch.uint8),frame_offsets=torch.tensor(off),
            actions_taken=torch.tensor(s["actions"]),rewards=torch.diff(torch.tensor(s["score"],dtype=torch.float32)),
            terminated=terminated,truncated=truncated,game_state=phase,level=torch.tensor(s["level"]),
            lives=torch.tensor(s["lives"]),parent_seed=s["seed"],source_episode=s["parent"],stratum=s["stratum"]))
    STORE.mkdir(exist_ok=True)
    dest=STORE/"shard-000000.pt"
    torch.save({"format":"d4mj_episode_store_v1","episodes":episodes},dest.with_suffix(".part"))
    dest.with_suffix(".part").replace(dest)
    with dest.open("rb") as f: digest=file_digest(f,"sha256").hexdigest()
    count=sum(len(r["actions_taken"]) for r in episodes)
    manifest={"format":"d4mj_episode_store_v1","kind":"pacman_redesign_preview","preview_only":True,
      "complete":True,"episodes":len(episodes),"transitions":count,"codec":"zlib6_packed","k_updates_per_frame":6,
      "frame":[288,224,3],"actions":["none","up","left","down","right"],
      "shards":[{"file":dest.name,"sha256":digest,"episodes":len(episodes),"transitions":count}]}
    (STORE/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    cfg={"data":{"corpus":str(STORE.relative_to(D.ROOT)),"monitor_fraction":0}}
    split=D.load_split(cfg)
    assert len(split["dev"])==14 and not split["train"]
    readouts={s["side"]: e for e,s in zip(split["dev"],specs) if s["stratum"]=="exact_straight_turn"}
    turn=D.frames_of(readouts["turn"],0,48);straight=D.frames_of(readouts["straight"],0,48)
    assert np.array_equal(turn[:48],straight[:48])
    assert not np.array_equal(turn[48],straight[48])
    assert tuple(turn.shape)==(49,288,288,3)
    assert np.count_nonzero(turn[..., :32, :])==0 and np.count_nonzero(turn[..., -32:, :])==0
    a,b=(D.episode_fields(e)["actions_taken"] for e in readouts.values())
    assert torch.equal(a[:47],b[:47]) and a[47]!=b[47]
    streams=D.Streams(split["dev"],2,8,22818)
    block=streams.next(64)
    assert block["frames"].shape==(2,72,288,288,3)
    assert block["valid"][:,8:].all()
    out={"episodes":len(episodes),"transitions":count,"observations":count+len(episodes),
         "training_rows":len(split["train"]),"manifest":str(STORE/"manifest.json"),
         "fork_factual_frames_byte_equal":48,"fork_prefix_sha256":sha256(turn[:48].tobytes()).hexdigest(),
         "first_target_differing_rgb_pixels":int(np.any(turn[48]!=straight[48],axis=-1).sum()),
         "same_action_history":47,"target_commands_differ":True,"normal_loader_chunk_shape":block["frames"].shape,
         "terminal_event_clips":sum(bool(e["terminated"][-1]) for e in episodes)}
    (HERE/"preview_checks.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":
    main()
