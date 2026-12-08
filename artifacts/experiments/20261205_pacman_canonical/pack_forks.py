"""Package true alternate-control and recorded continuations on matched real prefixes."""
import json
import zlib

import numpy as np
import torch

from .engine_tape import CFG, D, OUT


def main():
    torch.set_num_threads(2)
    jobs=json.loads((OUT/"train_capture_input.json").read_text())
    branches=[json.loads(x) for x in (OUT/"train_captured.jsonl").read_text().splitlines()]
    assert len(jobs)==len(branches)==114
    train=D.load_split(CFG)["train"]
    packed={"fork_data":[],"fork_control":[]}
    for job,result in zip(jobs,branches):
        assert job["key"]==result["key"] and job["frame"]==result["frame"]
        base=D.episode_fields(train[job["index"]])
        end=job["frame"]-1
        start=end-47
        raw,offsets=base["observations"].numpy(),base["frame_offsets"].numpy()
        before=[raw[offsets[i]:offsets[i+1]].tobytes() for i in range(start,end+1)]
        facts=result["values"]["recorded"]
        old=np.array(facts["states"],dtype=int)
        scores=np.r_[int(base["rewards"][:end].sum()),int(base["rewards"][:end].sum())+np.cumsum(base["rewards"][end:end+10].numpy())]
        np.testing.assert_array_equal(old[:,2],scores[1:])
        for j,k in enumerate(("lives","level","game_state"),3):
            np.testing.assert_array_equal(old[:,j],base[k][end+1:end+11].numpy())
        for key,actions in job["actions"].items():
            branch=result["values"][key]
            assert branch["anchor"]==facts["anchor"]
            where="fork_control" if key=="recorded" else "fork_data"
            pixels=np.fromfile(OUT/"train_rgb"/f"{job['key']}_{job['frame']}_{key}.rgb",dtype=np.uint8).reshape(10,288,224,3)
            after=[zlib.compress(x.tobytes(),3) for x in pixels]
            state=np.asarray([branch["anchor"],*branch["states"]],dtype=int)
            episode=dict(observations=torch.frombuffer(bytearray(b"".join(before+after)),dtype=torch.uint8),
                         frame_offsets=torch.as_tensor(np.r_[0,np.cumsum([len(x) for x in before+after])],dtype=torch.int64),
                         actions_taken=torch.cat((base["actions_taken"][start:end],torch.as_tensor(actions))),
                         rewards=torch.cat((base["rewards"][start:end],torch.as_tensor(np.diff(state[:,2]),dtype=torch.float32))),
                         terminated=torch.cat((base["terminated"][start:end],torch.as_tensor(state[1:,5]==4))),
                         split="train",episode_id=job["key"],job=job["job"])
            assert len(episode["actions_taken"])==len(before)+len(after)-1
            packed[where].append(episode)
    assert [q["episode_id"] for q in packed["fork_data"]]==[q["episode_id"] for q in packed["fork_control"]]
    for k,episodes in packed.items():
        dest=OUT/k
        dest.mkdir(exist_ok=True)
        count=sum(len(x["actions_taken"]) for x in episodes)
        torch.save(dict(episodes=episodes),dest/"shard.pt")
        (dest/"manifest.json").write_text(json.dumps(dict(codec="zlib6_packed",frame=[288,224,3],
                                                         shards=[dict(file="shard.pt",episodes=len(episodes),transitions=count)],
                                                         k_updates_per_frame=6,complete=True),indent=2)+"\n")
        store=str(dest.relative_to(D.ROOT))
        data=D.load_split({"data":{"corpus":store,"monitor_fraction":0}})["train"]
        assert len(data)==114 and D.frames_of(data[0],47,57).shape==(11,288,288,3)
        print(k,len(data),count,flush=True)


if __name__=="__main__":
    main()
