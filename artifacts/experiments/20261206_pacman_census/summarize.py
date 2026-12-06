"""Produce exact replay census tables on the native and synthetic training streams."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/"run"
FRUIT=("cherry","strawberry","orange","apple","melon","galaxian","bell","key")
GHOST=("blinky","pinky","inky","clyde")
STAGES=("train","monitor","dev","final","branch")
LOGICAL_EVENTS=("pellet","energizer_eaten","ghost_eaten","fruit_spawn","fruit_eaten","fruit_timeout","fruit_removed_by_phase",
    "extra_life","death","ready_restart","ready_new_level","maze_clear","game_over","play_enter","menu",
    "fright_start","fright_end","fright_flash_start","ghost_command_chase","ghost_command_scatter",
    "right_angle_tick","reversal_tick","player_tunnel_wrap",*(f"death_by_{ghost}" for ghost in GHOST))
NATIVE_DETAIL={*(f"death_by_{ghost}" for ghost in GHOST),
               *(f"{kind}_with_{request}" for kind in ("right_angle","reversal") for request in ("new_key","held_key","release","other_key")),
               "play_command_chase_frames","play_command_scatter_frames"}
SEEN_EVENTS={*LOGICAL_EVENTS,*(f"ghost_chain_{x}" for x in (200,400,800,1600)),
             *(f"{event}_{fruit}" for event in ("fruit_spawn","fruit_eaten","fruit_timeout","fruit_removed_by_phase") for fruit in FRUIT),
             *(f"ghost_{event}_{ghost}" for event in ("eaten","release","scared","unscared") for ghost in GHOST),
             *(f"ghost_mode_{ghost}_{kind}" for ghost in GHOST for kind in
               ("outside","eaten","going_home","entering_home","pacing_home","leaving_home"))}


def read(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def add_group(groups,label,rows):
    n=Counter()
    seen=Counter()
    eps=Counter()
    for row in rows:
        c=row["c"]
        n.update(c)
        seen.update(row["s"])
        eps.update(k for k,v in c.items() if v>0)
    groups[label]={"count":dict(n),"event_observations":dict(seen),"episodes_with":dict(eps),"episodes":len(rows)}


def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def exact_counts(native,branches,prefix):
    groups={}
    nlabels=set()
    for part in STAGES[:-1]:
        rows=[r for r in native if r["split"]==part]
        add_group(groups,part,rows)
        for policy in sorted({r["player"] for r in rows}):
            add_group(groups,part+"/"+policy,[r for r in rows if r["player"]==policy])
        nlabels.update(k for r in rows for k in r["c"] if not k.startswith(("J:","T:")))
    flat=[{**a,"player":b["player"],"key":a["key"]} for b in branches for a in b["arms"]]
    add_group(groups,"branch",flat)
    for arm in ("turn","straight","release","early","late"):
        add_group(groups,"branch/"+arm,[r for r in flat if r["arm"]==arm])
    add_group(groups,"prefix",prefix)
    blabels={k for a in flat for k in a["c"] if not k.startswith(("J:","T:"))}
    rows=[]
    for label in sorted(nlabels|blabels|SEEN_EVENTS):
        for part,g in groups.items():
            known=label not in NATIVE_DETAIL or not part.startswith(("branch","prefix"))
            rows.append(dict(event=label,split_or_arm=part,count=g["count"].get(label,0) if known else "",
                            observations_with_event=g["event_observations"].get(label,0) if known and (label in SEEN_EVENTS or label.startswith("score_atom_")) else "",
                            episodes_with=g["episodes_with"].get(label,0) if known else "",total_episodes=g["episodes"],
                            total_observations=g["count"].get("observation",0)))
    csv_out(HERE/"coverage.csv",rows)
    return groups


def csv_out(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def spatial(groups):
    maps={k:{lab:n for lab,n in g["count"].items() if lab.startswith(("J:","T:"))} for k,g in groups.items() if k in STAGES}
    all_geo=sorted({lab[2:].split(":")[0] for m in maps.values() for lab in m if lab.startswith("J:")})
    rows=[]
    state={}
    for split,m in maps.items():
        for geo in all_geo:
            x,y,head,target=map(int,geo.split(","))
            counts={s:m.get(f"J:{geo}:{s}",0) for s in ("seen","request","turned","straight")}
            rows.append(dict(split=split,column=x,row=y,heading=head,turn_key=target,**counts))
        state[split]={"visited_tiles":sum(1 for k in m if k.startswith("T:")),
                      "open_junction_tile_heading_turns_seen":sum(m.get(f"J:{g}:seen",0)>0 for g in all_geo),
                      "commanded":sum(m.get(f"J:{g}:request",0)>0 for g in all_geo),
                      "turned":sum(m.get(f"J:{g}:turned",0)>0 for g in all_geo),
                      "both_turn_and_straight":sum(m.get(f"J:{g}:turned",0)>0 and m.get(f"J:{g}:straight",0)>0 for g in all_geo),
                      "turned_at_least_10":sum(m.get(f"J:{g}:turned",0)>=10 for g in all_geo)}
    csv_out(HERE/"junction_coverage.csv",rows)
    return state


def commands():
    groups=defaultdict(Counter)
    for row in read(RUN/"native.jsonl"):
        key=np.asarray(row["actions"])
        phase=np.asarray(row["phase"])
        active=(phase[:-1]==0)&(phase[1:]==0)
        a=key[active]
        pair=active[:-1]&active[1:]
        groups[row["split"]].update({f"key_{k}":int((a==k).sum()) for k in range(5)})
        groups[row["split"]].update(key_change=int((pair&(key[:-1]!=key[1:])).sum()),
                                    key_released=int((pair&(key[:-1]>0)&(key[1:]==0)).sum()),
                                    key_pressed_after_release=int((pair&(key[:-1]==0)&(key[1:]>0)).sum()),
                                    adjacent_active=int(pair.sum()))
    return groups


def branch_prefix():
    """Count the reused factual 48 frames from the packed store itself."""
    import torch
    from saccade import data as D
    eps=D.load_split({"data":{"corpus":"artifacts/experiments/20261205_pacman_v3_data/run/train_store","monitor_fraction":0}})["train"]
    counts=Counter()
    for ep in eps:
        u=D.episode_fields(ep)
        assert u["prefix_observations"]==48
        p=u["game_state"][:48].numpy()
        r=np.r_[0,u["rewards"][:47].numpy()]
        a=np.r_[0,u["actions_taken"][:47].numpy()]
        counts["prefix_frames"]+=len(p)
        counts.update({f"phase_{code}":int((p==code).sum()) for code in range(6)})
        counts.update({f"reward_{int(v)}":int((r==v).sum()) for v in np.unique(r)})
        counts.update({f"act_{int(v)}":int((a==v).sum()) for v in np.unique(a)})
    return counts


def main():
    original=sum([read(RUN/f"native_{i}.jsonl") for i in range(3)],[])
    native=sum([read(RUN/f"native_motion_{i}.jsonl") for i in range(3)],[])
    branches=sum([read(RUN/f"branches_{i}.jsonl") for i in range(3)],[])
    failures=[r for f in RUN.glob("*.fail") for r in read(f)]
    inputs=read(RUN/"native.jsonl")
    fork_inputs=read(RUN/"branches.jsonl")
    prefix_rows=sum([read(RUN/f"prefix_{i}.jsonl") for i in range(3)],[])
    expected={r["key"]:r for r in inputs}
    assert len(native)==len(expected)==1500 and {r["key"] for r in native}==set(expected), failures[:5]
    assert len(branches)==len(fork_inputs)==1000 and sum(len(b["arms"]) for b in branches)==5000, failures[:5]
    assert len(prefix_rows)==len(fork_inputs)==1000
    assert {(x['key'],x['fork']) for x in prefix_rows}=={(x['key'],x['fork']) for x in fork_inputs}
    assert all(p['c']['observation']==47 for p in prefix_rows)
    assert not failures,failures[:5]
    baseline={x['key']:x for x in original}
    for r in native:
        e=expected[r["key"]]
        assert r["c"]["observation"]==len(e["actions"])
        assert all(r['c'][k]==n for k,n in baseline[r['key']]['c'].items())
        assert sum(r['c'].get('death_by_'+n,0) for n in GHOST)==r['c'].get('death',0),r['key']
        score=sum(int(k.split("_")[-1])*v for k,v in r["c"].items() if k.startswith("score_atom_"))
        if score!=e["score"][-1]: raise ValueError((r["key"],score,e["score"][-1]))
    groups=exact_counts(native,branches,prefix_rows)
    geo=spatial(groups)
    counts={k:{**g,"count":{lab:n for lab,n in g["count"].items() if not lab.startswith(("J:","T:"))},
                "episodes_with":{lab:n for lab,n in g["episodes_with"].items() if not lab.startswith(("J:","T:"))}}
              for k,g in groups.items()}
    cmd=commands()
    prefix=branch_prefix()
    mix_total=5*(counts["train"]["count"]["observation"]+counts["train"]["episodes"])+3*(80000+prefix["prefix_frames"])
    effective={}
    for label in sorted(set().union(*(counts[k]['count'] for k in ('train','prefix','branch')))):
        if label in NATIVE_DETAIL:
            continue
        n,p,b=(counts[k]['count'].get(label,0) for k in ('train','prefix','branch'))
        weighted=5*n+15*p+3*b
        effective[label]={'native_train':n,'unique_prefix':p,'suffix':b,'weighted_mix':weighted,
                          'v2_per_million_observations':n*1e6/(counts['train']['count']['observation']+counts['train']['episodes']),
                          'v3_per_million_observations':weighted*1e6/mix_total}
    csv_out(HERE/'v3_mix.csv',[{'event':k,**v} for k,v in effective.items()])
    report={"native_manifest_sha256":digest(HERE.parents[1]/"pacman_v2"/"manifest.json"),
            "branch_manifest_sha256":digest(HERE.parent/"20261205_pacman_v3_data/run/train_store/manifest.json"),
            "native_transitions":sum(len(r["actions"]) for r in inputs),"native_games":len(native),"branch_pivots":len(branches),
            "branch_games_and_suffix_distinct_source_roots":len(branches),"branch_prefix":prefix,
            "nominal_v3_mix_observations":mix_total,"command_runs":cmd,"spatial":geo,"counts":counts,
            "nominal_v3_mix":effective}
    (HERE/"coverage.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:(v["episodes"],v["count"]["observation"]) for k,v in counts.items() if k in STAGES},flush=True)


if __name__=="__main__":
    main()
