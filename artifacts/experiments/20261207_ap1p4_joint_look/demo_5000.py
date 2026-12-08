"""Refit the playable supplements and compare the qualified eye at two shares."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from saccade import data as D, train as T

VIEWER = import_module("artifacts.experiments.20261207_demo_rollout_stability.viewer")
HIDDEN = import_module("artifacts.experiments.20261207_ap1p4_demo.hidden_evidence")
PHASE = import_module("artifacts.experiments.20261207_demo_rollout_stability.phase_rank")
PELLETS = import_module("artifacts.experiments.20261207_ap1p4_demo.pellet_stability")
VIDEO = import_module("artifacts.experiments.20261207_ap1p4_demo.deliver")
PRESENCE = HIDDEN.REFIT.P
PLAY = VIEWER.PLAY


def write_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def capture(checkpoint, out):
    model, cfg = HIDDEN.AUDIT.V4.load(checkpoint, torch.device("cpu"))
    episodes = D.load_split(cfg)
    train = episodes["train"]
    fit_rows = [row for cohort in HIDDEN.roots(train,set(),48).values() for row in cohort[:32]]
    excluded = {train[i].key for i,_ in fit_rows}
    cal_rows = [row for cohort in HIDDEN.roots(train,excluded,16).values() for row in cohort]
    excluded.update(train[i].key for i,_ in cal_rows)
    extra_rows = [row for cohort in HIDDEN.roots(train,excluded,64).values() for row in cohort]
    dev_rows = [row for cohort in HIDDEN.roots(episodes["dev"],set(),18).values() for row in cohort]
    digest = T.file_sha256(checkpoint)
    for name, source, cases in (("fit",train,fit_rows),("cal",train,cal_rows),
                                ("dev",episodes["dev"],dev_rows),("extra",train,extra_rows)):
        parts = []
        for start in range(0,len(cases),32):
            batch = cases[start:start+32]
            parts.append(HIDDEN.collect(model,cfg,source,batch)[:3])
            print(name,start+len(batch),len(cases),flush=True)
        hidden, coarse, xy = (torch.cat(blocks) for blocks in zip(*parts,strict=True))
        phase = torch.tensor([int(D.episode_fields(source[i])["game_state"][t]) for i,t in cases])
        torch.save(dict(hidden=hidden,coarse=coarse,xy=xy,phase=phase,episodes=[source[i].key for i,_ in cases],
                        world_sha256=digest),out / f"native_{name}.pt")


def fit(checkpoint, reader_path, out):
    reader = PLAY.load_reader(reader_path)
    digest = T.file_sha256(checkpoint)
    tapes = [torch.load(out / f"native_{key}.pt", map_location="cpu", weights_only=True)
             for key in ("fit", "extra", "cal", "dev")]
    if reader.world_sha256 != digest or any(tape["world_sha256"] != digest for tape in tapes):
        raise ValueError("The display readers and fitting tape must match the checkpoint")
    first, extra, cal, dev = tapes
    if [len(tape["xy"]) for tape in tapes] != [160, 320, 80, 90]:
        raise ValueError("The actor and phase fitting cohorts are incomplete")
    train_keys = set(first["episodes"]) | set(extra["episodes"])
    if train_keys & set(cal["episodes"]):
        raise ValueError("Fit and calibration episodes overlap")
    inputs = torch.cat([first["hidden"], extra["hidden"]])
    position = torch.cat([first["xy"], extra["xy"]])
    actor = HIDDEN.train(inputs, position)
    baseline = HIDDEN.raw(reader, dev["coarse"])
    limit = HIDDEN.fallback_limit(HIDDEN.raw(reader, cal["coarse"]), HIDDEN.detect(actor, cal["hidden"])[1], cal["xy"])
    point, score = HIDDEN.detect(actor, dev["hidden"])
    added = baseline[...,0].isnan() & (score >= limit)
    recovered = torch.where(added[...,None], point, baseline)
    torch.save(dict(actor=actor.state_dict(), cut=limit, reader=reader.bundle_sha256,
                    fit=len(inputs), calibration=len(cal["xy"])), out / "hidden-reader.pt")
    phase, report = PHASE.fit_phase(inputs, torch.cat([first["phase"], extra["phase"]]),
                                   (cal["hidden"], cal["coarse"]), cal["phase"],
                                   (dev["hidden"], dev["coarse"]), dev["phase"], reader)
    torch.save(phase, out / "phase-reader.pt")
    result = {"world_sha256": digest, "cohorts": [len(tape["xy"]) for tape in tapes], "phase": report,
              "actor_base": HIDDEN.counts(baseline, dev["xy"]),
              "actor_supplement": HIDDEN.counts(recovered, dev["xy"])}
    write_json(out / "reader_supplements.json", result)
    print(result, flush=True)


class Capture:
    def __init__(self, remake):
        self.remake = remake
        self.state = None

    def draw(self, state):
        self.state = state
        return self.remake.draw(state)


def shown(state):
    actors = [state["pac"], *state["ghosts"]]
    return [None if p is None else (p[0]+32, p[1]) for p in actors] + [state["phase"]]


def xy(readings):
    return np.array([[p if p is not None else (np.nan, np.nan) for p in row[:5]] for row in readings], float)


def deltas(points):
    movement = np.diff(points, axis=0)
    movement[...,0] = (movement[...,0]+112) % 224 - 112
    return movement


def score(truth, active, reads, keys):
    n = len(reads)
    reads = reads + [[None]*5+[4]]*(len(truth)-n)
    report = PRESENCE.stats(truth, reads, active)
    true, generated = xy(truth), xy(reads)
    settled = np.array([row[5]==0 for row in reads])
    expected_visible, visible = np.isfinite(true[...,0]), np.isfinite(generated[...,0])
    continuing = active[1:] & active[:-1] & settled[1:] & settled[:-1]
    seen_twice = expected_visible[1:] & expected_visible[:-1]
    report["present_actor_switches"] = ((visible[1:] != visible[:-1]) & seen_twice & continuing[:,None]).sum(0).tolist()
    observed_move = deltas(generated)
    report["actor_jumps"] = ((np.linalg.norm(observed_move,axis=-1)>16) & continuing[:,None]).sum(0).tolist()
    report["late"] = PRESENCE.stats(truth[len(truth)//2:], reads[len(truth)//2:], active[len(truth)//2:])

    # Use recorded turns where the command and the reference translation agree.
    desired = np.array([(0,0),(0,-1),(-1,0),(0,1),(1,0)])[keys[1:]]
    real_move = deltas(true)[:,0]
    native_move = observed_move[:,0]
    def matches(move):
        length = np.linalg.norm(move,axis=1)
        return (length>=1.5) & ((move*desired).sum(1) >= .85*length)
    previous = np.concatenate([np.zeros((1,2)),real_move[:-1]])
    turns = (np.linalg.norm(previous,axis=1)>=1.5) & ~matches(previous)
    eligible = turns & matches(real_move) & (keys[1:]!=0) & active[1:] & active[:-1]
    gap=(generated[:-1,0]-true[:-1,0]).copy()
    gap[:,0] = (gap[:,0]+112) % 224-112
    anchored = (np.linalg.norm(gap,axis=1)<=8) & settled[:-1]
    report["turn_sites"] = np.flatnonzero(eligible).tolist()
    report["turn_anchored"] = np.flatnonzero(eligible & anchored).tolist()
    report["turn_right"] = np.flatnonzero(eligible & anchored & matches(native_move)).tolist()
    return report


def replay_roots(episodes, manifest):
    opening, prefix = PLAY.opening_episode(episodes)
    yield "opening",opening,prefix,1205,120
    for i,site in enumerate(manifest["roots"][:8]):
        index = site["index"]
        if episodes[index].key != site["game"]:
            raise ValueError("A sealed replay root now points to a different episode")
        yield f"dev-{i+1}",index,site["prefix"],site["seed"],manifest["horizon"]


@torch.inference_mode()
def replay(checkpoint, reader_path, out, panel, device):
    reader = PLAY.load_reader(reader_path)
    model, cfg = PLAY.OVERLAY.PLAY.load(checkpoint, device, reader.world_sha256)
    eye = VIEWER.qualified_eye(checkpoint)
    episodes = D.load_split(cfg)["dev"]
    Display = VIEWER.display_class("latent", out / "phase-reader.pt", True, False)
    result = dict(checkpoint_sha256=reader.world_sha256, reader_sha256=reader.bundle_sha256,
                  eye_version=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=False)["fixation_controller"]["version"],
                  proposal="constrained", cases=[])
    for name,i,prefix,seed,length in replay_roots(episodes, json.loads(panel.read_text())):
        episode = episodes[i]
        fields = D.episode_fields(episode)
        keys = fields["actions_taken"][prefix-1:prefix+length-1].numpy()
        if len(keys) != length:
            raise ValueError("A matched replay no longer has the requested recorded horizon")
        frames = D.frames_of(episode, prefix, prefix+len(keys)-1)
        truth = list(map(PRESENCE.pixels, frames))
        active = fields["game_state"][prefix:prefix+len(keys)].numpy()==0
        level = int(fields["level"][prefix-1])
        source = dict(case=name, episode=episode.key, prefix=prefix, seed=seed, expected=len(keys), modes={})
        remake = PLAY.Remake(level, 0)
        clips = []
        try:
            for share in (.8,1.):
                args = SimpleNamespace(episode=i,prefix=prefix,seed=seed,published_eye=True,
                                       hidden_reader=out / "hidden-reader.pt", phase_reader=out / "phase-reader.pt")
                world = VIEWER.make_world("constrained",model,cfg,episodes,args,reader,(*eye[:-1],share))
                capture = Capture(remake)
                pellet_path = reader_path.with_name("pellet-qualified.pt")
                dots = PELLETS.PelletDisplay(reader,pellet_path) if pellet_path.exists() else None
                display = Display(reader,capture,level,pellets=dots,supplement=PLAY.Supplement(reader,args.hidden_reader),
                                  tracks=PLAY.ActorTracks())
                display.reset(world)
                raw, rendered, fixes, learned, elapsed = [], [], [], [], []
                clip = [(display.pixels(False).copy(), None)]
                for command in keys:
                    obs, fixation, seconds = world.advance(int(command))
                    display.advance(obs,fixation)
                    raw.append([display.read["pac"],*display.read["ghosts"],display.read["phase"]])
                    rendered.append(shown(capture.state))
                    fixes.append(fixation)
                    learned.append(world.learned_look)
                    elapsed.append(seconds)
                    if name=="opening":
                        clip.append((display.pixels(False).copy(), fixation))
                    if obs.terminal:
                        break
                if share==1. and not all(learned):
                    raise RuntimeError("The fully learned eye used a uniform look")
                result_row = dict(frames=len(raw),ended=world.terminal,learned_looks=int(sum(learned)),
                                  median_world_ms=float(1000*np.median(elapsed[1:] or elapsed)),
                                  distinct_crops=len(set(fixes)),
                                  raw=score(truth,active,raw,keys), displayed=score(truth,active,rendered,keys))
                source["modes"][str(share)] = result_row
                if name=="opening":
                    clips.append(clip)
                print(name,share,len(raw),result_row["displayed"]["misses"],flush=True)
        finally:
            remake.close()
        result["cases"].append(source)
        write_json(out / "paired_replay.json",result)
        if clips:
            save_clip(out / "qualified-eye-comparison.mp4", clips, keys)


def save_clip(path, clips, keys):
    fps = 24
    video = VIDEO.start_video(path,456,fps=fps)
    spacer = np.zeros((340,8,3),np.uint8)
    try:
        for i in range(max(map(len,clips))):
            command = "Opening" if not i else f"Sent {PLAY.COMMANDS[int(keys[i-1])]}"
            for subframe in range(fps//6):
                blend = min(1.,subframe/(fps*PLAY.GAZE_GLIDE))
                blend = blend*blend*(3-2*blend)
                tiles = []
                for clip,share in zip(clips,(80,100),strict=True):
                    idx = min(i,len(clip)-1)
                    frame, fix = clip[idx]
                    previous = clip[max(idx-1,0)][1]
                    if fix is not None:
                        if previous is not None and i<len(clip):
                            fix = tuple(a+(b-a)*blend for a,b in zip(previous,fix,strict=True))
                        frame = PLAY.draw_gaze(frame,fix)
                    tiles.append(VIDEO.RENDER.compose(frame,f"Qualified eye at {share}%", "Same start and input",
                                                      command,i>=len(clip)))
                video.stdin.write(np.concatenate((tiles[0],spacer,tiles[1]),1).tobytes())
    finally:
        video.stdin.close()
        if video.wait():
            raise RuntimeError("Could not encode the demo preview")


def keyboard(checkpoint, reader, out, share):
    test = import_module("artifacts.experiments.20261207_ap1p4_demo.gpu_display_check")
    commands = []

    class Loop(test.ScriptedLoop):
        def show(self, reply, started, input_time):
            if input_time is not None:
                commands.append(self.last_command)
            return super().show(reply,started,input_time)

    timing = out / f"keyboard-{int(share*100)}.json"
    argv = ["viewer", "--proposal-mode", "constrained", "--lifecycle", "latent", "--identity-handoff",
            "--track-actors", "--qualified-eye", "--eye-share", str(share), "--gaze", "--device", "cuda",
            "--checkpoint", str(checkpoint), "--reader", str(reader), "--hidden-reader", str(out / "hidden-reader.pt"),
            "--phase-reader", str(out / "phase-reader.pt"), "--timing", str(timing)]
    with patch.dict(os.environ,{"SDL_VIDEODRIVER":"dummy"}), patch.object(PLAY,"Loop",Loop), patch.object(sys,"argv",argv):
        VIEWER.main()
    expected = [cmd for _ in range(3) for cmd in (4,1,2,3)]
    report = json.loads(timing.read_text())
    report.update(input_commands=commands,expected_commands=expected)
    write_json(timing,report)
    if commands != expected or report["input_to_display"]["frames"] != len(expected):
        raise RuntimeError("The playable loop did not present every scripted command in order")


def terminal(checkpoint, out, share):
    arm = import_module("artifacts.experiments.20261207_ap1p4_joint_look.train")
    device = torch.device("cuda",0)
    world,cfg = arm.GRADER.terminal.V4.load(checkpoint,device)
    params, mean, std, temperature, _ = VIEWER.qualified_eye(checkpoint)
    head = arm.LookHead(2*world.denoiser.W).to(device).eval().requires_grad_(False)
    head.load_state_dict(params)
    controller = SimpleNamespace(candidate=head,cfg=cfg,device=device,mean=mean.to(device),std=std.to(device),
                                 temp=temperature)
    with torch.inference_mode():
        results = arm.GRADER.terminal_bank(world,controller,D.load_split(cfg),share)
    write_json(out / f"terminal{int(share*100)}.json",
               dict(world_sha256=T.file_sha256(checkpoint),share=share,result=results))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    jobs=parser.add_subparsers(dest="job",required=True)
    for job in ("capture","fit","replay","keyboard","terminal"):
        p=jobs.add_parser(job)
        p.add_argument("checkpoint",type=Path)
        if job in ("fit","replay","keyboard"):
            p.add_argument("reader",type=Path)
        p.add_argument("out",type=Path)
        if job=="replay":
            p.add_argument("--panel",type=Path,required=True)
        if job in ("keyboard","terminal"):
            p.add_argument("--share",type=float,choices=(.8,1.),required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True,parents=True)
    if args.job=="capture":
        capture(args.checkpoint,args.out)
    elif args.job=="fit":
        fit(args.checkpoint,args.reader,args.out)
    elif args.job=="replay":
        replay(args.checkpoint,args.reader,args.out,args.panel,torch.device("cuda",0))
    elif args.job=="keyboard":
        keyboard(args.checkpoint,args.reader,args.out,args.share)
    else:
        terminal(args.checkpoint,args.out,args.share)


if __name__=="__main__":
    main()
