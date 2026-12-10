"""Run the existing Saccade viewer with a tested frozen proposal mode."""
import argparse
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from .proposals import PLAY, Session
from .study import MODES, MARGINS, LIFECYCLE, GUIDANCE, DUAL


def qualified_eye(checkpoint, _shadow=None):
    saved=torch.load(checkpoint,map_location="cpu",weights_only=False,mmap=True)
    eye=saved["fixation_controller"]
    report=checkpoint.with_name("eye_qualification.jsonl")
    matches=[row for line in report.read_text().splitlines() if (row:=json.loads(line))["accepted"]
             and row["frames"]==saved["state"]["frames"] and row["version"]==eye["version"]
             and row["fraction_tested"]==.8]
    if len(matches)!=1:
        raise ValueError("The checkpoint candidate needs an accepted 80% qualification for its exact version")
    return eye["candidate"],eye["mean"],eye["std"],eye["settings"]["temperature"],.8


def make_world(mode, model, cfg, episodes, options, reader, eye, glimpse_reader=False):
    count,control,rho=MODES[mode]
    options.capture_fine=glimpse_reader
    prefix=[]
    hook=None
    if getattr(options,"response_reader",None):
        def remember(_module,_args,percept):
            prefix.extend(percept.p[0,-20:].detach().float().cpu().unbind(0))
            del prefix[:-20]
        hook=model.perception.register_forward_hook(remember)
    try:
        world=Session(model,cfg,episodes,options,reader,count,control,rho,MARGINS.get(mode,0.),
                      LIFECYCLE.get(mode,0.),eye,GUIDANCE.get(mode,0.),mode in DUAL,mode=="constrained")
    finally:
        if hook is not None:
            hook.remove()
    if prefix:
        world.response_prefix=prefix[:-1]
        world.title="Saccade imagination (temporal reader)"
    world.allow_eye_toggle=False
    return world


def display_class(lifecycle, phase_reader, identity_handoff, glimpse_reader, response_reader=None):
    module=importlib.import_module("artifacts.experiments.20261207_demo_lifecycle.presentation")

    class Display(PLAY.Display):
        def __init__(self,reader,*pos,**kw):
            if response_reader is not None:
                online=importlib.import_module("artifacts.experiments.20261208_display_response.online")
                recovery=importlib.import_module("artifacts.experiments.20261208_display_response.display_recovery")
                response=online.OnlineReader(reader,phase_reader,response_reader)
                super().__init__(reader,*pos,**kw,lifecycle=response.presentation.life,response=response,
                                 recovery=recovery.Recovery())
                return
            phase=None if lifecycle=="off" else module.Lifecycle(lifecycle=="latent",phase_reader,reader)
            identity=fine=None
            if identity_handoff or glimpse_reader:
                identity_module=importlib.import_module("artifacts.experiments.20261207_demo_identity_eye.identity")
                identity=identity_module.IdentityGuard(cautious=True)
            if glimpse_reader:
                fine_module=importlib.import_module("artifacts.experiments.20261207_demo_identity_eye.fine_cue")
                fine=fine_module.FineCue()
            continuity = PLAY.DisplayContinuity() if phase_reader is not None and identity_handoff else None
            super().__init__(reader,*pos,**kw,lifecycle=phase,identity=identity,fine_cue=fine,continuity=continuity)

    return Display


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--proposal-mode",choices=[k for k,v in MODES.items() if v[0]>1],required=True)
    parser.add_argument("--lifecycle",choices=("off","stable","latent"),default="latent")
    parser.add_argument("--identity-handoff",action="store_true")
    parser.add_argument("--glimpse-reader",action="store_true")
    parser.add_argument("--phase-reader",type=Path)
    parser.add_argument("--response-reader",type=Path)
    parser.add_argument("--qualified-eye",action="store_true")
    args,rest=parser.parse_known_args()
    if args.response_reader and (not args.phase_reader or args.lifecycle!="latent" or args.glimpse_reader):
        parser.error("The temporal reader uses latent lifecycle and a matching phase reader")
    if args.qualified_eye and args.lifecycle=="latent" and args.phase_reader is None:
        parser.error("The qualified-eye demo requires a checkpoint-matched --phase-reader for latent lifecycle")
    overrides={"--eye-toggle","--deliberate-eye"}
    if not args.qualified_eye:
        overrides.add("--eye-share")
    if any(option.split("=",1)[0] in overrides for option in rest):
        parser.error("The demo serves the checkpoint's published eye policy")
    reader=None

    def acquisition(model,cfg,episodes,options,eye):
        nonlocal reader
        if reader is None:
            reader=PLAY.load_reader(options.reader)
        options.phase_reader=args.phase_reader
        options.response_reader=args.response_reader
        world=make_world(args.proposal_mode,model,cfg,episodes,options,reader,eye,args.glimpse_reader)
        if args.identity_handoff and args.phase_reader is not None and not args.response_reader:
            world.title="Saccade imagination (continuous tracking)"
        return world

    display=display_class(args.lifecycle,args.phase_reader,args.identity_handoff,args.glimpse_reader,args.response_reader)
    load_eye=qualified_eye if args.qualified_eye else PLAY.OVERLAY.get_eye
    with patch.object(PLAY,"Acquisition",acquisition),patch.object(PLAY,"Display",display), \
            patch.object(PLAY.OVERLAY,"get_eye",load_eye),patch.object(sys,"argv",[sys.argv[0],*rest,"--published-eye"]):
        PLAY.main()


if __name__=="__main__":
    main()
