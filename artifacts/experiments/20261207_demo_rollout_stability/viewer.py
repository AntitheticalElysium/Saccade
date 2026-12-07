"""Run the existing Saccade viewer with a tested frozen proposal mode."""
import argparse
import importlib
import sys
from unittest.mock import patch

from .proposals import PLAY, Session
from .study import MODES, MARGINS, LIFECYCLE, GUIDANCE, DUAL


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--proposal-mode",choices=[k for k,v in MODES.items() if v[0]>1],required=True)
    parser.add_argument("--lifecycle",choices=("off","stable","latent"),default="latent")
    parser.add_argument("--identity-handoff",action="store_true")
    parser.add_argument("--glimpse-reader",action="store_true")
    args,rest=parser.parse_known_args()
    overrides={"--eye-toggle","--deliberate-eye","--eye-share"}
    if any(option.split("=",1)[0] in overrides for option in rest):
        parser.error("The demo serves the checkpoint's published eye policy")
    count,control,rho=MODES[args.proposal_mode]
    reader=None

    def acquisition(model,cfg,episodes,options,eye):
        nonlocal reader
        if reader is None:
            reader=PLAY.load_reader(options.reader)
        options.capture_fine=args.glimpse_reader
        world=Session(model,cfg,episodes,options,reader,count,control,rho,MARGINS.get(args.proposal_mode,0.),
                      LIFECYCLE.get(args.proposal_mode,0.),eye,GUIDANCE.get(args.proposal_mode,0.),args.proposal_mode in DUAL,
                      args.proposal_mode=="constrained")
        world.allow_eye_toggle=False
        return world

    module=importlib.import_module("artifacts.experiments.20261207_demo_lifecycle.presentation")

    class Display(PLAY.Display):
        def __init__(self,*pos,**kw):
            lifecycle=None if args.lifecycle=="off" else module.Lifecycle(supplement=args.lifecycle=="latent")
            identity=fine=None
            if args.identity_handoff or args.glimpse_reader:
                identity_module=importlib.import_module("artifacts.experiments.20261207_demo_identity_eye.identity")
                identity=identity_module.IdentityGuard(cautious=True)
            if args.glimpse_reader:
                fine_module=importlib.import_module("artifacts.experiments.20261207_demo_identity_eye.fine_cue")
                fine=fine_module.FineCue()
            super().__init__(*pos,**kw,lifecycle=lifecycle,identity=identity,fine_cue=fine)

    with patch.object(PLAY,"Acquisition",acquisition),patch.object(PLAY,"Display",Display),patch.object(sys,"argv",[sys.argv[0],*rest,"--published-eye"]):
        PLAY.main()


if __name__=="__main__":
    main()
