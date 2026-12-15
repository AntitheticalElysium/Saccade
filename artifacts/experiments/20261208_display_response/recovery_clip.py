"""Render one saved red-ghost return before and after the display-only fix."""
import json
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .samples import T, OUT


class SceneSink:
    def draw(self, row):
        return row


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    source = json.loads((OUT/"teleport_attribution.json").read_text())
    case = next(r for r in source["events"] if r["tape"]==0 and r["actor"]=="red" and r["to_player"])
    tape = np.load(T.OUT/"tape0.npz")
    reader = T.PLAY.load_reader(T.READER)
    sup = T.PLAY.Supplement(reader,T.SUP/"hidden-reader.pt")
    cls = T.VIEW.display_class("latent",T.SUP/"phase-reader.pt",True,False,OUT/"response.pt")
    views = [cls(reader,SceneSink(),1,supplement=sup,tracks=T.PLAY.ActorTracks()) for _ in range(2)]
    views[0].recovery=None
    world = SimpleNamespace(score=0,initial_tokens=torch.from_numpy(tape["initial"]).reshape(81,16))
    for view in views:
        view.reset(world)
    center = case["to_frame"]
    scene = []
    for j,(p,h,r) in enumerate(zip(tape["p"],tape["h"],tape["reward"],strict=True),1):
        for view in views:
            view.render(torch.from_numpy(p),float(r),torch.from_numpy(h))
        a,b = [view.frame for view in views]
        assert all(a[key]==b[key] for key in ("phase","lives","pellets","score","frames"))
        if center-16<=j<=center+13:
            scene.append((j,a,b))
        if j>=center+13:
            break
    assert len(scene)==30
    event = next((a,b) for j,a,b in scene if j==center)
    assert event[0]["ghosts"][0] is not None and event[1]["ghosts"][0] is None
    remake = T.PLAY.Remake(1,0)
    writer = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","476x346",
                               "-r","6","-i","-","-an","-c:v","libx264","-threads","2","-pix_fmt","yuv420p",
                               "-movflags","+faststart",str(OUT/"ghost-return-fix.mp4")],stdin=subprocess.PIPE)
    try:
        title=ImageFont.truetype("DejaVuSans.ttf",15)
        body=ImageFont.truetype("DejaVuSans.ttf",12)
        for j,a,b in scene:
            image=Image.new("RGB",(476,346),"#171c23")
            pen=ImageDraw.Draw(image)
            for x,t,row in ((9,"Previous display",a),(243,"Updated display",b)):
                pen.text((x,8),t,font=title,fill="#f4f6fb")
                image.paste(Image.fromarray(remake.draw(row)),(x,31))
            text = ("Red's distant return is disputed" if j==center else
                    f"Same sampled observations  |  replay step {j}")
            pen.text((9,327),text,font=body,fill="#dde5ed")
            writer.stdin.write(image.tobytes())
            if j==center:
                image.save(OUT/"ghost-return-fix.png")
                for _ in range(5):
                    writer.stdin.write(image.tobytes())
    finally:
        writer.stdin.close()
        status=writer.wait()
        remake.close()
    if status:
        raise RuntimeError("Replay encoding failed")


if __name__=="__main__":
    main()
