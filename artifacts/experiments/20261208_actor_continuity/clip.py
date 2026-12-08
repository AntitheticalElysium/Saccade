"""Silent paired trajectories from the actual display coordinates, with anonymized markers."""
import argparse
import subprocess
import cv2
import numpy as np
from .tapes import OUT, TRACK


COLORS = [(110,238,255),(102,151,255),(222,154,255),(175,218,107),(255,183,97)]
WHITE, MUTED = (237,241,244),(158,177,194)


def label(img,text,x,y,size=.6,color=WHITE,weight=1):
    cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,weight,cv2.LINE_AA)


def panel(img, left, x, phase, t, title, actor):
    cv2.rectangle(img,(left,100),(left+568,681),(32,42,54),-1)
    label(img,title,left+24,138,.76,WHITE,2)
    label(img,["PLAY","WAIT","PAUSE","NEXT","END","OTHER"][phase[t]],left+462,136,.49,MUTED)
    origin=np.array([left+24,153])
    for i in range(0,289,32):
        s=int(i*1.8)
        cv2.line(img,tuple(origin+[s,0]),tuple(origin+[s,518]),(43,56,68))
        cv2.line(img,tuple(origin+[0,s]),tuple(origin+[518,s]),(43,56,68))
    def pixel(p):
        return tuple((origin+p*1.8).round().astype(int))
    for k,c in enumerate(COLORS):
        for j in range(max(t-12,1),t+1):
            a,b=x[j-1,k],x[j,k]
            if not np.isfinite([a,b]).all() or TRACK.distance(a,b)>16 or abs(a[0]-b[0])>128:
                continue
            col=tuple(int(z*(.38+.62*(12+j-t)/12)) for z in c)
            cv2.line(img,pixel(a),pixel(b),col,3,cv2.LINE_AA)
        if np.isfinite(x[t,k]).all():
            loc=pixel(x[t,k])
            cv2.circle(img,loc,9 if k==0 else 7,c,-1,cv2.LINE_AA)
            if k==actor:
                cv2.circle(img,loc,15,WHITE,2,cv2.LINE_AA)
    a,b=x[t-1,actor],x[t,actor]
    if np.isfinite([a,b]).all():
        d=TRACK.distance(a,b)
        if d>16:
            cv2.arrowedLine(img,pixel(a),pixel(b),(255,104,102),3,cv2.LINE_AA,tipLength=.11)
        label(img,f"Step distance  {d:.1f} px",left+24,718,.64, WHITE if d<=16 else (255,104,102),2)
    else:
        label(img,"Gap in track",left+24,718,.64,MUTED)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("mode")
    args=p.parse_args()
    examples=[]
    for f in sorted(OUT.glob(args.tag+"-*.npz")):
        if int(f.stem.split("-")[-1])<6:
            continue
        tape=dict(np.load(f))
        old,new=tape["baseline"],tape[args.mode]
        phase=tape["phase"]
        for k in range(5):
            d=TRACK.distance(old[:-1,k],old[1:,k])
            now=TRACK.distance(new[:-1,k],new[1:,k])
            select=(d>16)&(now<=14)&(phase[:-1]==0)&(phase[1:]==0)
            for i in np.flatnonzero(select)+1:
                if 15<=i<len(old)-16:
                    examples.append((float(d[i-1]),str(f.stem),int(i),k))
    selected=[]
    for player in (True,False,True,False):
        for example in sorted(examples,reverse=True):
            _,name,i,k=example
            if (k==0)==player and all(n!=name or abs(i-j)>25 for _,n,j,_ in selected):
                selected.append(example)
                break
    if not selected:
        raise RuntimeError("No paired examples with a visible correction")
    print(selected,flush=True)
    writer=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                             "-s","1240x790","-r","24","-i","-","-an","-c:v","libx264","-crf","17",
                             "-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(OUT/"tracking.mp4")],
                            stdin=subprocess.PIPE)
    for _,name,i,k in selected:
        data=dict(np.load(OUT/(name+".npz")))
        for t in range(i-14,i+16):
            canvas=np.full((790,1240,3),(18,25,34),np.uint8)
            label(canvas,"Saccade  /  Motion audit",40,49,1.,WHITE,2)
            label(canvas,"Matched observations    /    Paused on jumps",40,81,.56,MUTED)
            kind="Player" if k==0 else f"Other track {k}"
            label(canvas,kind,740,51,.76,COLORS[k],2)
            label(canvas,f"Replay {name.split('-')[-1]}   /   Step {t}",956,51,.62)
            panel(canvas,40,data["baseline"],data["phase"],t,"Earlier display",k)
            panel(canvas,632,data[args.mode],data[args.mode+"_phase"],t,"Updated display",k)
            label(canvas,"White ring shows the selected track. Red marks a jump over 16 px. Selected examples.",40,764,.55,MUTED)
            for sub in range(4 if t!=i else 20):
                writer.stdin.write(canvas.tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("Encoding failed")


if __name__=="__main__":
    main()
