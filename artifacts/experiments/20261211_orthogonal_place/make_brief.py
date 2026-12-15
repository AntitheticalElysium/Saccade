"""Generate the author-facing empirical brief from archived numerical receipts."""
import argparse
import json
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

parser=argparse.ArgumentParser();parser.add_argument('--preview',type=Path);args=parser.parse_args()
root=Path(__file__).resolve().parent
run=root/'run'
paired=json.loads((run/'paired.json').read_text())
contrast=json.loads((run/'contrasts.json').read_text())
inter=json.loads((run/'interference.json').read_text())
dreams=json.loads((run/'dreams.json').read_text())
for family,path in [('Body','DejaVuSans'),('Bold','DejaVuSans-Bold'),('Title','DejaVuSerif')]:
    pdfmetrics.registerFont(TTFont(family,'/usr/share/fonts/TTF/'+path+'.ttf'))
W,H=612,792
out=root/'output/pdf';out.mkdir(parents=True,exist_ok=True)
c=Canvas(str(args.preview or (out/'Saccade_place_memory.pdf')),pagesize=(W,H))
c.setTitle('How much does a new write disturb memory?')
c.setAuthor('Saccade project')
ink='#162b35';muted='#455c64';aqua='#007464';light='#d7e3e2';orange='#ad4a2f'
def line(x1,y1,x2,y2,color=light,width=0.8):
    c.setStrokeColor(HexColor(color));c.setLineWidth(width);c.line(x1,y1,x2,y2)
def text(x,y,s,size=10,font='Body',color=ink):
    c.setFillColor(HexColor(color));c.setFont(font,size);c.drawString(x,y,s)
def paragraph(y,s,size=9.8,width=514,leading=None):
    o=Paragraph(s,ParagraphStyle('p',fontName='Body',fontSize=size,leading=leading or size*1.48,textColor=HexColor(ink)))
    _,h=o.wrap(width,760);o.drawOn(c,49,y-h);return y-h
def header(page,title):
    text(49,755,'Saccade  /  Craftax spatial memory',9,'Bold',aqua)
    text(517,755,f'{page} / 2',9,'Body',muted);line(49,744,563,744)
    text(49,702,title,22,'Title');return 676
def label(y,s):
    text(49,y,s,12,'Bold',aqua);return y-12
def interval(v):
    lo,hi=v['ci'];return f"{v['delta']:+.1f}%  [{lo:+.1f}, {hi:+.1f}]"
def footer():
    line(49,53,563,53)
    text(49,35,'Guo et al.  ·  Linear Attention Has Superlinear Capacity  ·  arXiv:2612.03155v1',9,'Body',muted)
    c.linkURL('https://arxiv.org/pdf/2612.03155v1',(49,29,535,46),relative=0)
    c.showPage()

y=header(1,'How much does a new write disturb memory?')
y=paragraph(y,'We used the real mutually unbiased bases in Guo et al. (§4.2 and Appendix B) to store continuous view features in a trained world model. The distinguishing benefit is a smaller worst disturbance to earlier views each time the memory binds a new place.')
y=label(y-30,'The memory update')
y=paragraph(y,'Saccade’s learned location and camera correspondence identify which stored view can supply a cell. Each of four denoiser stores binds its own 1,312-dimensional view features to a code in a 256-dimensional matrix. The first 256 distinct addresses occupy orthogonal directions. Later addresses take an unused direction in the next basis. We choose the direction that requires the smallest correction to the current matrix.')
y=paragraph(y-10,'When a new address is written, every address in a different complete basis receives exactly 1/16 of the correction magnitude. The allocation uses the observed feature and the current fast weights. It has no access to future queries or terrain labels.')
y=label(y-31,'What changed on actual writes')
y=paragraph(y,'We replayed 2,564 new-address writes across four stores in 12 high-load episodes. The control used random orthogonal bases constrained to preserve the common direction, with the identical allocation, width and update. Each estimate compares the two at the same write events.')
# Draw three estimates with 95% episode-bootstrap intervals.
rows=[('Largest change to an older view','largest_old_read_change'),('Largest change / old view norm','largest_fractional_old_read_change'),('RMS change across old views','rms_old_read_change')]
left,right=277,501
def x(v):return left+(v+75)/80*(right-left)
cy=y-30
for title,key in rows:
    v=inter[key];pt=v['mub_vs_balanced_pct'];lo,hi=v['ci']
    text(49,cy-3,title,8.4,'Body');line(x(-75),cy,x(5),cy,'#e1e9e7')
    line(x(0),cy-8,x(0),cy+8,'#758b91');line(x(lo),cy,x(hi),cy,aqua,2)
    c.setFillColor(HexColor(aqua));c.circle(x(pt),cy,3.2,fill=1,stroke=0)
    text(513,cy-3,f'{pt:+.1f}%',9,'Bold');cy-=27
y=paragraph(cy-1,'Negative values mean less interference. The first metric averages the largest disturbance at each insertion. Against native ridge, the largest disturbance after the trained denoiser read-in fell 61.1%, while RMS disturbance rose 70.6%. Measured against the older observations themselves, the worst rise in reconstruction error per write fell 50.6% versus balanced random and 57.2% versus ridge.',8.8)
y=label(y-29,'What the result extends')
y=paragraph(y,'The paper studies finite key and value vocabularies under arbitrary reassignment. Here the denoiser learns continuous values, revisits produce repeated writes, and a separate learned system supplies the address. We use the paper’s structured value vocabulary as address codes for a continuous payload. The delta update follows established fast-weight work (Schlag, Irie &amp; Schmidhuber, 2021). Choosing the address code by the observed correction is the Saccade extension.')
assert y>60,y;footer()

y=header(2,'What the denoiser gained')
y=paragraph(y,'All arms started from the same trained four-store checkpoint. Each ran 112 AP1 updates on 163,840 observations per training seed. The evaluator then supplied matched actions, fixation windows, histories and diffusion noise. Pixel error compares Saccade’s decoded prediction with actual pixels in the next observation.')
y=label(y-30,'Archived-cell pixel error relative to trained ridge')
xcols=[49,257,413]
for x0,s in zip(xcols,('Evaluation cohort','Training seed 73034','Training seed 94673')):
    text(x0,y-7,s,8.6,'Bold')
y-=17;line(49,y,563,y)
for title,panel,mask in [('High-load held-out monitor','replicate','archive'),('High-load DEV','load','archive'),('Ordinary DEV','ordinary','archive'),('Previously observed changes','changes','changed'),('Missing 10% of motion increments','replicate_drift','archive')]:
    y-=18;text(49,y,title,8.1)
    for x0,seed in zip(xcols[1:],(73034,94673)):
        key=f'mub_min_{seed}_{panel}'
        if args.preview and key not in paired:
            text(x0,y,'Pending',8.0,color=muted)
        else:
            text(x0,y,interval(paired[key][mask]['rgb']),8.0)
y=paragraph(y-13,'Negative values favor the compact bank. Brackets are paired 95% episode-bootstrap intervals. The high-load monitor has 16 episodes and 341 archived cell targets. The changes panel contains 4,083 scored cell occurrences in 24 episodes. Two training seeds share one starting world.',8.8)
y=label(y-28,'Which part explains the gain?')
fixed=contrast['mub_min vs mub_0_replicate']['archive']['rgb']
rnd=contrast['mub_min vs balanced_min_0_replicate']['archive']['rgb']
y=paragraph(y,f'On the frozen high-load world, using the first eligible write to choose a code changed pixel error by {interval(fixed)} relative to assigning codes in order. Against an equally adaptive, sum-preserving random basis, the difference was {interval(rnd)}. The allocator explained much of the average gain. A second frozen world reproduced a 17.4% reduction on the same panel. On 16 untouched, lower-load episodes its error changed by −0.4% [−6.1, +5.0].')
y=label(y-28,'Budget and limits')
y=paragraph(y,'Fast weights plus directory and write statistics occupy 2.80 MB per live stream versus 7.47 MB for native ridge. The compact implementation also uses a shared 0.72 MB codebook and the existing sightings history. Four stores share the same codebook and keep separate contents and allocations. The signed Walsh transform scored four sets of 256 candidates in 0.066 ms versus 0.164 ms with tensor-core multiplication. It matched all 2,564 real allocation choices. The complete live bank took 5.40 ms per step versus 4.52 ms for ridge on one stream.')
y=paragraph(y-10,'The experimental directory holds 702 learned addresses. Motion corruption can make the router select the wrong physical cell with high confidence. The compact code protects stored values from interference once addressed. A memory read from the wrong place can still harm prediction.')
if all(f'mub_min_{seed}' in dreams for seed in (73034,94673)):
    a,b=(dreams[f'mub_min_{seed}']['own']['rgb']['full'] for seed in (73034,94673))
    y=paragraph(y-10,f'In 32-step self-fed dreams with the learned gaze, pixel error changed by {interval(a)} and {interval(b)} across the two training seeds. Each comparison paired four draws on 12 roots under recorded motion and commands. Autonomous task returns and from-scratch performance remain open.',8.8)
elif not args.preview:
    raise ValueError('Final publication requires both trained compact rollout evaluations')
assert y>60,y;footer()
c.save()
