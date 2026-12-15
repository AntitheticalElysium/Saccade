"""A one-page sharable empirical companion to the mathematical note."""
import json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

p=Path(__file__).parent
for f,n in (("CSBody","DejaVuSerif"),("CSTitle","DejaVuSans-Bold"),("CSCaption","DejaVuSans")):
    pdfmetrics.registerFont(TTFont(f,"/usr/share/fonts/TTF/"+n+".ttf"))
c=Canvas(str(p/'Craftax_case_study.pdf'),pagesize=(595,842))
c.setTitle("A test of associative capacity in a trained spatial memory")
c.setAuthor("Saccade project · empirical case study")
dark="#142c38";accent="#12635f";muted="#4b6269"
def text(x,y,content,size=10,font="CSBody",color=dark):
    c.setFillColor(HexColor(color));c.setFont(font,size);c.drawString(x,y,content)
def para(y,content,cap=False):
    s=ParagraphStyle('p',fontName="CSCaption" if cap else "CSBody",fontSize=8.4 if cap else 10.3,leading=12.5 if cap else 15.1,textColor=HexColor(muted if cap else dark))
    box=Paragraph(content,s);_,h=box.wrap(489,750);box.drawOn(c,53,y-h);return y-h
text(53,800,"SACCADE   /   EMPIRICAL CASE STUDY",9,"CSTitle",accent)
text(436,800,"11 December 2026",9,"CSCaption",muted)
c.setStrokeColor(HexColor('#b7ceca'));c.line(53,786,542,786)
text(53,753,"A test of associative capacity",23,"CSTitle")
text(53,723,"in a trained spatial memory",23,"CSTitle")
y=para(697,'Guo et al. distinguish identifying the right stored vector from reconstructing its contents. We tested both on Saccade, a Craftax world model whose denoiser consumes continuous spatial memories. Four trained ridge stores each use 256 key features and return a 1,312-dimensional view payload.')
y-=20;text(53,y,"01   Changing the geometry really does improve identification",12,"CSTitle",accent)
q=json.load(open(p/'run'/'whitening.json'))['summary']['stress'];raw=q['original']['top1']*100;w=q['distinct_1e-05']
y=para(y-12,f'On 12 selected high-load episodes, we stored one normalized mean payload per distinct learned address and queried the exact keys. Raw Hebbian top-1 accuracy was {raw:.2f}%. Whitening the same keys with a single TRAIN-fitted transform raised it to {100*w["top1"]:.1f}%. The values and bindings were identical. Even the best scalar rescaling chosen separately with access to each target left {100*w["oracle_rescale_unit_rmse"]:.1f}% unit-vector RMS error. These are medians over 48 episode–store cases and measure actual bindings, with the value catalogue supplied for identification.')
y-=20;text(53,y,"02   Low-energy key directions matter on long histories",12,"CSTitle",accent)
y=para(y-12,'Keeping 128 principal directions preserved over 99.87% of TRAIN key energy. Archived-cell denoising error changed by +0.09% on the usual 48-game panel and +68.05% on a high-load panel. Holding the same 16 queried views fixed and adding other observed views isolates interference from a change in targets.')
wimg=465;himg=wimg*661/1632
c.drawImage(str(p/'run'/'load_and_quality.png'),65,y-himg-5,width=wimg,height=himg)
y-=himg+15
y=para(y,'Left: median over 12 games × 4 stores. Right: error relative to the native full-width ridge, with 95% episode-bootstrap intervals. Negative values favour the table. The first high-load panel has 282–369 distinct poses; the replication uses 231–281 and a second trained checkpoint on disjoint games.',True)
y-=17;text(53,y,"03   Keep the continuous value at the selected address",12,"CSTitle",accent)
y=para(y-12,'Our bounded control preserved learned view/cell alignment and retained a weighted FP16 mean per address. It held 702 addresses in the same persistent bank bytes. Archived error fell 12.96% on the first stress panel and 4.87% on the replication. Keeping native writes fixed gave nearly the same gains. This is an indexed-table alternative, outside the paper’s single-linear-head guarantee. Actor returns and continuous-odometry deployment remain untested.')
c.line(53,47,542,47)
para(39,'<link href="https://arxiv.org/pdf/2612.03155v1" color="#12635f">Guo et al., Linear Attention Has Superlinear Capacity, v1</link>   ·   <link href="https://arxiv.org/abs/2610.17434" color="#12635f">World-T3</link>',True)
assert y>52,y
c.showPage();c.save()
