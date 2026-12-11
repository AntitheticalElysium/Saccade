"""Build the three-page mathematical note with the bundled ReportLab runtime."""
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, Table, TableStyle

HERE=Path(__file__).resolve().parent
for family,name in (("Serif","DejaVuSerif"),("Sans","DejaVuSans"),("Bold","DejaVuSans-Bold")):
    pdfmetrics.registerFont(TTFont(family,"/usr/share/fonts/TTF/"+name+".ttf"))
c=canvas.Canvas(str(HERE/"Associative_memory_note.pdf"),pagesize=(595,842))
c.setTitle("Normalized reconstruction and reusable values in Hebbian linear attention")
c.setAuthor("Saccade project · research note")
dark="#142c38"; accent="#12635f"; gray="#4b6269"; line="#b7ceca"
x=53;width=489
body=ParagraphStyle("body",fontName="Serif",fontSize=10.2,leading=15.2,textColor=HexColor(dark))
small=ParagraphStyle("small",fontName="Sans",fontSize=8.5,leading=12.7,textColor=HexColor(gray))
math=ParagraphStyle("math",fontName="Serif",fontSize=12.2,leading=17,textColor=HexColor(accent))
def page(n,tag):
    global y
    c.setFillColor(HexColor(accent));c.setFont("Bold",9);c.drawString(x,799,"SACCADE   /   RESEARCH NOTE")
    c.setFont("Sans",9);c.drawRightString(542,799,tag)
    c.setStrokeColor(HexColor(line));c.line(x,786,542,786);c.line(x,48,542,48)
    c.setFont("Sans",8);c.setFillColor(HexColor(gray));c.drawString(x,32,"Guo et al. · arXiv:2612.03155v1    |    11 December 2026")
    c.drawRightString(542,32,f"{n} / 3");y=760

def title(s):
    global y
    for row in s.split('|'):
        c.setFont("Bold",22);c.setFillColor(HexColor(dark));c.drawString(x,y-17,row);y-=28
    y-=7

def head(s):
    global y
    y-=3;c.setFont("Bold",12);c.setFillColor(HexColor(accent));c.drawString(x,y-10,s);y-=20

def par(s,style=body,gap=9):
    global y
    for src,dst in [("gᵢⱼ","g<sub>ij</sub>"),("gᵢℓ","g<sub>il</sub>"),("v𝑐","v<sub>c</sub>"),("vᵦ","v<sub>b</sub>"),("vₐ","v<sub>a</sub>"),("ℓ","l"),("kᵢ","k<sub>i</sub>"),("kⱼ","k<sub>j</sub>"),("dₖ","d<sub>k</sub>"),("dᵥ","d<sub>v</sub>"),("Wπ","W<sub>π</sub>"),("Σᵢ","Σ<sub>i</sub>"),("cᵢ","c<sub>i</sub>"),("ᵀ","<super>T</super>")]:
        s=s.replace(src,dst)
    p=Paragraph(s,style);_,h=p.wrap(width,750);y-=h;p.drawOn(c,x,y);y-=gap
    if y<45:raise ValueError(f"page overflow at {s[:35]}: {y}")
def eq(s):par(s,math,10)
def table(rows,widths):
    global y
    tbl=Table(rows,colWidths=widths)
    tbl.setStyle(TableStyle([('FONTNAME',(0,0),(-1,0),'Bold'),('FONTNAME',(0,1),(-1,-1),'Sans'),('FONTSIZE',(0,0),(-1,-1),8.8),
       ('BACKGROUND',(0,0),(-1,0),HexColor('#dbebe7')),('TEXTCOLOR',(0,0),(-1,-1),HexColor(dark)),('ROWBACKGROUNDS',(0,1),(-1,-1),[HexColor('#f4f7f6'),HexColor('#ffffff')]),('ALIGN',(1,0),(-1,-1),'RIGHT'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    _,h=tbl.wrap(width,700);y-=h;tbl.drawOn(c,x,y);y-=12
def done():
    if y<50:raise ValueError(y)
    c.showPage()

page(1,"Exact reconstruction")
title("Normalized reconstruction and reusable|values in Hebbian linear attention")
par("A response to the exact-reconstruction question in §8, followed by a bounded-reuse variant of the identification problem. All guarantees concern exact cues and a fixed, known vocabulary of distinct unit values.")
head("1    The exact capacity after output normalization")
par("Let K have N distinct unit rows kᵢ in dimension dₖ, let the distinct values vₐ have unit norm in dimension dᵥ, and write Wπ as the sum of the N value–key outer products for permutation π. The read divides Wπkᵢ by its norm, with a zero read mapped to zero, as in §1.1 of v1.")
eq("Exact normalized capacity = dₖ + 1,    for dₖ, dᵥ ≥ 2.")
par("Proof. Suppose every permutation reconstructs exactly. Fix a query i and its assigned value vₐ. Its raw output must be a positive multiple of vₐ. For two other slots j and ℓ, interchange the values vᵦ and v𝑐. The difference of the two outputs is")
eq("(gᵢⱼ − gᵢℓ)(vᵦ − v<sub>c</sub>),    where gᵢⱼ = ⟨kᵢ, kⱼ⟩.")
par("Both outputs lie on the same ray. If gᵢⱼ and gᵢℓ differed, every pairwise difference among the N − 1 remaining values would be parallel to vₐ, since π may assign any two of them to these slots. For N ≥ 4 this puts at least three distinct unit points on one affine line. A line intersects a Euclidean sphere in at most two points.")
par("Hence each Gram row has constant off-diagonal weight. Symmetry gives one common c, and distinct unit keys give c &lt; 1. On the subspace orthogonal to the all-ones vector, the Gram matrix acts as (1 − c)I. Its rank is at least N − 1 and at most dₖ. For N ≤ 3 the bound follows directly from dₖ ≥ 2.")
par("For attainment, use the authors’ dₖ-dimensional regular simplex and any N = dₖ + 1 distinct zero-sum unit values, for example a regular N-gon in a plane. Each raw read equals (1 + 1/dₖ)vₐ. Normalization recovers vₐ for every π. This settles the exact part of the question as posed in v1; its approximate part remains open.")
par("Provenance. The upper-bound argument and two finite permutation constructions on page 3 were supplied in a companion investigation. We independently checked the derivation and numerical margins. This note makes no publication-priority claim.",small)
done()

page(2,"Identification with label reuse")
title("How much value reuse can one|linear read support?")
par("Use N fixed unit keys and N fixed unit output labels. An assignment f can use each label up to b times. The read must beat every other label in the full vocabulary, including unused labels, for every allowed assignment. Repeated observations of the same key are a different operation.")
head("2    Unrestricted assignments")
par("Even if a different W may be chosen freely for each assignment, N ≤ dₖ is necessary. Correct identification of two labels u and v requires the prescribed signs of kᵢᵀWᵀ(u − v). For N &gt; dₖ there is a dependence Σᵢ cᵢkᵢ = 0 on at most dₖ + 1 keys. Assign u/v by the signs of its nonzero coefficients and use fresh labels elsewhere. Strict identification makes the inner product of the dependence with Wᵀ(u − v) positive, a contradiction. This works already for a cap b ≥ dₖ + 1. Orthogonal keys attain dₖ by the Hebbian write. This is homogeneous linear separation in the sense of Cover.")
par("One duplicate already defeats a particular permutation construction. Theorem 31’s root blocks contain k and −k. Assign both the same value a and leave one label unused. Against any rival b their two linear score gaps sum to zero. Both queries cannot strictly win, regardless of the other assignments or the writing algorithm.")
head("3    Bounded reuse with a positive margin")
par("Fix b. Let q be a power of two, d = q², and choose a power of two h ≥ 2b, with h dividing q. Divide the coordinates into q/h disjoint blocks of hq coordinates indexed by (x,y), for h distinct x in F<sub>q</sub> and all q values of y. In each block take s slopes and all q intercepts. The unit key for a line y = ax + t places 1/√h at its h incidences. Distinct lines meet at most once. Use the first N values from the real mutually unbiased bases of Appendix B. They have coherence μ = 1/q or better.")
par("There are N = ds/h keys. Off-diagonal key overlaps are 0 or 1/h and sum to s − 1 per row. Against a competitor with c ≤ b overlapping copies, the correct self-term plus those copies is (1 − c/h)(1 − ⟨vₐ,vᵦ⟩). Other correct copies help. Every other label has score advantage at least −2μ. Therefore every raw Hebbian read has margin at least")
eq("(1 − b/h)(1 − μ) − 2μ(s − 1).")
par("Choose s = q/8 + 1 for q ≥ 8 and the smallest power of two h ≥ 2b. For b ≤ q/2, h divides q and N ≤ qd, so the required values exist. The margin is at least 1/4 − 1/(2q), and N ≥ d<super>3/2</super>/(32b). For fixed b this gives Ω(d<super>3/2</super>) keys with a constant raw score margin. Padding from the next lower power of four gives the same asymptotic order at other widths.")
par("The key construction uses the constant-weight incidence encoding familiar from Kautz–Singleton superimposed codes. The bounded-reuse claim concerns the combination with the paper’s output code and linear decoder.",small)
done()

page(3,"A finite certificate")
title("320 keys at width 256 with|two uses per output label")
par("Choose q = 16, h = 4 and five slopes. Four blocks of 80 lines give 320 keys. Take all 256 values of the first basis in Appendix B and 64 of the second. A query has sixteen other keys with overlap 1/4. All remaining key overlaps vanish.")
par("If target and rival are in the same basis, their direct gap is 1. At most two neighbors can carry the rival. The remaining neighbors can reduce the score by at most 2/16 each, before the 1/4 key weight. With two rival copies the resulting bound is 1 − 2/4 − (14/4)(2/16) = 1/16. Fewer rivals increase the bound. If the target and rival are in different bases, any third label has advantage at least −1/16, since it belongs to one of those two bases. The lower bound is then (1 − 2/4)(1 − 1/16) − (14/4)(1/16) = 1/4.")
par("The smaller bound is attained. In the supplied indexing, take query 0, target 0 and rival 4. Two neighbors carry the rival; the other fourteen carry seven labels of advantage −2/16 twice each. Complete the assignment on the zero-overlap keys within the cap. Direct multiplication of its dense W gives the gap 1/16.")
head("Exhaustive worst score gaps, by assignment family")
table([["Keys","Width","Count","Permutation","≤2 uses"],
       ["Root blocks, Thm. 31","64","128","0.75000","0"],
       ["Pentagons","64","160","0.12285","−0.68269"],
       ["Root blocks, Thm. 31","256","768","0.15625","−1.18750"],
       ["Ten icosahedron vertices¹","256","852","0.00193","−1.28574"],
       ["Affine lines, this note","256","320","0.28125","0.06250"]],[191,51,56,96,95])
par("¹ Five antipodal axes in each of 85 orthogonal three-dimensional blocks, plus a final antipodal pair. Positive entries certify every allowed assignment. A negative entry gives a failing assignment. For a cap of two, reserve one copy of the target and allow two copies of every other label. Pair the positive and negative off-diagonal weights with the most adverse available advantages, padding unused slots with zero weights. This extends the sorting oracle in Theorem 39. The implementation also checks it by enumerating all allowed assignments on a six-key fixture.",small)
head("References and reproducibility")
par('<link href="https://arxiv.org/pdf/2612.03155v1" color="#12635f">Guo, Hardikar, Dennis, Patil &amp; Shabahang (2026), Linear Attention Has Superlinear Capacity, v1.</link> Sections 1–2, 5–6 and 8, Appendices A–B. <link href="https://doi.org/10.1109/TIT.1964.1053689" color="#12635f">Kautz &amp; Singleton (1964), Nonrandom Binary Superimposed Codes.</link> <link href="https://www-isl.stanford.edu/people/cover/papers/paper2.pdf" color="#12635f">Cover (1965), Geometrical and Statistical Properties of Systems of Linear Inequalities with Applications in Pattern Recognition.</link>',small)
par("The accompanying NumPy programs certificate.py and witness.py build the codes, minimize the margins, and check the explicit binding. Values are unit vectors. All margins are raw dot-product advantages at exact keys.",small)
done();c.save()
