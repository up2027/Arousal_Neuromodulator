#!/usr/bin/env python3
# Figure 2: panel a = shared-response map (61), panels b-e = Figure2_idiosyncratic (52), relabelled b-e.
# Pixel positions assume the default output sizes of 52 and 61.
# Input:  output/figures/Figure_shared_response.png (61), output/figures/Figure2_idiosyncratic.png (52)
# Output: output/figures/Figure2_main.png
# Run:    python3 62_figure2_compose.py


import numpy as np
from PIL import Image, ImageDraw, ImageFont
SHARED="output/figures/Figure_shared_response.png"
PANELS="output/figures/Figure2_idiosyncratic.png"
OUTF="output/figures/Figure2_main.png"
from matplotlib import font_manager as fm
BOLD = fm.findfont(fm.FontProperties(family=["Liberation Sans", "DejaVu Sans"], weight="bold"))
REG = fm.findfont(fm.FontProperties(family=["Liberation Sans", "DejaVu Sans"]))
def flat(p):
    im=Image.open(p).convert('RGBA'); bg=Image.new('RGBA',im.size,'white'); bg.alpha_composite(im); return bg.convert('RGB')
S=flat(SHARED); O=flat(PANELS); W=O.size[0]
Oa=np.asarray(O).astype(int).sum(2)<200
d=ImageDraw.Draw(O); fL=ImageFont.truetype(BOLD,78)
for old,new,(x0,x1,y0,y1) in [('a','b',(55,105,80,140)),('b','c',(1470,1520,50,120)),('c','d',(55,105,1725,1795)),('d','e',(2175,2224,1725,1795))]:
    ys,xs=np.where(Oa[y0:y1,x0:x1]); left=x0+xs.min(); base=y0+ys.max()
    d.rectangle([x0,y0,x1,y1],fill='white')
    d.text((left,base+1),new,font=fL,fill='black',anchor='ls')
rows=[(96,313),(427,643),(758,974),(1089,1305),(1419,1635)]
cols={'LL':(365,798),'LM':(819,1252),'RM':(1273,1706),'RL':(1727,2160)}
info=[("Sherlock","16 viewers","189/200 regions"),("Film Festival","15 viewers","195/200 regions"),
      ("NNDb-Teens","41 viewers","200/200 regions"),("HCP 7 T","180 viewers","200/200 regions"),("Emo-FilM","30 viewers","200/200 regions")]
cw,ch=433,216; gap=30; blockw=2*cw
total=5*blockw+4*gap; scale=(W-120)/total
top=200; hdr=150
A=Image.new('RGB',(W,top+hdr+int(2*ch*scale)+400),'white'); dA=ImageDraw.Draw(A)
dA.text((60,135),'a',font=fL,fill='black',anchor='ls')
dA.text((170,135),'Shared response: inter-subject correlation in each of 200 cortical regions (FWE p < .05)',font=ImageFont.truetype(REG,62),fill='black',anchor='ls')
fN=ImageFont.truetype(BOLD,56); fS=ImageFont.truetype(REG,46)
x=60
for k,(r0,r1) in enumerate(rows):
    bx=int(x+k*(blockw+gap)*scale); bw=int(blockw*scale)
    dA.text((bx+bw//2,top+40),info[k][0],font=fN,fill='black',anchor='ms')
    dA.text((bx+bw//2,top+105),info[k][1]+', '+info[k][2],font=fS,fill=(70,70,70),anchor='ms')
    for j,(key,rr) in enumerate([('LL',0),('RL',0),('LM',1),('RM',1)]):
        c0,c1=cols[key]; cell=S.crop((c0,r0,c1,r1)).resize((int(cw*scale),int(ch*scale)),Image.LANCZOS)
        A.paste(cell,(bx+(j%2)*int(cw*scale), top+hdr+rr*int(ch*scale)))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, io
plt.rcParams['font.family']='Liberation Sans'
fig=plt.figure(figsize=(3.2,0.62),dpi=600); ax=fig.add_axes([0.08,0.55,0.84,0.28])
cbm=matplotlib.colorbar.ColorbarBase(ax,cmap=plt.get_cmap('YlOrRd'),norm=matplotlib.colors.Normalize(0,0.70),orientation='horizontal')
cbm.set_ticks([0,0.35,0.70]); cbm.set_ticklabels(['0.00','0.35','0.70']); ax.tick_params(labelsize=7,length=2,width=0.6)
cbm.outline.set_linewidth(0.6)
ax.set_xlabel('inter-subject correlation, r (gray: not significant)',fontsize=7,labelpad=2)
buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=600,facecolor='white'); buf.seek(0); cb=Image.open(buf).convert('RGB')
A.paste(cb,((W-cb.size[0])//2, top+hdr+int(2*ch*scale)+20))
F=Image.new('RGB',(W,A.size[1]+O.size[1]),'white'); F.paste(A,(0,0)); F.paste(O,(0,A.size[1]))
F.save(OUTF,dpi=(600,600)); print(F.size, A.size)
