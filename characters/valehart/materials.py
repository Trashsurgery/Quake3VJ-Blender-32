"""Punched steel, enamelled wire, scavenged circuit boards and vacuum glass."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont
from math import sin,cos,pi
from pathlib import Path
import design
NAME=Path(__file__).resolve().parent.name
NUMBER=72
ROOT='models/players/'+NAME+'/'
SKINS={'default':design.COLOR,'red':(194,43,24),'blue':(26,86,187)}
def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))


from geometry import *
from fibres import pelt,wisps,glass_eye,face_hair

def pcb(seed,im):
    """Octagonal tracks, plated through-holes, tiny surface mounts."""
    d=ImageDraw.Draw(im,'RGBA')
    for j in range(14):
        x=12+17*j
        y=int(seed.integers(75,192))
        if j%5: y=138-(j%5)*8
        shift=-23 if x>151 else 23
        d.line((x,0,x,y-47,x+shift,y,x+shift,255),(115,199,117,191),4)
        d.line((x+6,0,x+6,y-50,x+shift+6,y,x+shift+6,255),(12,49,31,170),2)
        for v in seed.integers(16,229,2):
            cx=x if v<y else x+shift
            d.ellipse((cx-5,v-5,cx+5,v+5),(201,164,95,232))
            d.ellipse((cx-2,v-2,cx+2,v+2),(26,36,30,240))
    for x,y in [(68,86),(183,192),(206,45)]:
        d.rectangle((x-29,y-30,x+29,y+30),(225,226,169,128))
        d.rectangle((x-26,y-27,x+26,y+27),(21,34,26,255))
        for j in range(-2,3):
            for s in (-1,1):
                d.line((x+26*s,y+j*10,x+35*s,y+j*10),(219,219,194,255),5)
        d.rectangle((x-19,y-21,x+19,y+21),(45,49,49,255))
        d.ellipse((x-15,y-16,x-9,y-10),(224,197,154,173))

def glass(x,y):
    # Leave the space between the reflections clear. The ceramic spacers,
    # fine wire and split plates are separate objects inside each valve.
    theta=(x-6.65)*2*pi/242.69
    top=(y-6.65)/242.69
    phi=theta+.042*np.sin(top*3.2)+.081*np.cos(theta*2)
    arc=np.sin(phi*2+.59)
    rim=np.abs(arc)<.159
    strip=np.abs(np.sin(phi*2-1.13))<.063
    silver=(top>.881+.027*np.sin(theta*4))
    mask=(rim & (np.abs(arc)<.092)) | (strip & (top>.14)) | (top>.919+.018*np.sin(theta*4)) | (top<.074)
    amount=77+19*np.cos(theta*4)+41*np.cos(top*24)+39*silver+49*np.exp(-((top-.714)*13)**2)
    col=(amount[...,None]*[.91,.89,.8])
    col=mix(col,[165,181,215],strip)
    col=mix(col,[229,219,181],rim)
    col=mix(col,[255,255,251],np.abs(arc)<.045)
    return col,mask

def punched(im,x,y):
    from deck import PLATE,COGS
    cx,cy,w,h=PLATE
    u=cx+((x-6.65)/242.69-.5)*w
    v=cy-((y-6.65)/242.69-.5)*h
    # In millimetre-like local units so round bores stay circular on this
    # wide plate. A small bevel picks up the burr around each opening.
    cuts=[np.hypot(u-a,v-b)-r for a,b,r in [
        (*COGS[0],2.255),(*COGS[1],2.255),(-8.9,2.89,.217),(-7.76,2.89,.232),
        (-8.92,-1.48,.209),(-7.76,-1.48,.201),(-7.35,-2.28,.187),
        (11.35,-1.58,.23),(12.53,-1.61,.201),(-8.71,.68,.799)]]
    cuts.append(np.maximum(np.abs(v-1.18)-1.65,np.abs(u+4.14)-1.87))
    cuts.append(np.maximum(np.abs(v-.46)-.72,np.abs(u+11.33)-2.59))
    cuts.append(np.maximum(np.abs(v-.08)-1.16,np.abs(u-5.49)-1.85))
    cuts.append(np.hypot(u-7.38,v-.08)-1.16)
    dist=np.minimum.reduce(cuts)
    color=np.asarray(im,float)
    color=mix(color,[102,97,94],(dist<.113)&(np.gradient(dist,axis=0)<0))
    color=mix(color,[238,227,202],(dist<.091)&(np.gradient(dist,axis=0)>0))
    out=byte(color)
    out.putalpha(byte(255*(dist>0)))
    return out

def solder(im):
    # The underside of the board is sparsely populated. A thin layer of
    # dark lacquer shows the fainter traces and the bright solder domes.
    d=ImageDraw.Draw(im,'RGBA')
    for i in range(10):
        x=11+26*i
        y=41+21*(i%4)+11*(i%3)
        k=-22 if i>4 else 22
        extra=(i%3)*13
        route=(x,0,x,y,x+k,y+32,x+k,158+extra,x,190+extra,x,255)
        d.line(route,(26,43,27,218),7)
        d.line(route,(124,148,89,101),4)
        for u,v in ((x+1,y-19),(x+k,137+extra)):
            d.ellipse((u-5,v-5,u+5,v+5),(148,127,76,234))
            d.ellipse((u-4,v-4,u+4,v+4),(67,64,52,246))
            if i%3:
                d.ellipse((u-3,v-3,u+3,v+3),(201,189,158,225))
                d.ellipse((u-3,v-2,u-1,v+1),(255,255,246,255))

def traces(im,tab):
    d=ImageDraw.Draw(im,'RGBA')
    for j in range(9):
        x=33+23*j
        y=108+11*(j%4)
        bend=18 if j<5 else -19
        colors=(90,104,66,182) if tab else (23,68,57,233)
        for i,c in [(4,(239,245,170,219)),(0,colors)]:
            d.line((x+i,0,x+i,y-29,x+i+bend,y,x+bend+i,229),c,6)
        d.rectangle((x+bend-5,202,x+bend+7,236),(184,152,93,208))
        d.ellipse((x-7,42,x+8,58),(52,44,37,186))
        d.ellipse((x-4,44,x+4,51),(243,251,239,231))
    if not tab:
        d.line((38,29,38,163,107,215,221,215,221,105,192,73), (21,83,56,225),6)

def finish_map():
    out=Image.new('RGB',(1536,1536))
    for k in range(36):
        rough,metal=156,0
        if k in (IRON,STEEL,BEARING,DETAIL,BRASS,COPPER,ENCODER,CRIMP):
            rough,metal=99,194
        if k in (FACEPLATE,PAINT):rough,metal=129,105
        if k in (RED,BLUE,JADE,PCB,TRACE):rough,metal=83,26
        if k in (VALVE,LENS,DISPLAY):rough,metal=41,9
        if k==DIAL:rough,metal=49,227
        if k in (MANE,COAT,FAWN,FRINGE,PURPLE):rough=212
        if k in (OPTIC,IRIS,PAD):rough,metal=34,0
        u,v=(k%6)*256,(k//6)*256
        out.paste((255,rough,metal),(u,v,u+256,v+256))
    return out.resize((1024,1024),Image.Resampling.BOX)

def atlas(skin='default'):
    rng=np.random.default_rng(7142)
    canvas=Image.new('RGBA',(1536,1536))
    glow=Image.new('RGB',canvas.size)
    def fuzz(w,h):return noise(rng,w,h,(256,256))
    y,x=np.mgrid[:256,:256]
    radius=np.hypot(x-127.5,y-127.5)
    phi=np.arctan2(y-128,x-128)
    palette=[(44,31,25),(121,78,49),(73,46,30),(78,49,29),SKINS[skin],
             (66,65,61),(167,170,164),(169,121,58),(171,90,47),(171,25,25),(23,65,137),
             (21,20,20),(39,30,14),(24,21,21),(72,39,78),(24,60,46),
             (44,99,69),(193,179,145),(92,82,74),(31,28,28),SKINS[skin],(196,198,181),
             (29,24,21),(38,34,29),(216,124,49),(213,181,125),(45,78,60),(221,215,191),
             (71,38,23),(140,134,114),(103,63,38),(111,227,169),(29,28,29),
             (139,207,147),(221,164,76),(196,206,152)]
    for k,rgb in enumerate(palette):
        pal=np.asarray(rgb,float)
        fine=fuzz(256,256)
        cloud=fuzz(6,5)+.6*fuzz(13,8)+.4*fuzz(38,20)
        grain=6*fine+6*cloud
        hue=pal+grain[...,None]*.61
        emit=None
        if k in (ANTLER,PALM):
            streak=.25*(fuzz(166,9)*13+fuzz(70,7)*11+7*fuzz(130,26))
            if k==ANTLER:
                hue=mix(hue,(224,196,132),np.clip((y-114-cloud*7.)/102.,0,1)**1.4)
            hue=mix(hue,(49,34,26),np.clip(1.-y/48.,0,1)*.42)
            # Lengthwise channels stay raised up to the paler tips.
            flute=np.cos(.624*x+1.6*np.sin(y*.044+.3*x)+.61*fuzz(28,8))
            streak+=flute*8.-9.*(flute<-.75)
            hue+=streak[...,None]*[1.,.92,.71]
            hue+=(9*fuzz(221,106)+6*fine)[...,None]
        if k in (OPTIC,IRIS):hue,emit=glass_eye(k)
        if k==DISPLAY:
            # A subdued amber reflection behind the segments, baked for static use.
            u=10.19*((x-6.65)/242.69-.5)
            v=2.74*(.5-(y-6.65)/242.69)
            halo=sum(np.exp(-((u-a)/1.08)**4-(v/1.08)**4) for a in (-3.58,-1.44,1.44,3.58))
            emit=halo[...,None]*[15,8,4]
            hue=np.array([14,9,7])+grain[...,None]*.23+np.exp(-((y-56+x*.45)/38)**2)[...,None]*[13,9,9]
        if k==LENS:
            hue=[39,30,25]+grain[...,None]*.72
            emit=(.68+.32*np.cos(phi*8))[...,None]*[128,57,26]
        if k==VALVE:
            hue,mask=glass(x,y)
        if k in (BEARING,ENCODER):
            hue+=((np.cos(phi*35)*8+np.cos(radius*.9)*9)+np.cos(2*phi)*32)[...,None]
            if k==ENCODER:
                hue=mix(hue,[22,20,19],(radius>71)&(radius<101)&(np.cos(33*phi)>.1))
                hue=mix(hue,[167,146,119],(np.abs(radius-108)<3))
        if k==DIAL:
            ref=42+28*np.sin(4*phi+.78)+169*np.exp(-((radius-105)/6)**2)
            ref+=128*np.exp(-((radius-89)/7.)**2)*np.maximum(0,np.cos(7*phi))
            ref+=52*np.exp(-((radius-49)/12.)**2)+grain*.6
            hue=ref[...,None]*[1.,.975,.92]
        if k==RUBBER:
            hue+=(grain*.56+np.cos(phi*27+radius*.13)*5)[...,None]
        if k==PURPLE:
            hue+=(22*np.cos(.46*x-.71*y)+19*np.sin(.51*x+.68*y)+7*fine)[...,None]
        if k in (IRON,STEEL,BRASS,COPPER,FACEPLATE,DETAIL,PAINT):
            hue+=(fuzz(21,250)*4+fuzz(33,36)*3+fine*5)[...,None]
            stain=cloud+fuzz(53,40)*.67+fine*.46
            wear=.67 if k in (FACEPLATE,PAINT,DETAIL,STEEL) else .87
            # Grime collected under the folds, rust pits and bright gouges.
            border=np.minimum.reduce([x,y,255-x,255-y])
            oxide=np.clip((cloud+fine*.55+.87*fuzz(81,72)-1.51)*.7,0,1)
            if k in (IRON,STEEL,FACEPLATE,PAINT,BRASS):
                seam=np.clip((29-border+cloud*7+fine*3)/21,0,1)
                hue=mix(hue,[49,36,25]+grain[...,None],.41*seam+.56*oxide)
                hue=mix(hue,[145,80,40]+grain[...,None],oxide*seam*.74)
                hue=mix(hue,[215,202,170],np.clip((12-border+fine*3)/6,0,1)*.66)
            hue=mix(hue,[103,63,43]+grain[...,None],(stain-1.96)*wear)
            hue=mix(hue,[233,221,186],(-stain-2.16)*.43)
        if k==FIRE:
            # Separate the heater windings from the faded amber numerals.
            # Keep a wide gutter in the middle of the tile for mipmapping.
            heater=(x<128)[...,None]
            hue=np.where(heater,[97,47,23],[71,56,35])+grain[...,None]*.16
            emit=np.where(heater,[228,122,62],[207,157,99])
        im=byte(hue)
        if k in (MANE,COAT):im=pelt(k)
        if k==FAWN:im=face_hair()
        if k==PAD:
            grain=6*fine+3*cloud+6*fuzz(57,74)
            t=(x-6.65)/242.69
            u=(y-6.65)/242.69
            # Match the surrounding coat, with small variations on the boundary.
            skin=np.asarray(face_hair())[np.clip((6.65+242.69*(26.55+u*2.92-12.31)/17.14).astype(int),0,255),
                                         np.clip((6.65+242.69*t*.73).astype(int),0,255)]
            edge=.22+.08*np.cos(6*t)+.144*np.sin(10*t)+.56*t**3+.039*cloud
            im=byte(mix(skin.astype(float),[32,29,27]+grain[...,None]*.82,(u-edge)*11+.31))
        if k==FRINGE:im=wisps()
        if k==BOARD:solder(im)
        if k in (PCB,TRACE):pcb(rng,im)
        if k==JADE:traces(im,False)
        d=ImageDraw.Draw(im,'RGBA')
        if k in (IRON,STEEL,FACEPLATE,DETAIL,PAINT):
            for i in range(74):
                u,v=rng.uniform(0,256,2)
                d.line((u,v,u+rng.uniform(2,55),v+rng.uniform(-14,11)),(240,223,192,int(rng.integers(13,67))),1)
        if k==FACEPLATE:im=punched(im,x,y)
        if k==VALVE:im.putalpha(byte(mask*255))
        offset=(k%6*256,k//6*256)
        canvas.paste(im,offset)
        if emit is not None:glow.paste(byte(emit),offset)
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),glow.resize((512,512),Image.Resampling.LANCZOS)
