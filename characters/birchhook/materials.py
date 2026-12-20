"""Procedural birch lenticels, exposed muscle, flaking enamels and tarred hemp."""
from io import BytesIO
from math import sin,cos,pi
import numpy as np
from PIL import Image,ImageDraw
from geometry import *
ROOT='models/players/birchhook/'
SKINS={'default':(164,80,35),'red':(182,24,15),'blue':(21,70,164)}
def pixels(image,fmt='TGA'):
    dst=BytesIO()
    image.save(dst,format=fmt)
    return dst.getvalue()
def byte(p):return Image.fromarray(np.clip(p,0,255).astype('uint8'))
def mix(a,b,w):return a+(np.asarray(b)-a)*np.clip(w[...,None],0.,1.)

def atlas(skin):
    rng=np.random.default_rng(60445)
    img=Image.new('RGB',(2048,2048))
    pale=np.asarray([224,216,196])
    steel=[83,80,72]
    color=SKINS[skin]
    palette=[
       pale,[186,166,138],[158,143,119],[245,219,172],[70,52,42],[228,199,148],[117,51,20],[176,100,29],
       [191,177,156],[156,144,133],[109,65,37],[110,89,63],[21,16,14],[149,93,46],[229,199,135],color,
       steel,color,[137,64,27],[166,151,128],[58,57,54],[58,50,40],[113,93,59],[179,136,65],
       [74,63,48],color,[97,77,57],[142,125,102],[194,159,91],[235,206,146],[154,155,152],[37,33,31],
       [80,26,18],[131,26,19],[196,51,33],[197,108,68],[104,16,12],[214,159,103],[221,94,17],[88,55,33],
       [46,13,12],[16,12,12],[231,201,154],[96,25,13],[184,130,81],[215,181,137],[131,140,85],[154,82,35]]
    y,x=np.mgrid[0:256,0:256]
    def noise(a,b=None):
        return np.asarray(Image.fromarray(rng.normal(size=(b or a,a)).astype('float32')).resize((256,256),Image.Resampling.BICUBIC))
    for i,c in enumerate(palette):
        grit=noise(256)
        broad=.68*noise(5)+.44*noise(12)+.29*noise(24)+.22*noise(74)
        p=c+(broad*18+grit*7)[...,None]
        if i<16:
            grain=noise(38,228)+.71*noise(224,23)
            p+=(grain*9+noise(77,162)*5)[...,None]
            if i in (BARK,SCAR,ROOTWOOD,BRANCH,BRANCH2,BASE):
                # Irregular cross-grain slits and flaking charcoal edges.
                scar=1.14*noise(13,122)+.52*noise(6,66)+.44*grit
                p=mix(p,[50,43,36],(scar+broad*.26-1.49)*1.78)
                p=mix(p,[72,53,31],(noise(9,10)+.67*noise(45,61)+.28*grain-1.43)*.57)
                p=mix(p,[52,39,30],(noise(122,7)+.24*grit-1.96)*.63)
                for j in range(23 if i==BARK else 38):
                    a,b=rng.uniform(0,256,2)
                    w=rng.uniform(5,38)
                    h=rng.uniform(.83,4)
                    d=np.sqrt(((x-a)/w)**2+((y-b+np.sin(x*.042)*1.7)/h)**2)+.127*grit
                    p=mix(p,[249,234,205],(1.2-d)*2.3)
                    p=mix(p,[34,28,27],(.94-d)*3.8)
            if i in (GRAIN,TWIG,BUD):
                p+=(noise(93,6)*15+np.cos(.34*x+.16*broad)*7)[...,None]
            if i==LEAF:p+=((np.abs(x-128)<3)*62+np.cos((y+abs(x-128))*.21)*19)[...,None]
        elif i<32:
            wear=noise(18)+.6*noise(48)+.41*noise(117)+grit*.48
            p+=(noise(15,178)*7+broad*4)[...,None]
            level=.8 if i in (PAINT,LEAD,PLATE,STEEL) else 1.18
            p=mix(p,[35,33,28]+(grit*6+wear*5)[...,None],(wear+broad*.33-level)*1.4)
            p=mix(p,[135,65,33]+(grit*12+wear*5)[...,None],(wear+broad*.35-level-.74)*.97)
            if i in (SPOOL,ROPE,DRUM):
                p+=(np.cos(y*1.19+x*.6)*15+np.cos(y*1.19-x*.42)*16)[...,None]
            if i in (PLATE,PAINT):
                p=mix(p,[89,59,40],(23-np.minimum.reduce([x,255-x,y,255-y])+wear*6)*.34)
            if i==GAUGE:
                p=np.array([226,204,156])+(grit*4+broad*11)[...,None]
        else:
            g=noise(93,8)+.68*noise(153,21)
            if i in (RED,PULP,RAW,SKIN,TENDON,CUT):
                p+=(g*12+np.cos(x*.43+1.4*np.sin(y*.073)+.7*broad)*12)[...,None]
                p=mix(p,[72,16,17],(.24*g+noise(28,4)+.28*grit-1.16)*.67)
            if i==LENS:
                p=mix(p,[136,36,26],(noise(72,12)+.48*broad-1.31)*.88)
            if i==IRIS:
                r=np.hypot(x-128,y-128)
                a=np.arctan2(x-128,y-128)
                p+=(np.cos(a*54+np.sin(.17*r))*21+grit*8)[...,None]
                p=mix(p,[93,32,19],(r-77)*.066)
                p=mix(p,[12,9,6],(51-r)*.46)
                p=mix(p,[255,251,215],(15-np.hypot(x-92,y-92))*.49)
            if i==FUNGUS:p+=(np.cos(y*.26+.22*broad)*36)[...,None]
        patch=byte(p)
        if i==GAUGE:
            d=ImageDraw.Draw(patch)
            for j in range(37):
                a=pi*(.81+1.38*j/36)
                r=87 if j%6==0 else 96
                d.line([(128+r*cos(a),128+r*sin(a)),(128+104*cos(a),128+104*sin(a))],fill=(27,19,9) if j<28 else (151,40,20),width=4)
            d.polygon([(74,86),(146,129),(131,151)],fill=(65,29,15))
            d.ellipse((114,114,141,141),fill=(89,56,24))
        if i==MARK:
            d=ImageDraw.Draw(patch)
            d.rectangle((16,16,240,240),outline=(72,39,26),width=11)
            d.line([(78,58),(128,58),(102,199)],fill=(40,27,17),width=20)
            d.line([(149,64),(185,64),(149,197),(189,197)],fill=(40,27,17),width=15)
        img.paste(patch,(256*(i%8),256*(i//8)))
    # No luminous pigments. The second texture retains the studio's common format.
    return img.resize((1024,1024),Image.Resampling.LANCZOS).convert('RGBA'),Image.new('RGB',(512,512))
