"""Blackened steel, bruised tissue and enamel stained at the root."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont
from math import sin,cos,pi
from pathlib import Path
import design
NAME=Path(__file__).resolve().parent.name
NUMBER=70
ROOT='models/players/'+NAME+'/'
SKINS={'default':(82,23,18),'red':(198,31,18),'blue':(26,64,177)}
def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))


from geometry import *

def foliage(rng):
    # Individual lobed oak leaves arranged on a pair of forked petioles.
    image=Image.new('RGBA',(256,256),(64,78,28,0))
    d=ImageDraw.Draw(image)
    def leaf(p,q,scale):
        stem=q-p
        n=np.array([-stem[1],stem[0]])
        angle=np.linspace(0,1.,36)
        profile=np.sin(np.pi*angle)**.63*(.93-.21*np.sin(angle*10*pi+.7))
        profile=profile*(.59+.46*angle)
        color=np.array([127,133,39])*rng.uniform(.69,1.26)+[rng.uniform(-38,4),0.,1.]
        for sign in (-1,1):
            edge=p+angle[:,None]*stem+n*sign*scale*profile[:,None]
            d.polygon([tuple(x) for x in edge],tuple((color*(1.+sign*.19)).astype(int))+(255,))
        d.line([tuple(p),tuple(q)],(186,150,58,255),1)
        for t in [.24,.42,.61,.82]:
            for k in (-1,1):
                d.line([tuple(p+t*stem),tuple(p+(t+.11)*stem+.61*k*scale*n)],(128,126,50,255),1)
    d.line((7,128,186,128),(97,56,32,255),5)
    for side in (-1,1):
        for i in range(3):
            x=12.+54*i
            u=np.array([x,128.])
            v=u+[41.,side*(62-9*i)]
            d.line([tuple(u),tuple(v)],(87,58,30,255),4)
            for j in range(5):
                p=u+(v-u)*(j/5.)
                q=p+np.array([41.*(-1)**j+9.,side*49.])*rng.uniform(.81,1.2)
                q=np.clip(q,16,240)
                leaf(p,q,.31)
    for i in range(7):
        a=(i-3)*.38
        leaf(np.array([155.+i*1.67,128.]),np.array([163.+72.*cos(a),128.+81.*sin(a)]),.24)
    return image

def atlas(skin='default'):
    rng=np.random.default_rng(1943+NUMBER)
    canvas=Image.new('RGBA',(1536,1536),(86,56,28,255))
    glow=Image.new('RGB',canvas.size)
    def paste(k,im):
        canvas.paste(im,((k%6)*256,(k//6)*256))
    def fuzz(w,h):return noise(rng,w,h,(256,256))
    y,x=np.mgrid[:256,:256]
    radius=np.hypot(x-127.5,y-127.5)
    phi=np.arctan2(y-128,x-128)
    for k,rgb in enumerate([(102,61,33),(62,44,29),(168,107,54),(174,114,64),design.COLOR,
          (48,44,36),(123,118,101),(170,121,55),(156,45,54),(114,25,24),
          (43,6,12),(225,198,125),(230,202,146),(12,2,7),(85,75,55),(71,91,34),(147,141,74),
          (220,176,106),(181,94,34),SKINS[skin],SKINS[skin],(57,64,25),(135,58,23),(19,4,7),(255,139,24),
          (198,145,121),(158,42,43),(231,202,150),(85,44,27),(155,22,13),(19,20,22),
          (55,210,207),(29,29,31),SKINS[skin],(232,161,54),SKINS[skin] if skin!="default" else (143,20,15)]):
        pal=np.asarray(rgb,float)
        fine=fuzz(256,256)
        cloud=fuzz(6,5)+.63*fuzz(12,7)+.52*fuzz(38,21)
        grain=7.*fine+7.7*cloud
        if k==LEAF:
            paste(k,foliage(rng))
            continue
        if k in (BARK,ROT,WOOD):
            bend=x+6.43*fuzz(5,4)+3.1*fuzz(17,8)+1.4*fuzz(37,12)+fine*.71
            ridge=np.sin(bend*.26)+.54*np.sin(bend*.91)+.4*fuzz(43,6)
            grooves=np.clip(-ridge-.51,0,1.)
            grain+=fuzz(128,7)*12.+27.*ridge-35*grooves+fuzz(72,22)*9.
            hue=pal+(grain if k!=WOOD else .73*grain)[:,:,None]*[1.,.77,.51]
            if k!=WOOD:
                patches=np.clip(.67*(fuzz(9,8)+cloud*.49+fuzz(69,58)*.32-1.18),0.,1.)
                hue=mix(hue,[91,111,45]+grain[:,:,None]*.35,patches)
        elif k in (CUT,FUNGUS):
            u=radius+cloud*1.77+4*np.sin(2*phi)+1.45*np.cos(8*phi)
            bands=np.sin(u*.63)+.28*np.sin(u*1.98)
            hue=pal+(grain+bands*22.)[:,:,None]*[1.,.81,.54]
            if k==CUT:
                for ang in (2.,4.,1.3,5.5,.68):
                    line=np.abs(np.sin(phi+ang+cloud*.022))
                    hue-=np.maximum(.04-line,0.)[:,:,None]*np.clip((u[:,:,None]-52.)/31.,0,1)*2750
            else:hue=mix(hue,[247,198,111],np.clip((u-87.)/24.,0,1))
        elif k==PAINT:
            lacquer=pal+(.39*grain+2.5*fuzz(9,129))[:,:,None]
            scuff=np.clip((cloud+.29*fine-2.5)*.52,0,.85)
            hue=mix(lacquer,[115,110,102],scuff)
        elif k==IRIS:
            # The old optical tile now maps along each crooked tooth.
            v=y/255.
            ridges=8*np.sin(x*.17+.64*cloud)+6*fuzz(63,6)
            hue=pal+(.55*grain+ridges)[...,None]*[1.,.94,.65]
            hue=mix(hue,[250,235,189],v**4*.64)
            hue=mix(hue,[122,65,30],.9-2.2*v+.11*cloud)
            hue=mix(hue,[78,12,13],1.5-6*v+.27*cloud)
            hue=mix(hue,[104,29,19],(cloud-1.7)*.39)
        elif k in (DARK,COAL,SOCKET):
            hue=pal+(.51*grain+7*np.sin(.26*x+cloud))[:,:,None]*[1.,.19,.23]
        elif k==JADE:
            hue=pal+grain[:,:,None]*[.67,.53,.53]
        elif k in (SAP,WOUND,WHITE):
            kinks=np.sin((x+fuzz(12,8)*6.21)*.59+.84*cloud)
            hue=pal+(grain+14.*kinks+11.*fuzz(62,11))[:,:,None]*[1.,.55,.43]
            if k in (WHITE,SAP):
                blood=np.clip(.57-np.abs(np.sin(x*.046+.33*cloud))*.98,0.,1.)
                hue=mix(hue,[82,7,16],blood*.83)
        elif k in (FLESH,MEAT,BONE):
            sinew=13*np.sin(.37*x+1.2*cloud)+8*fuzz(79,8)
            hue=pal+(grain+sinew*(1 if k==MEAT else .42))[:,:,None]*[1,.78,.74]
            if k==FLESH:
                veins=np.exp(-np.abs(np.sin(.042*x+.26*cloud+.009*y))*19)
                hue=mix(hue,[110,41,58],veins*.65)
                hue=mix(hue,[128,73,72],(cloud-1.4)*.38)
            if k==BONE:hue-=np.maximum(0,(y-156)/100.)[:,:,None]*[35,52,52]
        elif k in (CLOTH,LEATHER,RUBBER):
            thread=6*(np.cos(2*x)+np.sin(2*y)) if k==CLOTH else 4*fuzz(99,83)
            hue=pal+(.73*grain+thread)[:,:,None]*[1,.92,.84]
        elif k==GILL:
            hue=pal+(grain+22*np.sin(phi*86+radius*.11))[:,:,None]
        elif k==MOSS or k==LICHEN:
            hue=pal+(grain*2.52+fuzz(33,34)*19)[:,:,None]*[.82,1.,.41]
        elif k==ROPE:
            hue=pal+(grain+23*np.sin(.47*x+.73*y))[:,:,None]
        else:
            hue=pal+(grain+fuzz(18,231)*8+fuzz(15,33)*6)[:,:,None]
            if k==STRIPE:hue=mix(hue,[211,159,50]+grain[:,:,None],((x+2*y)%85<40).astype(float))
            scab=cloud+fuzz(43,39)*.61+fine*.37
            wear=np.clip((scab-1.44)*.71,0.,1.)
            if k not in (FIRE,GLOW):hue=mix(hue,[137,58,25]+grain[:,:,None]*[1.3,.82,.37],wear)
            chip=np.clip(.89-np.abs(scab-2.14)*2.,0.,1.)
            hue=mix(hue,[192,168,119],chip*.34)
        image=byte(hue)
        d=ImageDraw.Draw(image,'RGBA')
        if k in (IRON,STEEL,PAINT,STENCIL,STRIPE):
            for i in range(56 if k==PAINT else 151):
                u,v=rng.uniform(0,256,2)
                d.line((u,v,u+rng.uniform(2,61),v+rng.uniform(-14,11)),(225,211,177,int(rng.integers(14,93))),1)
        if k==STENCIL:
            font=ImageFont.load_default(size=135)
            d.text((128,125),str(NUMBER),font=font,anchor='mm',fill=(244,223,176,240),stroke_width=2)
            d.line((40,192,216,192),(240,222,178,185),6)
        if k==BADGE:
            d.ellipse((19,19,237,237),fill=(236,222,183,252),outline=(95,60,44,242),width=6)
            for s in [-1,1]:
                for j in range(3):
                    d.polygon([(127,93+19*j),(128+s*(89-16*j),64+j*22),
                               (128+s*(74-16*j),89+j*22),(127,109+19*j)],(25,22,21,255))
            d.polygon([(128,43),(143,81),(136,145),(128,207),(120,145),(113,81)],(24,21,18,255))
            d.line((128,75,128,159),(214,194,146,216),4)
        if k in (STENCIL,BADGE):
            for j in range(418):
                a,b=rng.integers(21,231,2)
                d.line((a,b,a+int(rng.integers(2,9)),b+2),(66,59,41,132),2)
        paste(k,image)
    for k,tint in ((FIRE,(212,65,8)),):
        i,j=k%6*256,k//6*256
        glow.paste(tint,(i,j,i+256,j+256))
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),glow.resize((512,512),Image.Resampling.LANCZOS)
