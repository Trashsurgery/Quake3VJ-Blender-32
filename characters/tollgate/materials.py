"""Sap, oak bark, leaf lobes, shelf fungus, glassy eye and worn painted iron."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont
from math import sin,cos,pi
from pathlib import Path
import design
NAME=Path(__file__).resolve().parent.name
NUMBER=62
ROOT='models/players/'+NAME+'/'
SKINS={'default':design.COLOR,'red':(188,46,26),'blue':(37,103,161)}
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
    for k,rgb in enumerate([(102,61,33),(62,44,29),(168,107,54),(174,114,64),SKINS[skin],
          (48,44,36),(123,118,101),(170,121,55),(219,100,16),(128,36,26),
          (95,23,22),(225,198,125),(176,107,21),(24,20,15),(85,75,55),(71,91,34),(147,141,74),
          (220,176,106),(181,94,34),SKINS[skin],SKINS[skin],(57,64,25),(135,58,23),(34,24,17),(255,139,24),
          (198,145,121),(158,42,43),(231,202,150),(85,44,27),(155,22,13),(77,84,71),
          (55,210,207),(29,29,31),(44,158,115),(232,161,54),(183,26,21)]):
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
        elif k==IRIS:
            r=radius+.84*cloud
            a=phi+.031*np.cos(.085*r)
            color=[184,117,42]+(grain+22*np.sin(a*117)+18*np.cos(a*48))[:,:,None]*[1.,.82,.51]
            hue=mix(color,[242,172,63],np.clip(1.-abs(r-47.)/15.,0,1))
            hue=mix(hue,[49,18,9],(r-87.)/12.)
            pupil=np.hypot((x-128.)*1.25,(y-128.)*.69)
            hue=mix(hue,[13,8,7],(37.-pupil)*.78)
            hue=mix(hue,[255,236,193],np.exp(-((x-106.)/19.)**2-((y-104.)/11.)**2))
            hue=mix(hue,[255,245,221],np.clip(5.-np.hypot(x-149,y-157),0.,1.))
        elif k in (SAP,WOUND,SOCKET,WHITE):
            kinks=np.sin((x+fuzz(12,8)*6.21)*.59+.84*cloud)
            hue=pal+(grain+14.*kinks+11.*fuzz(62,11))[:,:,None]*[1.,.55,.43]
            if k in (WHITE,SOCKET):
                blood=np.clip(.57-np.abs(np.sin(x*.046+.33*cloud))*.98,0.,1.)
                hue=mix(hue,[147,19,16],blood*.69)
        elif k in (FLESH,MEAT,JADE,BONE):
            sinew=13*np.sin(.37*x+1.2*cloud)+8*fuzz(79,8)
            hue=pal+(grain+sinew*(1 if k==MEAT else .42))[:,:,None]*[1,.78,.74]
            if k==FLESH:
                veins=np.exp(-np.abs(np.sin(.042*x+.26*cloud+.009*y))*19)
                hue=mix(hue,[110,41,58],veins*.65)
                hue=mix(hue,[128,73,72],(cloud-1.4)*.38)
            if k==JADE:
                hue=mix(hue,[183,202,83],(cloud-1.25)*.57)
                hue=mix(hue,[18,76,66],(-cloud-1.38)*.73)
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
            for i in range(151):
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
    for k,tint in ((FIRE,(236,103,19)),(GLOW,(30,195,199))):
        i,j=k%6*256,k//6*256
        glow.paste(tint,(i,j,i+256,j+256))
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),glow.resize((512,512),Image.Resampling.LANCZOS)
