"""Vessel trees, marbling, worn uniform and radial irises."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from math import sin,cos,pi
ROOT='models/players/evert/'
SKINS={'default':(64,69,63),'red':(189,29,31),'blue':(29,88,197)}
def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))


def splatter(img,rng,seeds):
    im=img.copy()
    d=ImageDraw.Draw(im,'RGBA')
    for cx,cy,r in seeds:
        for j in range(94):
            u,v=rng.normal(0,1,2)
            size=max(.55,r*.22*rng.random()**2/(1.+u*u+v*v))
            x,y=cx+u*r*1.27,cy+v*r*.58
            a=2.2*size
            col=(int(rng.uniform(79,151)),5,10,int(rng.uniform(126,249)))
            d.ellipse([x-a,y-size,x+a,y+size],col)
            if j%4==1:d.line([x,y,x-size*rng.uniform(3,9),y+size*.65],col,max(1,int(size*.68)))
            if j in (3,5,9,14):
                L=r*rng.uniform(.31,2.3)
                d.line([x,y,x-.5,y+L],(93,4,12,222),max(1,round(size)))
                d.ellipse([x-1.8,y+L-1,x+1.2,y+L+2],(119,4,7,220))
    return im

def atlas(skin='default'):
    rng=np.random.default_rng(809231)
    canvas=Image.new('RGBA',(1024,1024),(0,0,0,255))
    glow=Image.new('RGB',canvas.size)
    def paste(k,im):canvas.paste(im,(256*(k%4),256*(k//4)))
    y,x=np.mgrid[:256,:256]
    def f(a,b):return noise(rng,a,b,(256,256))
    n=f(12,12)
    grain=f(256,256)
    warp=f(6,4)*7+2.4*f(19,6)+f(56,31)
    streak=f(91,8)+.42*f(173,23)
    weave=5*np.cos((x+y)*2.)+4*np.sin((x-y)*1.1)
    groove=np.sin((x+warp)*.49)+.66*f(25,5)+.18*f(76,16)
    # Separate vessel beds for the fascia, lung, gut and gums.
    def veins(im,seed,shade):
        d=ImageDraw.Draw(im,'RGBA')
        def branch(p,theta,count,depth):
            angle=theta
            for j in range(count):
                angle=angle*.72+theta*.28+rng.uniform(-.51,.51)
                a=p[0]+6*cos(angle)
                b=p[1]+6*sin(angle)
                d.line([*p,a,b],(*shade,int(116*(1-j/count)**.54)),depth+1)
                if depth>0 and rng.random()<.23:
                    branch((a,b),angle+(-1)**j*rng.uniform(.4,1.4),j//3+7,depth-1)
                p=a,b
        for _ in range(seed):
            branch((rng.uniform(10,235),rng.uniform(12,246)),rng.uniform(0.,6.28),24,2)
        return im
    for k,colour,grain_scale,vessel_col in [
            (0,[144,26,32],1.,[72,11,21]),(1,[212,156,144],.44,[73,38,68]),
            (2,[162,48,63],.39,[60,7,30]),(8,[109,7,20],.54,[59,3,12]),
            (9,[88,47,66],.20,[49,27,46]),(13,[205,125,118],.24,[91,31,52]),
            (14,[119,70,44],.28,[123,10,24]),(15,[40,6,19],.19,[99,23,42])]:
        fibers=(streak*14+groove*15)*grain_scale
        meat=colour+(fibers+grain*6+9*n+f(5,4)*16)[:,:,None]*[1,.78,.73]
        bruising=f(4,4)*.57+f(24,18)*.27+grain*.11
        meat=mix(meat,[62,6,28],(bruising-.39)*.94)
        if k not in [8,9,15]:meat=mix(meat,[237,181,154],(n+f(54,18)+streak-2.1)*.18)
        if k==15:
            # Wet ridges ring the pharynx, with a nearly black lumen.
            ridges=(.5+.5*np.sin(y*.237+f(5,5)*1.3))**6
            meat=mix(meat,[135,26,36],ridges*.63)
            meat*=np.maximum(.15,1.-(y/221.)**4)[:,:,None]
        if k in (0,1,2,13):
            bundles=(.5+.5*np.cos((x+.47*warp)*.86))**9
            wet=bundles*np.maximum(0.,.3+.78*f(17,8))
            meat=mix(meat,[246,185,156],wet*(.21 if k==0 else .115))
        if k==2:
            meat=mix(meat,[88,15,38],np.exp(-((y-206)/41)**2)*.44)
        if k==14:
            meat=mix(meat,[61,20,27],.37+.31*n)
        paste(k,veins(byte(meat),9 if k in (1,2) else 5,vessel_col))
    # Darken the wet cement at the socket and bleach the exposed tip.
    tooth=[224,201,158]+(11*streak+4*grain+6*n+5*groove)[:,:,None]
    tooth=mix(tooth,[103,16,11],(.56-y*.0063+n*.095+streak*.058+f(16,9)*.05)*1.81)
    paste(3,splatter(byte(tooth),rng,[(67,52,19),(143,59,9),(218,174,13),(181,208,6)]))
    for k,colour in [(4,[174,170,151]),(5,[48,50,51]),(6,SKINS[skin]),(7,[25,23,27]),(11,[156,117,66])]:
        val=(grain*6.5+n*5+f(6,9)*4)+(weave if k==6 else .44*streak)
        im=colour+val[:,:,None]
        im=mix(im,[94,54,28],(f(53,34)+n*.67-1.72)*.42)
        if k in (4,5,11):im=mix(im,[213,193,143],(grain+n*.61-1.93)*.48)
        if k==6:
            # Worn wool. Four stitched seams and a compressed inner ring.
            rr=np.hypot(x-127.5,y-127.5)
            theta=np.arctan2(y-127.5,x-127.5)
            line=np.abs(np.sin(theta*2+.32))*rr*.5
            line=np.minimum(line,np.abs(rr-86))
            im=mix(im,[26,20,23],np.clip(1.8-line,0,1)*.68)
            seam=np.exp(-((line-2.45)/.9)**2)*(.5+.5*np.sin(np.where(np.abs(rr-86)<4,theta*104,rr*1.67)))
            im=mix(im,[227,184,131],seam*.59)
            im+=((8.*np.sin(8*theta)+4.*np.sin(19*theta))*np.minimum(1.,rr/91))[:,:,None]
        if k==7:
            im=mix(im,[118,74,50],(.28+grain*.051)*np.exp(-((y-224.)/28.)**2))
        if k in (4,5,11):
            im+=((6+7*np.sin(x*.35))*np.sin(y*1.24)+8*f(83,5))[:,:,None]
        plate=byte(im)
        if k==6:plate=splatter(plate,rng,[(53,118,16),(81,102,11),(171,170,7)])
        if k==7:plate=splatter(plate,rng,[(104,34,11)])
        if k==6:
            # This corner is outside the pattern cut for the crown.
            strip=byte(np.asarray(SKINS[skin])+grain[:46,:65,None]*7+weave[:46,:65,None])
            d=ImageDraw.Draw(strip)
            for y0 in (17,39):
                d.line((8,y0,64,y0),fill=(47,22,24))
                for u0 in range(12,63,4):d.line((u0,y0+1,u0+1,y0+1),fill=(154,121,81))
            plate.paste(strip,(0,0))
        paste(k,plate)
    u=np.arctan2(x-127,y-127)
    rad=np.hypot(x-127,y-127)
    detail=np.sin(79*u)+np.sin(117*u+2*n)+np.cos(39*u+rad*.086)
    rays=detail*23+n*12+grain*5+np.sin(.54*rad+detail)*11
    iris=[216,124,34]+rays[:,:,None]*[1.,1.,.73]
    iris=mix(iris,[255,208,79],np.exp(-((rad+n-59.)/10.)**2)*.76)
    iris=mix(iris,[31,24,23],(rad-83)*.055)
    iris=mix(iris,[8,3,5],(51-rad+n*.91)*.55)
    iris=mix(iris,[54,80,87],np.clip(1.-rad/109.,0,1)*np.maximum(0,(125-y)/88.))
    iris=mix(iris,[252,238,206],np.exp(-((rad-81)/2.8)**2)*np.maximum(0,(y-145)/210.))
    glint=np.hypot((x-155)*.88,y-91)
    iris=mix(iris,[251,247,220],(10-glint)*.82)
    iris=mix(iris,[229,240,239],(4.5-np.hypot(x-170,y-103))*.72)
    iris=mix(iris,[214,241,227],np.exp(-((rad-72.)/5.8)**2)*np.clip((89-y)/77,0,1))
    paste(10,byte(iris))
    glow.paste(byte(iris*.27),(512,512))
    # A stamped pale roundel with an invented three-blade crest.
    seal=byte([224,210,181]+(n*5+grain*7+weave)[:,:,None])
    d=ImageDraw.Draw(seal)
    d.ellipse((21,21,235,235),outline=(39,30,25),width=5)
    for j in (-1,1):
        for i in range(3):
            a=128+j*15
            b=128+j*(87-i*17)
            h=80+23*i
            d.polygon([(a,h+1),(b,h-4),(b-j*13,h+14),(a,h+18)],(27,24,24))
    d.polygon([(125,50),(141,68),(139,152),(127,206),(115,152),(114,76)],(25,22,25))
    paste(12,splatter(seal,rng,[(72,51,28),(211,163,20)]))
    return canvas,glow.resize((512,512),Image.Resampling.LANCZOS)


def roughness():
    # glTF G = roughness, B = metallic. The eye stays wet and the cap matte.
    levels=[(.39,0),(.4,0),(.32,0),(.48,0),(.31,.76),(.51,.61),(.93,0),(.59,0),
            (.36,0),(.44,0),(.19,0),(.39,.69),(.42,.15),(.31,0),(.53,0),(.34,0)]
    a=np.array([[255,round(g*255),round(b*255)] for g,b in levels],np.uint8)
    return Image.fromarray(a.reshape(4,4,3)).resize((256,256),Image.Resampling.NEAREST)
