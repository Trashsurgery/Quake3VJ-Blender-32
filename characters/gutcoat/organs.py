from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from math import sin,cos,pi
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
        paste(k,veins(byte(meat),7,vessel_col))
    tooth=[218,194,151]+(13*streak+7*grain+7*n)[:,:,None]
    tooth=mix(tooth,[103,16,11],(.27-y*.0041+n*.09+streak*.071)*2.55)
    paste(3,splatter(byte(tooth),rng,[(72,35,23),(86,195,16),(204,98,13)]))
    for k,colour in [(4,[174,170,151]),(5,[48,50,51]),(6,SKINS[skin]),(7,[25,23,27]),(11,[156,117,66])]:
        val=(grain*6.5+n*5+f(6,9)*4)+(weave if k==6 else .44*streak)
        im=colour+val[:,:,None]
        im=mix(im,[94,54,28],(f(53,34)+n*.67-1.72)*.42)
        if k in (4,5,11):im=mix(im,[213,193,143],(grain+n*.61-1.93)*.48)
        plate=byte(im)
        if k in (4,6,7):plate=splatter(plate,rng,[(128,42,23),(203,146,24)])
        paste(k,plate)
    u=np.arctan2(x-127,y-127)
    rad=np.hypot(x-127,y-127)
    detail=np.sin(79*u)+np.sin(117*u+2*n)+np.cos(39*u+rad*.086)
    iris=[221,139,43]+(detail*20+n*12+grain*6)[:,:,None]*[1.,1.,.73]
    iris=mix(iris,[31,24,23],(rad-83)*.055)
    iris=mix(iris,[8,3,5],(56-rad+n*.91)*.41)
    glint=np.hypot(x-156,y-87)
    iris=mix(iris,[240,233,219],(12-glint)*.66)
    paste(10,byte(iris))
    glow.paste(byte(iris*.32),(512,512))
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

TILES=[4, 8, 62, 12, 60, 14, 15, 20, 24, 59, 28, 61, 30, 31, 36, 40]
from materials import SKINS
