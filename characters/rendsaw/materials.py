"""Rendsaw's hand-authored material recipes, mask and tiny oscilloscope."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from math import sin,cos,pi
ROOT='models/players/rendsaw/'
SKINS={'default':(223,139,34),'red':(201,42,25),'blue':(31,113,188)}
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

def sprig(rng,bright):
    # Forking stems with individual, overlapping needles. Extend colour
    # into the transparent gutter so mipmaps do not introduce white fringes.
    im=Image.new('RGBA',(256,256),(29,53,37,0))
    d=ImageDraw.Draw(im)
    def needle(a,b,w):
        d.line([tuple(a),tuple(b)],(70,63,33,255),max(1,w))
        v=b-a
        f=v/np.linalg.norm(v)
        t=np.array([-f[1],f[0]])
        for j in range(31):
            p=a+v*(j/34)
            for s in [-1,1]:
                q=p+(f*rng.uniform(.49,1.1)+s*t*rng.uniform(.2,.98))*rng.uniform(8.,20.)
                color=np.array([38,81,52])*rng.uniform(.51,1.17)+np.array([46,54,11])*(j/34+bright)+np.array([-4,4,8])*(s>0)
                cc=tuple(np.clip(color.astype(int),0,255))+(255,)
                d.line([tuple(p),tuple(q)],cc,int(rng.integers(2,5)))
    a=np.array([14.,125.])
    d.line([(11,125),(229,128)],(64,49,32,255),5)
    for j in range(10):
        u=j/10
        for s in [-1,1]:
            p=a+[u*175,rng.normal(0,2.3)]
            q=p+[rng.uniform(38,71)*(1-.64*u),s*(1.-u*.67)*rng.uniform(65,103)]
            needle(p,q,3)
    needle(np.array([132.,128.]),np.array([225.,125.]),4)
    return im

def atlas(skin='default'):
    rng=np.random.default_rng(4077)
    canvas=Image.new('RGBA',(1024,1024),(0,0,0,255))
    glow=Image.new('RGB',canvas.size)
    def paste(k,im):canvas.paste(im,(256*(k%4),256*(k//4)))
    y,x=np.mgrid[:256,:256]
    def f(a,b):return noise(rng,a,b,(256,256))
    n=f(14,13)
    grain=f(256,256)
    warp=6*f(7,4)+3*f(21,6)+1.1*f(81,26)
    fibre=f(97,8)+.42*f(178,23)
    groove=np.sin((x+warp)*.42)+.61*f(23,5)+.22*f(51,16)
    a=19*fibre+14*grain+22*groove+12*n
    bark=np.array([99,67,42])+a[:,:,None]*[1.,.84,.65]
    bark=mix(bark,[32.,24.,20.],(-groove-.72)*2.)
    lich=np.clip((n+f(54,42)*.56-1.43)*1.44,0.,1.)
    bark=mix(bark,[96,110,58],lich*.66)
    # Lift one wall of each long furrow. Broken, scaly flakes catch
    # pale light on one side and shade ochre sapwood underneath.
    cracks=f(38,8)+.42*f(78,22)+.22*f(170,56)+.18*grain
    relief=np.tanh(1.76*cracks)
    edge=np.gradient(relief,axis=1)
    bark+=edge[:,:,None]*[45,37,23]
    bark=mix(bark,[39,27,22],(-cracks-1.03)*.86)
    bark=mix(bark,[189,138,75],(fibre+n-2.19)*.46)
    bark=mix(bark,[116,129,67],(lich+.28*f(67,78)-.45)*.77)
    paste(0,byte(bark))
    gore=(fibre*16+grain*6+n*13)[:,:,None]
    fresh=gore*[1.,.37,.32]+[128,21,17]
    torn=mix(bark,fresh,(groove*.66+.42*n+.38))
    paste(1,splatter(byte(torn),rng,[(81,85,63),(162,110,38),(217,54,35),(115,211,36)]))
    fascia=f(22,4)+.42*f(56,12)
    folds=1.21*np.sin(x*.26+.41*warp)+.5*f(57,8)
    soft=([111,15,25]+(fascia*12+folds*9+n*8+grain*4)[:,:,None]*[1,.37,.29])
    soft+=np.sin(np.pi*y/256)[:,:,None]*[47,18,15]
    soft=mix(soft,[61,9,28],np.exp(-((folds+fascia*.27+1.17)/.17)**2)*.42)
    soft=mix(soft,[255,148,108],np.clip((grain+fascia+folds-3.)*.29,0,.56))
    paste(2,byte(soft))
    # Old dentine at the socket gives way to enamel at the tip.
    dentine=(8*fibre+4*grain+6*n)[:,:,None]+[235,217,166]
    tartar=np.clip((.52-y/256+n*.05+fibre*.048)*1.83,0,1)
    dentine=mix(dentine,[117,48,27],tartar)
    dentine=mix(dentine,[88,59,41],np.clip(-fibre-2.12,0,1)*.47)
    paste(3,byte(dentine))
    patina=f(64,57)+f(23,18)*.92+grain*.63
    for k,col in [(4,[150,164,164]),(5,[44,51,54]),(6,SKINS[skin]),(11,[174,114,53])]:
        a=8*n+8*grain+5*f(5,231)
        p=col+a[:,:,None]
        # Pits, scratches and oxidised patches in the old enamel.
        p=mix(p,[67,46,28],(patina-1.56)*.68)
        radius=np.hypot(x-128,y-128)
        if k in (4,5,11):
            cut=np.sin(radius*1.68+.22*n)
            brushed=5.5*cut+6.7*np.cos(y*.44+grain*.36)
            p+=brushed[:,:,None]*[1,1,.83]
            p=mix(p,[19,22,21],(.23 if k==4 else .45)*np.exp(-((radius-109+patina)/8)**2))
            p+=np.exp(-((radius-119)/4)**2)[:,:,None]*[49,43,31]
        if k==6:
            edge=np.minimum.reduce([x,y,255-x,255-y])
            # Lighter burnish along the rolled perimeter, darker crease.
            p+=np.exp(-((edge-13)/3.6)**2)[:,:,None]*[46,39,31]
            p-=np.exp(-((edge-20)/2.9)**2)[:,:,None]*[45,37,21]
            chip=(patina+.94*f(45,55)+np.clip(2.-.077*edge,0,1)*2.-2.6)
            p=mix(p,[48,46,38],chip*1.72)
            p=mix(p,[179,171,147],chip-.71)
        im=byte(p)
        d=ImageDraw.Draw(im,'RGBA')
        for _ in range(80):
            X,Y=rng.integers(256,size=2)
            d.line([X,Y,X+rng.normal(0,24),Y+rng.normal(0,9)],(210,220,190,84),1)
        paste(k,im if k!=6 else splatter(im,rng,[(37,146,14),(200,52,17)]))
    ribs=np.cos(y*.77)+np.cos(x*.82+y*1.32)*.42
    jacket=[21,27,26]+(2.4*grain+3*n+4.8*ribs+8*np.maximum(0,ribs-.72))[:,:,None]
    jacket+=np.exp(-((x-64)/21)**2)[:,:,None]*[9,9,8]
    paste(7,byte(jacket))
    paste(8,byte([118,4,11]+(5*grain+18*n+9*f(9,6))[:,:,None]*[1,.12,.24]))
    rad=np.hypot(x-126+warp*.35,y-130)
    paste(9,byte([174,119,67]+(np.sin(rad*.81+2*n)*22+grain*8+fibre*3)[:,:,None]))
    # Cathode's green phosphor, behind fractured instrument glass.
    glass=byte([11,31,29]+(7*np.cos(y*pi/2)+grain*2)[:,:,None])
    d=ImageDraw.Draw(glass)
    light=Image.new('RGB',(256,256))
    phosphor=ImageDraw.Draw(light)
    for j in range(17,246,21):
        d.line([j,12,j,245],(20,57,46))
        d.line([12,j,245,j],(20,57,46))
    line=[(8,134),(39,134),(54,126),(62,142),(71,133),(88,133),(105,55),
          (116,211),(130,94),(143,148),(160,131),(174,131),(188,121),(197,133),(247,133)]
    d.line(line,(142,255,216),7)
    phosphor.line(line,(121,255,210),9)
    for j in range(10,248,17):
        d.line([j,30,j,39],(113,193,136),3)
    for path in [[(11,26),(57,62),(68,91),(96,117)],[(56,62),(92,73),(139,57)],[(243,215),(196,188),(184,161),(126,155)],[(196,188),(192,229),(175,249)]]:
        d.line(path,(1,11,10),3)
        d.line([(u+2,v) for u,v in path],(73,116,91),1)
        phosphor.line(path,(0,0,0),3)
    paste(10,glass)
    glow.paste(light,(512,512))
    paste(12,sprig(rng,0.))
    paste(13,sprig(rng,.45))
    y,x=np.mgrid[:256,:512]
    def bn(a,b):return noise(rng,a,b,(512,256))
    raw=bn(512,256)*7+bn(11,196)*11+bn(20,9)*9
    p=[171,174,160]+raw[:,:,None]
    border=np.minimum(y,255-y)
    p=mix(p,[57,47,36],np.clip((49-border+3*bn(32,43))*.068,0,1))
    p=mix(p,[103,5,7],(25-border+bn(27,14)*9)*.087)
    p=mix(p,[49,47,39],(x<139)*((x-1.07*y)%55<22))
    p=mix(p,SKINS[skin],(x<139)*((x-1.07*y)%55>=22))
    blade=byte(p)
    d=ImageDraw.Draw(blade,'RGBA')
    for _ in range(174):
        u,v=rng.integers([0,0],[512,256])
        d.line((u,v,u-int(rng.integers(13,179)),v+int(rng.integers(-6,6))),(228,232,219,88),1)
    blade=splatter(blade,rng,[(43,137,43),(148,50,33),(204,182,32),(254,145,15),
                      (326,54,29),(389,175,27),(440,134,35),(476,76,40),(486,194,39)])
    # Centrifugal smears hugging the return rail and sprocket.
    film=np.asarray(blade,dtype=float)
    oil=bn(21,23)+.42*bn(98,74)+.13*bn(512,256)
    near=np.maximum((y-186+14*np.sin(x*.028))/27.,(x-418)/61.)
    near=np.maximum(near,(51-y+11*np.cos(x*.056))/29.)
    near=np.maximum(near,(x-y*.52-262)/81.)
    blood=np.array([105.,4.,8.])+(oil*16+bn(7,128)*11)[:,:,None]*[1.,.16,.26]
    film=mix(film,blood,(near+oil*.57-.46)*1.32)
    bar=splatter(byte(film),rng,[(163,119,21),(283,80,18),(336,182,33),(398,106,18)])
    # Stamped logging mark with a milled run-out on both faces. A
    # symmetric emblem avoids backward type on the opposite face.
    d=ImageDraw.Draw(bar,'RGBA')
    for offset,color in [(3,(229,222,192,155)),(0,(45,41,30,207))]:
        def stroke(points,w):
            d.line([(xx,yy+offset) for xx,yy in points],color,w,joint='curve')
        stroke([(158,159),(172,143),(237,143)],4)
        stroke([(161,140),(173,123),(231,123)],3)
        stroke([(311,143),(385,143),(402,127)],4)
        stroke([(313,123),(380,123),(395,107)],3)
        stroke([(271,85),(302,129),(271,173),(240,129),(271,85)],5)
        stroke([(271,107),(271,155)],6)
        for t in range(3):
            w=8+t*3
            stroke([(271-w,124+11*t),(271,107+t*10),(271+w,124+11*t)],5)
    paste(14,byte(mix(np.array(bar,float),np.array(film),np.clip((oil-.17)*.66,0,.78))))
    # Discard only low bits of grain. The phosphor, alpha mask and
    # branch silhouettes stay lossless. Keep the original TGA format.
    rgba=np.array(canvas)
    rgb=rgba[:,:,:3]
    rgb[:]=np.minimum(255,((rgb.astype('uint16')+2)//5)*5).astype('uint8')
    canvas=Image.fromarray(rgba)
    paste(10,glass)
    return canvas,glow.resize((512,512),Image.Resampling.LANCZOS)
