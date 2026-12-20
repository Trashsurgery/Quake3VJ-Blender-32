"""Kerf's hand-authored material recipes, mask and tiny oscilloscope."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont
from math import sin,cos,pi
ROOT='models/players/kerf/'
SKINS={'default':(115,123,121),'red':(188,46,26),'blue':(37,103,161)}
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
                color=np.array([54,94,50])*rng.uniform(.54,1.17)+np.array([32,38,11])*(j/34+bright)
                cc=tuple(np.clip(color.astype(int),0,255))+(255,)
                d.line([tuple(p),tuple(q)],cc,int(rng.integers(2,6)))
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
    paste(0,byte(bark))
    gore=(fibre*16+grain*6+n*13)[:,:,None]
    fresh=gore*[1.,.37,.32]+[128,21,17]
    torn=mix(bark,fresh,(groove*.66+.42*n+.38))
    paste(1,splatter(byte(torn),rng,[(81,85,63),(162,110,38),(217,54,35),(115,211,36)]))
    paste(2,byte(fresh+[11,8,13]))
    paste(3,byte([210,187,128]+(12*fibre+6*grain+11*n)[:,:,None]-np.clip((y*.006-.71-n*.16),0,1)[:,:,None]*[128,174,129]))
    patina=f(64,57)+f(23,18)*.92+grain*.63
    for k,col in [(4,[155,163,158]),(5,[53,58,59]),(6,SKINS[skin]),(11,[154,104,47]),(13,[224,134,32])]:
        a=8*n+8*grain+5*f(5,231)
        p=col+a[:,:,None]
        # Pits, scratches and oxidised patches in the old enamel.
        p=mix(p,[67,46,28],(patina-1.56)*.68)
        if k in (6,13):
            edge=np.minimum.reduce([x,y,255-x,255-y])
            chip=(patina+.94*f(45,55)+np.clip(2.-.077*edge,0,1)*2.-2.6)
            p=mix(p,[48,46,38],chip*1.72)
            p=mix(p,[179,171,147],chip-.71)
        im=byte(p)
        d=ImageDraw.Draw(im,'RGBA')
        for _ in range(80):
            X,Y=rng.integers(256,size=2)
            d.line([X,Y,X+rng.normal(0,24),Y+rng.normal(0,9)],(210,220,190,84),1)
        paste(k,im if k not in (6,13) else splatter(im,rng,[(37,146,14),(200,52,17)]))
    paste(7,byte([18,22,23]+(2.5*grain+n*2+3*np.sin(y*.89))[:,:,None]))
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
    canvas.paste(glass.resize((256,128)),(512,512))
    glow.paste(light.resize((256,128)),(512,512))
    # Driver paper ribs, fresnel lenses, riveted louvers, and stamped
    # enamel labels. All markings are baked into the atlas.
    def card(im,X,Y):canvas.paste(im.resize((128,128),Image.Resampling.LANCZOS),(X,Y))
    card(canvas.crop((256,512,512,768)),256,512)
    rad=np.hypot(x-128,y-128)
    cone=byte(np.array([72,61,49])*(.81+.17*np.sin(.45*rad)+.09*np.cos(.97*rad)+grain*.11)[:,:,None])
    card(cone,384,512)
    lens=mix(np.full((256,256,3),[175,44,5]),[255,181,55],1.49-rad/55.)
    lens*=np.clip((131-rad)/47,.34,1)[:,:,None]
    lens*=np.where(x%21<4,.80,1)[:,:,None]
    lamp=byte(lens)
    card(lamp,512,640)
    glow.paste(lamp.resize((128,128)),(512,640))
    for kind,X,Y,tint in [('louver',256,640,[72,68,59]),('52',384,640,SKINS[skin]),('serial',640,640,[44,44,37])]:
        tab=Image.new('RGB',(256,256),tuple(tint))
        pen=ImageDraw.Draw(tab)
        chalk=(228,206,161)
        def stamp(txt,a,b,size):
            pen.text((a,b),txt,fill=chalk,font=ImageFont.load_default(size=size),anchor='mm')
        if kind=='52':
            stamp('52',128,117,161)
            pen.rectangle([41,202,215,208],fill=chalk)
            pen.rectangle([78,49,84,191],fill=tuple(tint))
            pen.rectangle([159,49,165,191],fill=tuple(tint))
        elif kind=='serial':
            pen.rectangle([18,19,238,237],outline=(176,128,79),width=6)
            stamp('K E R F',128,88,52)
            pen.rectangle([40,128,218,134],fill=chalk)
            stamp('RSN     1952',128,171,29)
        else:
            for yy in range(46,218,34):
                pen.rounded_rectangle((39,yy,217,yy+23),11,fill=(132,134,119))
                pen.rounded_rectangle((37,yy-6,218,yy+17),11,fill=(17,16,14))
        for xx,yy in [(28,28),(228,28),(28,228),(228,228)]:
            pen.ellipse([xx-10,yy-9,xx+10,yy+12],fill=(52,37,24))
            pen.ellipse([xx-8,yy-9,xx+8,yy+7],fill=(142,141,122))
            pen.line([xx-6,yy+5,xx+6,yy-5],fill=(40,33,30),width=3)
        finish=np.asarray(tab)*(1+.10*n+.10*grain)[:,:,None]
        card(byte(mix(finish,[83,47,35],(patina-1.7)*.71)),X,Y)

    paste(12,sprig(rng,0.))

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
    paste(14,splatter(byte(film),rng,[(163,119,21),(283,80,18),(336,182,33),(398,106,18)]))
    return canvas,glow.resize((512,512),Image.Resampling.LANCZOS)
