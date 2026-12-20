"""Draw original atlases and synthesize mechanical player cues without external assets."""
from io import BytesIO
from math import pi
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from geometry import (STEEL, PAINT, IRON, PLATE, RUBBER, BRASS, GRILL, LAMP,
                      RIVET, VENTS, SERIAL, METER, BLACK, CONE, NUMBER, STAMP)

SKINS={'default':(111,114,108),'red':(154,39,30),'blue':(42,72,127)}
ROOT='models/players/resonator/'

def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def atlas(skin):
    """Painted plate, rolled steel, rubber, Bakelite, rust and a single tungsten tile."""
    paint=SKINS[skin]
    colors=[(145,146,139),paint,(57,57,52),(96,98,97),(33,30,26),(130,94,57),
            (67,61,51),(172,76,17),paint,(75,74,66),(40,36,29),(39,32,24),
            (23,21,19),(66,59,46),paint,(121,124,118)]
    rng=np.random.default_rng(1948)
    rgb=Image.new('RGB',(1024,1024))
    emit=Image.new('RGB',(1024,1024))
    y,x=np.mgrid[0:256,0:256]
    edge=np.minimum.reduce([x,y,255-x,255-y])
    radius=np.hypot(x-128,y-128)
    def noise(w,h=None):
        z=Image.fromarray(rng.normal(size=(h or w,w)).astype('float32'))
        return np.asarray(z.resize((256,256),Image.Resampling.BICUBIC))
    def mix(data,coat,mask):
        return data+(np.array(coat)-data)*np.clip(mask[...,None],0,1)
    for tile,color in enumerate(colors):
        fog=noise(5)*.47+noise(12)*.32+noise(33)*.24+noise(96)*.23
        grit=noise(256)
        stain=fog+noise(72,5)*.26+grit*.15
        detail=Image.new('RGB',(256,256),color)
        d=ImageDraw.Draw(detail)
        ink=(19,17,14)
        cream=(219,201,155)
        def font(text,at,size,fill):
            d.text(at,text,font=ImageFont.load_default(size=size),anchor='mm',fill=fill)
        if tile==METER:
            d.rounded_rectangle((18,19,238,228),15,fill=(102,91,67),outline=ink,width=10)
            d.rounded_rectangle((32,33,224,189),7,fill=(214,184,125),outline=ink,width=6)
            for a in range(-60,61,6):
                v=np.radians(a)
                r=102 if a%18 else 89
                d.line((127+r*np.sin(v),167-r*np.cos(v),127+116*np.sin(v),167-116*np.cos(v)),fill=ink if a<40 else (165,33,12),width=4)
            d.line((127,166,166,69),fill=(113,35,16),width=6)
            d.ellipse((113,150,141,178),fill=ink)
            font('V',(95,137),30,ink)
        if tile==NUMBER:
            font('08',(127,119),164,cream)
            for xx in [80,175]:d.rectangle((xx-3,41,xx+3,205),fill=color)
            d.rectangle((38,204,218,211),fill=cream)
        if tile==STAMP:
            font('R S N',(128,85),59,ink)
            d.rectangle((39,126,216,133),fill=ink)
            font('TYPE  08',(128,165),35,ink)
        if tile==SERIAL:
            d.rectangle((22,31,234,221),fill=ink,outline=(158,132,79),width=5)
            font('RESONATOR',(128,86),32,cream)
            d.rectangle((41,115,217,121),fill=cream)
            font('Nº  08    /    1948',(128,159),23,cream)
        if tile==VENTS:
            for j in range(35,224,36):
                d.rounded_rectangle((34,j,222,j+23),11,fill=(142,138,119))
                d.rounded_rectangle((33,j-4,223,j+17),10,fill=(17,16,14))
                d.line((49,j-5,207,j-5),fill=(39,28,17),width=3)
        data=np.array(detail,dtype=float)
        if tile==GRILL:
            a=(x+7*(y//12%2))%14-7
            b=y%12-6
            data*=np.where(a*a+b*b<28,.22,np.where(a*a+(b+1)**2<36,1.68,1.))[:,:,None]
        if tile==CONE:
            data*=(.86+.17*np.sin(.52*radius)+.08*np.cos(1.33*radius)+.14*np.cos(x*1.1)*np.cos(y*1.1))[:,:,None]
        if tile==LAMP:
            data=mix(data,(246,180,86),1.42-radius/48)
            data*=(.46+.54*np.clip((116-radius)/38,0,1))[:,:,None]
            data*=np.where((x%14)<3,.85,1)[:,:,None]
        else:
            # Worn paint at the corners, pitting, vertical runoff and oil-soaked edges.
            seam=np.exp(-np.square((edge-14)/14))
            data*=np.clip(.98+.12*fog+.075*grit-.27*seam+.14*(.5-y/255),.27,1.54)[:,:,None]
            if tile not in (RUBBER,BLACK,GRILL,CONE,METER):
                pits=stain+.87*seam+noise(8,2)*.22
                data=mix(data,(87,51,27),(pits-.68)*1.52)
                data=mix(data,(45,34,24),(pits-1.18)*2.)
                data=mix(data,(182,175,154),(-stain+1.14*seam-1.22)*2.42)
                data+=grit[:,:,None]*5
            if tile in (IRON,RUBBER,BLACK):
                data*=.93
        card=Image.fromarray(np.clip(data,0,255).astype('uint8'))
        d=ImageDraw.Draw(card)
        if tile not in (LAMP,GRILL,BLACK,RUBBER,CONE,METER):
            for i in range(155):
                a,b=rng.integers(9,247,size=2)
                if i%3==0: a=int(rng.choice([18,237]))
                tint=tuple(int(k) for k in np.clip(data[b,a]+rng.choice([-58,-30,48,60]),0,255))
                d.line((a,b,a+int(rng.integers(-7,13)),b+int(rng.integers(-9,19))),fill=tint)
        if tile in (RIVET,NUMBER,STAMP,VENTS,SERIAL):
            for a,b in ((28,28),(228,28),(28,228),(228,228)):
                d.ellipse((a-11,b-10,a+12,b+17),fill=(52,37,24))
                d.ellipse((a-9,b-9,a+9,b+8),fill=(122,119,102))
                d.arc((a-9,b-9,a+9,b+9),195,345,fill=(205,196,155),width=3)
                d.line((a-6,b+4,a+5,b-4),fill=(40,35,31),width=3)
        dest=(256*(tile%4),256*(tile//4))
        rgb.paste(card,dest)
        if tile==LAMP:emit.paste(card,dest)
    return rgb,emit.resize((256,256),Image.Resampling.BOX)
