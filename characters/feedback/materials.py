"""Hand-set phosphor glyphs, fracture map, bruised skin, enamel and audio for Feedback."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont
from geometry import (SKIN,FAT,MUSCLE,GUM,TOOTH,CLAW,MARROW,SCAB,WIRE,CORD,PLUG,
                      RUST,BLOOD,SALIVA,CASE,GRATE)

ROOT='models/players/feedback/'
SKINS={'default':(193,133,112),'red':(192,54,44),'blue':(77,108,169)}

def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))

def glass(phase=None):
    rng=np.random.default_rng(839)
    text=Image.new('L',(1024,512))
    ink=ImageDraw.Draw(text)
    alphabet={'C':[15,16,16,16,16,16,15], 'A':[14,17,17,31,17,17,17],
              'L':[16,16,16,16,16,16,31], 'I':[14,4,4,4,4,4,14],
              'B':[30,17,17,30,17,17,30], 'R':[30,17,17,30,20,18,17],
              'T':[31,4,4,4,4,4,4], 'E':[31,16,16,30,16,16,31]}
    # Keep the whole prompt on one line between the damaged edges of the glass.
    label='CALIBRATE'
    left,top,pitch,height,advance=212,144,10,16,66
    count=len(label) if phase is None else min(int(phase),len(label))
    for i,ch in enumerate(label[:count]):
        for j,row in enumerate(alphabet[ch]):
            for k in range(5):
                if row&(16>>k):
                    x=left+i*advance+k*pitch
                    y=top+j*height
                    ink.rectangle((x,y,x+pitch,y+height-1),255)
    if phase is not None and (count<len(label) or int(phase) in (10,11,14,15)):
        u=left+advance*count
        ink.rectangle((u,top+100,u+46,top+111),226)
    # The trace continues while the prompt waits for input.
    t=0. if phase is None else phase/16
    path=[]
    for u in range(26,997):
        v=371+np.sin(.083*u+6*np.pi*t)*10+np.sin(.19*u+10*np.pi*t)*4
        v+=46*np.sin(.068*u+6*np.pi*t)*np.exp(-((u-485-218*np.cos(2*np.pi*t))/143)**2)
        path.append((u,v))
    ink.line(path,222,width=8)
    mask=np.asarray(text).astype(float)/255.
    y,x=np.mgrid[0:512,0:1024]
    jitter=rng.integers(-1,2,512)
    jitter[177:182]+=3
    jitter[324:326]-=12
    xx=np.clip(x+jitter[:,None],0,1023)
    hot=mask[y,xx]
    halo=np.asarray(text.filter(ImageFilter.GaussianBlur(12))).astype(float)/255.
    sky=np.clip(1.2-((x-500)/560)**4-((y-248)/269)**4,0,1)
    grain=rng.normal(0,1.8,x.shape)+rng.normal(0,1.25,(512,1))
    # Etched graticule around the scope. The phosphor and beam move beneath
    # both the graticule and the point fractures.
    ticks=((abs(x-512)%68<3)|(abs(y-371)%44<2))&(y>292)&(y<450)
    base=sky[:,:,None]*np.array([10,39,32])+grain[:,:,None]+ticks[:,:,None]*[1,13,10]
    scan=(.84+.16*np.cos(y*1.55))*(.9+.1*np.sin(x*2.09))
    reflection=np.exp(-((y-61-.00015*(x-500)**2)/28)**2)*np.exp(-((x-300)/460)**2)
    rgb=base+reflection[:,:,None]*[56,65,69]+(hot*scan)[:,:,None]*[88,120,95]
    glow=base*.63+(hot*scan)[:,:,None]*[180,244,188]+halo[:,:,None]*[41,98,71]
    for j in [51,89,190,283,312,433,452]:
        start=int(rng.integers(10,806))
        rgb[j:j+2,start:start+166]+=[11,31,26]
    if phase is not None:
        # A dim rolling scan line crosses the phosphor beneath the fixed damage.
        sweep=np.exp(-(((y-32*phase+256)%512-256)/18)**2)
        glow+=sweep[...,None]*[7.,29.,21.]*sky[...,None]
    # Each fissure has a shadow, a bright chipped edge and splinters.
    cracks=Image.new('L',(1024,512))
    d=ImageDraw.Draw(cracks)
    def fracture(cx,cy,count,length):
        d.ellipse((cx-15,cy-9,cx+15,cy+10),fill=250)
        for k in range(count):
            direction=2*np.pi*k/count+rng.uniform(-.17,.17)
            a,b=cx,cy
            for j in range(int(rng.uniform(.26,1.4)*length)):
                angle=direction+rng.uniform(-.44,.44)
                step=rng.uniform(9,29)
                nx=a+np.cos(angle)*step*1.45
                ny=b+np.sin(angle)*step
                d.line((a,b,nx,ny),255,width=max(1,5-j//2))
                if rng.random()<.41:
                    fork=angle+rng.choice([-1,1])*rng.uniform(.48,1.34)
                    d.line((a,b,a+49*np.cos(fork),b+39*np.sin(fork)),210,width=2)
                a,b=nx,ny
    fracture(836,268,11,16)
    fracture(190,92,7,9)
    fracture(343,465,5,6)
    for i in range(70):
        a,b=rng.normal((843,266),(41,27))
        d.line((a,b,a+rng.uniform(-18,21),b+rng.uniform(-6,9)),205,width=2)
    broken=np.asarray(cracks,dtype=float)/255
    rgb+=np.roll(broken,2,axis=0)[:,:,None]*[107,126,133]
    rgb=mix(rgb,(3,4,5),broken)
    glow*=(1-broken)[:,:,None]
    # Blood tracks converge on the two actual glass fractures and descend across the bezel.
    stain=Image.new('L',(1024,512))
    d=ImageDraw.Draw(stain)
    for a,b,rad in [(848,268,42),(150,90,34),(343,466,41),(98,401,20),(977,131,15)]:
        for _ in range(175):
            u,v=rng.normal((a,b),(rad,rad*.63))
            r=1+rng.exponential(2.9)
            d.ellipse((u-r*1.42,v-r,u+r*1.42,v+r),fill=int(rng.integers(95,256)))
        for j in range(7):
            u=a+rng.normal()*rad*.7
            v=b+rng.normal()*12
            r=rng.uniform(3,12)
            for _ in range(int(rng.uniform(3,13)) if j else 23):
                h=rng.uniform(10,27)
                nu=u+rng.normal(0,2.7)
                d.line((u,v,nu,v+h),246,width=int(r*1.59))
                u,v=nu,v+h
                r=max(1.5,r*.93)
            d.ellipse((u-r,v-r*.9,u+r,v+r*1.63),fill=255)
    bleed=np.asarray(stain,dtype=float)/255.
    rgb=mix(rgb,(55,3,8),np.asarray(stain.filter(ImageFilter.GaussianBlur(6)))/290)
    rgb=mix(rgb,np.array([121,6,13])+grain[:,:,None]*2,bleed)
    rgb+=np.maximum(0,bleed-np.roll(bleed,3,1))[:,:,None]*[69,32,24]
    return byte(rgb),byte(glow*(1-bleed[:,:,None])**2)

def tissue(tile,skin):
    rng=np.random.default_rng(72+tile*97)
    size=256,128
    y,x=np.mgrid[0:128,0:256]
    def fuzz(w,h): return noise(rng,w,h,size)
    grain=fuzz(256,128)
    m=fuzz(7,5)*.76+fuzz(19,10)*.49+fuzz(49,23)*.36+fuzz(99,64)*.18
    bruise=fuzz(9,7)+.4*m
    stria=np.sin(.67*x+.05*y+fuzz(6,5)*2.24+fuzz(26,9))
    colors=[SKINS[skin],(192,150,108),(138,36,41),(162,54,58),(212,192,132),(193,157,97),
            (132,57,57),(64,12,24),(15,17,20),(80,33,22),(186,137,70),(90,72,53),
            (126,4,13),(211,158,125),(103,96,72),(34,30,26)]
    data=np.ones((*x.shape,3))*colors[tile]
    if tile in (SKIN,FAT,MUSCLE,GUM,MARROW,SCAB):
        # Broken, tapering venules and translucent bruising under the surface.
        ink=Image.new('L',size)
        pen=ImageDraw.Draw(ink)
        def vein(p,angle,width,n):
            for _ in range(n):
                angle+=rng.uniform(-.51,.51)
                q=p+rng.uniform(4,10)*np.array([np.cos(angle),np.sin(angle)])
                pen.line((*p,*q),fill=177,width=width)
                if width>1 and rng.random()<.24:
                    vein(q,angle+rng.choice([-1,1])*.98,width-1,6)
                p=q
        for j in range(7):
            vein(np.array([rng.uniform(0,256),rng.uniform(0,128)]),rng.uniform(0,6.28),rng.choice([1,2,3]),16)
        vessel=np.asarray(ink,dtype=float)/255.
        spread=np.asarray(ink.filter(ImageFilter.GaussianBlur(3)),dtype=float)/255.
        data=mix(data,(68,26,50),.42*(bruise-.24))
        data=mix(data,(119,12,24),np.maximum(0,m-.57)*.67)
        data=mix(data,(57,16,31),.76*vessel+.65*spread)
        data+=m[:,:,None]*14+grain[:,:,None]*5.6
        if tile in (MUSCLE,MARROW):
            # Raised fascicles with darker separation and occasional
            # cream connective fibres, following the length of the tendon.
            tendon=x+.041*y+fuzz(5,3)*2.4+fuzz(18,4)*.81
            ridge=(.5+.5*np.cos(tendon*.36))**3
            data+=stria[:,:,None]*[18,11,8]+fuzz(77,3)[:,:,None]*7
            data+=ridge[...,None]*[22,11,13]-(ridge**2)[...,None]*[37,25,25]
            data=mix(data,(238,173,121),(.5+.5*np.sin(.49*tendon))**11*.42*np.maximum(0,bruise))
        if tile==GUM:
            data+=fuzz(24,3)[:,:,None]*10
            data=mix(data,(88,9,29),np.maximum(0,np.sin(y*.21+m))**6*.4)
        if tile==SKIN:
            stretch=y+.08*x+fuzz(5,6)*4.8+fuzz(9,9)*1.3
            wrinkle=np.exp(-((stretch%27.-14.)/1.72)**2)
            data+=((np.roll(wrinkle,2,0)-wrinkle)*np.clip(m+.84,0,1))[...,None]*[26,21,18]
            data=mix(data,(225,155,115),np.clip(grain-1.25,0,1)*.23)
        data=mix(data,(51,4,8),np.clip(bruise+m*.53-1.16,0,1)*.71)
    elif tile in (TOOTH,CLAW):
        crust=fuzz(46,5)
        data+=m[:,:,None]*12+crust[:,:,None]*6+grain[:,:,None]*3
        data=mix(data,(95,49,15),.7-y/95+m*.31)
        data=mix(data,(97,14,11),1.47-y/27+crust*.32)
        data=mix(data,(46,25,12),(m+.33*crust-1.17)*1.95)
        # Preserve irregular dark pits at the roots but catch more light
        # down the length of translucent worn enamel.
        ivory=np.exp(-((x-128+.02*y+7*crust)/64.)**2)*np.clip((y-35)/54,0,1)
        data+=ivory[...,None]*[25,32,38]+fuzz(131,3)[...,None]*3
        crack=(np.abs(x-85-4*np.cos(y*.16)-fuzz(9,12)*2)<1.7)&(y>79)
        data[crack]*=.55
        data=mix(data,(120,79,36),(y-108)/22+.25*crust)
    elif tile in (WIRE,CORD,PLUG):
        data+=grain[:,:,None]*2
        gaiter=(.5+.5*np.sin(y*.68))**4
        data*=1.-.33*gaiter[...,None]
        data+=((.5+.5*np.sin(x*.055))**12)[...,None]*[12,11,10]
        if tile==CORD:
            data=mix(data,(176,116,61),(np.sin(.32*y+.13*x)-.87)*3.)
        if tile==PLUG:data+=m[:,:,None]*17+np.cos(y[:,:,None]*.72)*12
    elif tile in (RUST,CASE,GRATE):
        data+=m[:,:,None]*14+grain[:,:,None]*5
        data=mix(data,(65,30,15),(bruise-.7))
        if tile==GRATE:
            grille=((x%17)<9)&(y>13)&(y<114)
            data[grille]=[6,5,5]
    else:
        data+=m[:,:,None]*9+grain[:,:,None]*2.25
    return byte(data)

def foundry(skin):
    """Painted plate, rolled steel, rubber, Bakelite, rust and a single tungsten tile."""
    STEEL, PAINT, IRON, PLATE, RUBBER, BRASS, GRILL, LAMP, RIVET, VENTS, SERIAL, METER, BLACK, CONE, NUMBER, STAMP = range(16)
    paint={'default':(111,115,114),'red':(154,39,30),'blue':(42,72,127)}[skin]
    colors=[(145,146,139),paint,(57,57,52),(96,98,97),(33,30,26),(130,94,57),
            (67,61,51),(172,76,17),paint,(75,74,66),(40,36,29),(39,32,24),
            (23,21,19),(66,59,46),paint,(121,124,118)]
    rng=np.random.default_rng(1949)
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
            d.arc((24,51,230,265),215,319,fill=(106,77,34),width=2)
            font('0',(66,121),18,ink)
            font('120',(127,90),15,ink)
            font('240',(191,121),16,(147,43,17))
            font('T 49',(127,201),18,cream)
            d.ellipse((113,150,141,178),fill=ink)
            font('V',(95,137),30,ink)
        if tile==NUMBER:
            font('49',(127,119),164,cream)
            for xx in [80,175]:d.rectangle((xx-3,41,xx+3,205),fill=color)
            d.rectangle((38,204,218,211),fill=cream)
        if tile==STAMP:
            font('F B K',(128,85),59,ink)
            d.rectangle((39,126,216,133),fill=ink)
            font('TYPE  49',(128,165),35,ink)
        if tile==SERIAL:
            d.rectangle((22,31,234,221),fill=ink,outline=(158,132,79),width=5)
            font('FEEDBACK',(128,86),32,cream)
            d.rectangle((41,115,217,121),fill=cream)
            font('Nº  49    /    1949',(128,159),23,cream)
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
            data*=(.86+.17*np.sin(.52*radius)+.49*np.cos(1.33*radius)+.14*np.cos(x*1.1)*np.cos(y*1.1))[:,:,None]
        if tile==LAMP:
            # Unwrapped amber glass with a smoked shoulder, dark anode strips,
            # ceramic collar and separate double heater. Retain value range
            # when sampled as additive emission as well as diffuse colour.
            u=x/256
            shoulder=np.clip(np.minimum(y-15,231-y)/53,0,1)
            stripe=np.cos((u-.055)*np.pi*10)
            core=shoulder*(.42+.58*stripe**2)
            data=core[...,None]*[179,76,13]+[39,25,23]
            wire=np.clip((stripe-.64)*4,0,1)*np.clip((y-39)/27,0,1)*np.clip((171-y)/14,0,1)
            data+=wire[...,None]*[93,132,77]+np.maximum(0,-stripe)[...,None]**17*[39,30,24]
            data+=np.exp(-((y-184)/7)**2)[...,None]*[117,71,37]
            data+=np.exp(-((x-115)/8)**2)[...,None]*[48,66,70]
            data+=grit[...,None]*3.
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
            if tile in (STEEL,PLATE,IRON,BRASS):
                brushed=noise(6,233)*.049+noise(4,32)*.032
                data*=1+brushed[...,None]
                if tile==STEEL:
                    data+=np.array([-12,-5,1])+np.exp(-((x-132)/46)**2)[...,None]*[18,18,14]
                if tile==BRASS:
                    data+=np.array([38,21,4])
                    data=mix(data,(39,67,60),np.clip(fog-.57,0,1))
            if tile in (PAINT,RIVET,NUMBER,STAMP,PLATE):
                rim=np.exp(-((edge-17)/3.2)**2)
                data=mix(data,(204,199,172),rim*np.clip(1.12+stain*1.52,0,1))
                data=mix(data,(52,39,28),np.roll(rim,5,0)*.34)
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
        if tile==LAMP:emit.paste(card.point(lambda v:max(0,v-39)),dest)
        if tile==METER:
            warm=np.exp(-((x-119)/128)**2-((y-92)/80)**2)
            emit.paste(byte(np.array(card)*warm[...,None]*np.array([.32,.26,.16])),dest)
    return rgb,emit

def atlas(skin):
    diffuse,emit=Image.new('RGB',(1024,1024)),Image.new('RGB',(1024,1024))
    a,b=glass()
    metal,light=foundry(skin)
    for canvas,glassmap,tiles in [(diffuse,a,metal),(emit,b,light)]:
        canvas.paste(glassmap.resize((512,512),Image.Resampling.LANCZOS),(0,0))
        canvas.paste(tiles.resize((512,512),Image.Resampling.LANCZOS),(512,0))
    for k in range(16):
        diffuse.paste(tissue(k,skin),((k%4)*256,512+(k//4)*128))
    return diffuse,emit.resize((512,512),Image.Resampling.BILINEAR)
