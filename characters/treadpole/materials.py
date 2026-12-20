"""Granular frog skin, metallic irises, weathered machinery and sound cues for Treadpole."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont
from geometry import (SKIN,FAT,MUSCLE,GUM,TOOTH,CLAW,MARROW,SCAB,WIRE,CORD,PLUG,
                      RUST,BLOOD,SALIVA,CASE,GRATE,FACE_CHART,PILOT_IRIS,CHIN_CHART,NARES,LID,VEIL,BIB)

ROOT='models/players/treadpole/'
SKINS={'default':(168,99,86),'red':(192,54,44),'blue':(77,108,169)}

def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))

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
            data+=stria[:,:,None]*[21,14,10]+fuzz(77,3)[:,:,None]*6
        if tile==GUM: data+=fuzz(24,3)[:,:,None]*10
        data=mix(data,(51,4,8),np.clip(bruise+m*.53-1.16,0,1)*.71)
    elif tile in (TOOTH,CLAW):
        crust=fuzz(46,5)
        data+=m[:,:,None]*12+crust[:,:,None]*6+grain[:,:,None]*3
        data=mix(data,(95,49,15),.7-y/95+m*.31)
        data=mix(data,(97,14,11),1.47-y/27+crust*.32)
        data=mix(data,(46,25,12),(m+.33*crust-1.13)*1.95)
        data=mix(data,(120,79,36),(y-108)/22+.25*crust)
    elif tile in (WIRE,CORD,PLUG):
        data+=grain[:,:,None]*2
        data*=np.where(y[:,:,None]%12<2,.65,1.0)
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
    paint={'default':(96,104,79),'red':(154,39,30),'blue':(42,72,127)}[skin]
    colors=[(145,146,139),paint,(57,57,52),(96,98,97),(33,30,26),(130,94,57),
            (67,61,51),(172,76,17),paint,(75,74,66),(40,36,29),(39,32,24),
            (23,21,19),(66,59,46),paint,(121,124,118)]
    rng=np.random.default_rng(1951)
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
            font('51',(127,119),164,cream)
            for xx in [80,175]:d.rectangle((xx-3,41,xx+3,205),fill=color)
            d.rectangle((38,204,218,211),fill=cream)
        if tile==STAMP:
            font('L T C',(128,85),59,ink)
            d.rectangle((39,126,216,133),fill=ink)
            font('TYPE  51',(128,165),35,ink)
        if tile==SERIAL:
            d.rectangle((22,31,234,221),fill=ink,outline=(158,132,79),width=5)
            font('TREADPOLE',(128,86),32,cream)
            d.rectangle((41,115,217,121),fill=cream)
            font('Nº  51    /    1951',(128,159),23,cream)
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
    return rgb,emit

def marsh(skin):
    """Dorsal mottling, white flecks, cream ventral granulation and glassy eyes."""
    jade={'default':(85,146,102),'red':(139,134,76),'blue':(52,127,155)}[skin]
    colors=[(0,0,0),jade,(208,202,156),(186,159,112),(54,98,70),(108,167,95),
            (129,42,39),(99,106,64),(216,224,184),(24,4,10),(9,12,11),(171,62,71),
            (77,40,25),(159,176,94),(183,176,114),(117,159,83)]
    canvas=Image.new('RGB',(1024,1024))
    rng=np.random.default_rng(8123)
    y,x=np.mgrid[0:256,0:256]
    def fuzz(w,h=None):return noise(rng,w,h or w,(256,256))
    for k,tint in enumerate(colors):
        p=np.ones((*x.shape,3))*tint
        broad=.83*fuzz(5)+.43*fuzz(11)+.25*fuzz(28)
        grain=fuzz(256)
        if k==0:
            # Contracted horizontal pupil, iris fibres and two corneal reflections.
            a,b=(x-127.5)/113.,(y-127.5)/113.
            r=np.hypot(a,b)
            theta=np.arctan2(b,a)
            radial=np.sin(theta*117+2*np.sin(7*r+theta*5))+.44*np.cos(theta*209+2*r)
            p[:]=[176,132,62]
            p+=np.clip(.8+b*.54-r*.3,0,1)[:,:,None]*[68,67,48]
            p+=(radial*14+grain*18+broad*10+.9*fuzz(95)*18)[:,:,None]
            p=mix(p,(21,24,14),np.clip(fuzz(85)+grain*.49-.94,0,1)*.88)
            p=mix(p,(29,21,13),(r-.785)*13+grain*.16)
            p=mix(p,(8,12,12),(r-.87)*12)
            slit=np.sqrt((a/.77)**2+(b/.392)**2)
            p=mix(p,(75,54,27),13*(1.092-slit)+fuzz(67)*.22)
            p=mix(p,[4,7,7],(1.02-slit)*32)
            p+=np.exp(-((a+.12)**2/.37+(b+.27)**2/.037))[:,:,None]*[27,41,48]
            for u,v,radius in [(-.29,-.28,.128),(-.12,-.4,.043),(.46,.27,.027)]:
                p=mix(p,(246,255,251),(.99-np.hypot(a-u,b-v)/radius)*11)
        else:
            scale=9.6 if k!=10 else 1
            p+=(broad*scale+grain*scale*.24)[:,:,None]
            if k in [1,4,5,7,15]:
                p+=np.clip(fuzz(9)-.42,-1,1)[:,:,None]*[15,7,-10]
                p+=fuzz(65)[:,:,None]*4.2+grain[:,:,None]*2.9
                p=mix(p,(27,68,48),np.maximum(broad+fuzz(50)*.31-1.05,0)*.21)
                p+=np.clip(fuzz(104)+grain*.2-.44,0,1)[:,:,None]*[9,10,6]
            if k in [1,2,3,5,14]:
                bumps=np.zeros_like(x,dtype=float)
                size=7 if k in (2,14) else 4
                pts=rng.uniform(.09,.91,(70,70,2))
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        u=x//size+dx+1
                        v=y//size+dy+1
                        d=np.hypot(x/size-u+1-pts[u,v,0],y/size-v+1-pts[u,v,1])
                        bumps=np.maximum(bumps,np.clip(1.1-d*1.95,0,1))
                p+=(bumps-.45)[:,:,None]*(36 if k in (2,14) else 17)
            if k in (1,5):
                for i in range(140 if k==1 else 41):
                    u,v=rng.uniform(12,243,2)
                    radius=rng.uniform(.87,3.05)
                    field=(radius-np.hypot(x-u,(y-v)*1.35)+.2*grain)
                    p=mix(p,(224,231,196),np.clip(field+.32,0,1)*.84)
            if k in (6,11,12):
                p+=fuzz(82,8)[:,:,None]*6.7
            if k==14:
                p+=np.sin(x*.27+broad)[:,:,None]*4.
        canvas.paste(byte(p),(256*(k%4),256*(k//4)))
    return canvas.resize((512,512),Image.Resampling.LANCZOS)

def pilot_finish(diffuse,skin):
    """Reproduce Moss's seeded pigment charts at the pilot's atlas scale."""
    jade={'default':(86,151,83),'red':(177,88,54),'blue':(56,133,165)}[skin]
    colors=[(0,0,0),jade,(235,226,207),(194,180,147),(67,109,62),(136,173,77),
            (129,159,77),(111,118,67),(216,224,184),(90,50,46),(9,12,11),(171,62,71),
            (175,167,92),(155,163,91),(208,196,179),(152,183,119)]
    canvas=Image.new('RGB',(1024,1024))
    rng=np.random.default_rng(8123)
    y,x=np.mgrid[0:256,0:256]
    def fuzz(w,h=None):return noise(rng,w,h or w,(256,256))
    for k,tint in enumerate(colors):
        p=np.ones((*x.shape,3))*tint
        broad=.83*fuzz(5)+.43*fuzz(11)+.25*fuzz(28)
        grain=fuzz(256)
        if k==0:
            # Contracted horizontal pupil, iris fibres and two corneal reflections.
            a,b=(x-127.5)/113.,(y-127.5)/113.
            r=np.hypot(a,b)
            theta=np.arctan2(b,a)
            radial=np.sin(theta*117+2*np.sin(7*r+theta*5))+.44*np.cos(theta*209+2*r)
            p[:]=[153,132,116]
            p+=np.clip(.8+b*.54-r*.3,0,1)[:,:,None]*[54,56,55]
            p+=(radial*7+grain*13+broad*9+.9*fuzz(95)*13)[:,:,None]
            p=mix(p,(21,24,14),np.clip(fuzz(85)+grain*.49-.94,0,1)*.88)
            p=mix(p,(29,21,13),(r-.853)*13+grain*.16)
            p=mix(p,(8,12,12),(r-.912)*14)
            slit=np.sqrt((a/.627)**2+(b/.336)**2)
            p=mix(p,(75,54,27),13*(1.092-slit)+fuzz(67)*.22)
            p=mix(p,[4,7,7],(1.02-slit)*32)
            p+=np.exp(-((a+.12)**2/.37+(b+.27)**2/.037))[:,:,None]*[27,41,48]
            for u,v,radius in [(-.27,-.24,.073),(-.16,-.31,.027),(.46,.21,.022)]:
                p=mix(p,(246,255,251),(.99-np.hypot(a-u,b-v)/radius)*11)
        else:
            scale=5.85 if k!=10 else 1
            p+=(broad*scale+grain*scale*.24)[:,:,None]
            if k in [1,4,5,7,15]:
                p+=np.clip(fuzz(9)-.42,-1,1)[:,:,None]*[6,4,-5]
                p+=fuzz(65)[:,:,None]*4.8+grain[:,:,None]*2.6
                p=mix(p,(27,68,48),np.maximum(broad+fuzz(50)*.31-1.05,0)*.21)
                p+=np.clip(fuzz(104)+grain*.2-.44,0,1)[:,:,None]*[9,10,6]
            if k in [1,2,3,5,14]:
                bumps=np.zeros_like(x,dtype=float)
                size=7 if k in (2,14) else 4
                pts=rng.uniform(.09,.91,(70,70,2))
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        u=x//size+dx+1
                        v=y//size+dy+1
                        d=np.hypot(x/size-u+1-pts[u,v,0],y/size-v+1-pts[u,v,1])
                        bumps=np.maximum(bumps,np.clip(1.1-d*1.95,0,1))
                p+=(bumps-.45)[:,:,None]*(36 if k in (2,14) else 17)
            if k in (1,5):
                if k==1:unspotted=p.copy()
                for i in range(39 if k==1 else 17):
                    u,v=rng.uniform(12,243,2)
                    radius=rng.uniform(.62,1.72)
                    field=(radius-np.hypot(x-u,(y-v)*1.35)+.2*grain)
                    p=mix(p,(224,231,196),np.clip(field+.32,0,1)*.34)
            if k in (6,11,12):
                p+=fuzz(82,8)[:,:,None]*6.7
            if k==14:
                p+=np.sin(x*.27+broad)[:,:,None]*4.
        if k in (1,5,6,15):
            # Minute granular pits and irregular pale islands, without hard UV boundaries.
            p+=np.clip((fuzz(31)+.5*broad-1.4),0,1)[:,:,None]*[11,10,7]
            p=mix(p,(43,80,37),np.clip(fuzz(131)+grain*.52-1.6,0,1)*.34)
        if k==14:
            p+=np.sin(.19*x+fuzz(3,6)*1.3)[:,:,None]*7.1
        if k in (1,2):
            # The UV cuts on the inner and outer edges of a rolled limb meet
            # at 4.5% and 95.5% of the tile. Continue the grain through both.
            wide=np.clip((np.abs(x-127.5)-85.)/29.,0.,1.)
            d=np.round((x[0]-11.)%233.).astype(int)
            shared=p[:,np.where(d<116,108+d,108+d-233).clip(0,255)]
            p=mix(p,shared,wide*wide*(3.-2.*wide))
        if k==5:
            # Feather the small opening into the surrounding nose, leaving a
            # softly shaded rim and a dark center visible from a low angle.
            radial=np.hypot(x-127.5,y-127.5)/109.
            p=np.array(jade,float)+(4.*broad+2.*grain)[:,:,None]
            p=mix(p,p+[10.,7.,6.],np.exp(-((radial-.764)/.126)**2))
            p=mix(p,(98.,49.,54.),np.clip((.81-radial)/.28,0.,1.))
            p=mix(p,(47.,20.,23.),np.clip((.65-radial)/.49,0.,1.))
        if k in (10,11):
            # A soft wet line along each lid makes the meeting edge visible.
            d=(y-11.)/233.
            u=(x-127.5)/107.
            tint=np.array(jade,float)
            if k==11:tint=tint*.63+np.array([167.,172.,135.])*.37
            p=tint+(3.6*broad+grain*2.5)[:,:,None]
            p+=np.exp(-((d-.21)/.28)**2)[:,:,None]*[5.,5.,3.]
            p-=np.exp(-((d-.0005)/.012)**2)[:,:,None]*[50.,61.,42.]
            p+=np.exp(-((d-.027)/.014)**2)[:,:,None]*[9.,9.,6.]
            p-=np.square(u)[:,:,None]*[8.,14.,8.]
        if k==2:cream=p.copy()
        canvas.paste(byte(p),(256*(k%4),256*(k//4)))
    # Match the Moss pigment field along the cheek and over the crown.
    y,x=np.mgrid[0:256,0:512]
    u=(x-255.5)/(256*1.91)+.5
    v=(y-127.5)/(256*.91)+.5
    jade=np.concatenate([unspotted,unspotted[:,::-1]],axis=1)
    variation=noise(rng,18,9,(512,256))*.64+noise(rng,58,26,(512,256))*.33
    jade+=(variation*8.3+noise(rng,512,256,(512,256))*2.9)[:,:,None]
    for _ in range(145):
        cx,cy=rng.uniform(40,472),rng.uniform(23,210)
        d=np.hypot((x-cx)*.84,(y-cy)*1.22)
        fade=.59*np.clip((.8-v)/.39,0,1)
        jade=mix(jade,[211.,219.,187.],np.clip(rng.uniform(.81,2.21)-d,0.,1.)*fade)
    cream=np.concatenate([cream,cream[:,::-1]],axis=1)
    ripple=np.concatenate([broad,broad[:,::-1]],axis=1)
    margin=.16+.104*np.clip(v/.57,0,1)**2+.009*np.sin(15*v)+.004*ripple
    # Wrap the green around the jaw hinge.
    shoulder=np.exp(-((v-.579)/.154)**2)*np.clip((.28-np.minimum(u,1.-u))/.048,0.,1.)
    margin-=.134*shoulder
    skin=np.clip((np.minimum(u,1.-u)-margin)/(.041+.052*shoulder)+.5,0.,1.)
    p=mix(cream,jade,skin*skin*(3.-2.*skin))
    # Approximate the local cheek coordinates in the curved UV chart.
    # A thin, shaded rim picks out both tympana without a separate raised part.
    du=255.5-abs(x-255.5)-169.9
    dv=y-175.5
    dx=(5.*dv-.22*du)/18.81
    dz=(3.85*du-2.*dv)/18.81
    r=np.hypot((dx+.15*dz)/1.99,dz/2.19)
    membrane=p*.31+[95.,60.,55.]+(3.8*variation-2.2*dz)[:,:,None]
    p=mix(p,membrane,np.clip((1.06-r)*7.1,0.,1.))
    p-=np.exp(-((r-.934)/.095)**2)[:,:,None]*[24.,28.,22.]
    rim=np.exp(-((r-1.105)/.109)**2)*np.clip(1.-.28*dz,.28,1.6)
    p+=rim[:,:,None]*[18.,17.,10.]
    a,b=abs(u-.5)/.22,(v-.57)/.425
    cheek=np.clip((np.hypot(a,b)-.898)*7.,0.,1.)*np.clip((v-.57)*13,0.,1.)
    p=mix(p,p*.58+[101.,97.,87.],cheek*.84)
    diffuse.paste(byte(p),FACE_CHART[:2])
    # Moss's iris keeps its full resolution. The smaller charts only cover
    # a few pixels at gameplay scale. The pilot's hands use the same green.
    for k,(x,y,w,h) in [(0,PILOT_IRIS),(1,(128,128,128,128)),(2,CHIN_CHART),
                        (5,NARES),(10,LID),(11,VEIL)]:
        u,v=256*(k%4),256*(k//4)
        tile=canvas.crop((u,v,u+256,v+256))
        if k==2:
            diffuse.paste(tile.resize(BIB[2:],Image.Resampling.LANCZOS),BIB[:2])
            radial=abs(np.arange(256)-127.5)/(256*.91)
            neck=np.clip((radial-.266)/.061,0.,1.)[None,:]
            skin=np.array(canvas.crop((256,0,512,256)),float)
            tile=byte(mix(np.array(tile,float),skin,neck*neck*(3.-2.*neck)))
        diffuse.paste(tile.resize((w,h),Image.Resampling.LANCZOS),(x,y))

def atlas(skin):
    diffuse,emit=Image.new('RGB',(1024,1024)),Image.new('RGB',(1024,1024))
    diffuse.paste(marsh(skin),(0,0))
    for dest,metal in zip((diffuse,emit),foundry(skin)):
        dest.paste(metal.resize((512,512),Image.Resampling.LANCZOS),(512,0))
    for k in range(16):
        if k in (0,1,4,5,6,11,13,14,15):continue  # reserved for the pilot
        diffuse.paste(tissue(k,skin),((k%4)*256,512+(k//4)*128))
    pilot_finish(diffuse,skin)
    return diffuse,emit.resize((512,512),Image.Resampling.BILINEAR)
