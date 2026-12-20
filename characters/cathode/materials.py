"""Hand-set phosphor glyphs, fracture map, bruised skin, enamel and audio for Cathode."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from geometry import (SKIN,FAT,MUSCLE,GUM,TOOTH,CLAW,MARROW,SCAB,WIRE,CORD,PLUG,
                      RUST,BLOOD,SALIVA,CASE,GRATE)

ROOT='models/players/cathode/'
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
    alphabet={'F':[31,16,16,30,16,16,16], 'E':[31,16,16,30,16,16,31],
              'D':[30,17,17,17,17,17,30], 'M':[17,27,21,21,17,17,17]}
    count=6 if phase is None else min(6,(int(phase)+1)//2)
    for start,line,top in [(0,'FEED',126),(4,'ME',275)]:
        visible=max(0,min(len(line),count-start))
        if phase is not None and start<=count<start+len(line):
            left=512-(len(line)*6-1)*12+visible*144
            ink.rectangle((left,top+100,left+102,top+111),220 if int(phase)%2 else 142)
        for i,ch in enumerate(line[:visible]):
            for j,row in enumerate(alphabet[ch]):
                for k in range(5):
                    if row&(16>>k):
                        x=512-(len(line)*6-1)*12+(6*i+k)*24
                        ink.rectangle((x,top+j*16,x+23,top+15+j*16),255)
    # The beam cuts out during vertical retrace. The residual light fades
    # before the cursor comes back. Only the phosphor changes behind the damage.
    if phase is not None and int(phase)==15:
        text=text.point(lambda v:v*.38)
    mask=np.asarray(text).astype(float)/255.
    y,x=np.mgrid[0:512,0:1024]
    jitter=rng.integers(-1,2,512)
    jitter[177:182]+=8
    jitter[324:326]-=12
    xx=np.clip(x+jitter[:,None],0,1023)
    hot=mask[y,xx]
    halo=np.asarray(text.filter(ImageFilter.GaussianBlur(12))).astype(float)/255.
    sky=np.clip(1.2-((x-500)/560)**4-((y-248)/269)**4,0,1)
    grain=rng.normal(0,1.8,x.shape)+rng.normal(0,1.25,(512,1))
    base=sky[:,:,None]*np.array([7,34,32])+grain[:,:,None]
    # The inner mask and a pair of curved highlights follow the bowed glass.
    bezel=np.clip(((x-512)/489)**8+((y-256)/243)**8,0,1)
    base*=1-.88*bezel[...,None]
    catch=np.exp(-((y-71-.00019*(x-462)**2)/6.5)**2)*np.exp(-((x-328)/284)**2)
    edge=np.exp(-((x-904+.00056*(y-258)**2)/15)**2)*np.exp(-((y-195)/153)**2)
    base+=catch[...,None]*[28,43,44]+edge[...,None]*[9,19,26]
    scan=(.84+.16*np.cos(y*1.55))*(.9+.1*np.sin(x*2.09))
    reflection=np.exp(-((y-61-.00015*(x-500)**2)/28)**2)*np.exp(-((x-300)/460)**2)
    rgb=base+reflection[:,:,None]*[56,65,69]+(hot*scan)[:,:,None]*[73,125,96]
    glow=base*.63+(hot*scan)[:,:,None]*[154,252,202]+halo[:,:,None]*[36,103,73]
    for j in [51,89,190,283,312,433,452]:
        start=int(rng.integers(10,806))
        rgb[j:j+2,start:start+166]+=[11,31,26]
    if phase is not None:
        # A dim rolling scan line crosses the phosphor beneath the fixed damage.
        sweep=np.exp(-(((y-32*phase+256)%512-256)/18)**2)
        glow+=sweep[...,None]*[5.,35.,26.]*sky[...,None]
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
    fracture(802,258,11,16)
    fracture(190,92,7,9)
    fracture(343,465,5,6)
    for i in range(70):
        a,b=rng.normal((805,262),(41,27))
        d.line((a,b,a+rng.uniform(-18,21),b+rng.uniform(-6,9)),205,width=2)
    broken=np.asarray(cracks,dtype=float)/255
    rgb+=np.roll(broken,3,axis=0)[:,:,None]*[128,161,163]
    rgb=mix(rgb,(3,4,5),broken)
    glow*=(1-broken)[:,:,None]
    # Blood tracks converge on the two actual glass fractures and descend across the bezel.
    stain=Image.new('L',(1024,512))
    d=ImageDraw.Draw(stain)
    for a,b,rad in [(808,265,47),(181,90,34),(343,466,41),(98,401,20),(977,131,15)]:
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
    contour=np.asarray(stain.filter(ImageFilter.MinFilter(5)))/255.
    rgb=mix(rgb,np.array([106,5,12])+grain[:,:,None]*2+18*(bleed-contour)[...,None],bleed)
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
        # Small offshoots disappear into a pale capillary bed.
        capillary=Image.new('L',size)
        pen=ImageDraw.Draw(capillary)
        for j in range(22):
            vein(np.array([rng.uniform(0,256),rng.uniform(0,128)]),rng.uniform(0,6.28),1,8)
        cap=np.asarray(capillary,dtype=float)/255.
        vessel=np.asarray(ink.filter(ImageFilter.GaussianBlur(.43)),dtype=float)/255.
        spread=np.asarray(ink.filter(ImageFilter.GaussianBlur(3)),dtype=float)/255.
        data=mix(data,(68,26,50),.42*(bruise-.24))
        data=mix(data,(119,12,24),np.maximum(0,m-.57)*.67)
        data=mix(data,(57,16,31),.62*vessel+.58*spread+.23*cap)
        if tile in (SKIN,FAT):
            pool=np.maximum(0,fuzz(10,7)*.56+bruise*.37-.49)
            data=mix(data,(91,39,61),pool*.64)
            data+=fuzz(46,24)[...,None]*[6.,4.,3.]
            data=mix(data,(240,179,139),.17*np.maximum(0,1.5-m)*np.maximum(0,grain-.69))
        if tile==SCAB:
            data=mix(data,(26,4,14),.69-.19*stria)
        data+=m[:,:,None]*14+grain[:,:,None]*5.6
        if tile in (MUSCLE,MARROW):
            data+=stria[:,:,None]*[17,13,9]+fuzz(77,3)[:,:,None]*7
            data=mix(data,(61,8,18),np.maximum(0,-.55-stria)*.69)
        if tile==GUM:
            data+=fuzz(24,3)[:,:,None]*12+np.cos(x/4.+m)[...,None]*[10,4,3]
            data=mix(data,(83,9,28),.33*(1-np.sin(y*np.pi/128))+spread*.61)
        data=mix(data,(51,4,8),np.clip(bruise+m*.53-1.16,0,1)*.71)
    elif tile in (TOOTH,CLAW):
        crust=fuzz(46,5)
        data+=m[:,:,None]*12+crust[:,:,None]*6+grain[:,:,None]*3
        data=mix(data,(95,49,15),.7-y/95+m*.31)
        data=mix(data,(97,14,11),1.47-y/27+crust*.32)
        data=mix(data,(63,32,16),(m+.38*crust-1.22)*1.48)
        # Smoky gum line, warm dentin and translucent ridges toward the edge.
        data=mix(data,(136,89,46),(y-111)/25+.19*crust)
        ridge=np.sin(.82*x+.09*y+2*m)
        data+=np.clip(y/52,0,1)[...,None]*(ridge+crust*.6)[...,None]*[7,7,6]
        data=mix(data,(242,228,185),np.exp(-((y-89+5*crust)/26)**2)*.29)
        if tile==CLAW:data=mix(data,(95,32,23),np.exp(-((y-30+m*5)/16)**2)*.33)
    elif tile in (WIRE,CORD,PLUG):
        data+=grain[:,:,None]*1.5
        # Moulded rubber with a subdued longitudinal seam and ribbed strain relief.
        rib=(y%9)
        if tile==PLUG:
            data+=m[...,None]*17+np.cos(y[...,None]*.72)*12
            data=mix(data,(45,63,52),np.maximum(0,m+.43*bruise-.81)*.75)
            data+=np.exp(-((y-72)/5)**2)[...,None]*[52,48,31]
        else:
            data*=np.where(rib[...,None]<2,.69,1.0)
            data+=np.exp(-((x-71)/6)**2)[...,None]*[4,6,7]+(rib==2)[...,None]*[4,5,5]
    elif tile in (RUST,CASE,GRATE):
        data+=m[:,:,None]*14+grain[:,:,None]*5
        data=mix(data,(65,30,15),(bruise-.7))
        if tile==GRATE:
            grille=((x%17)<9)&(y>13)&(y<114)
            data[grille]=[6,5,5]
    else:
        data+=m[:,:,None]*9+grain[:,:,None]*2.25
    # Match both sides of the cylindrical UV seam, then dilate the borders.
    for i in range(8):
        u,v=9+i,246-i
        blend=.5*(1-i/8.)**2
        delta=(data[:,v]-data[:,u])*blend
        data[:,u]+=delta
        data[:,v]-=delta
    data[:,:9]=data[:,9:10]
    data[:,247:]=data[:,246:247]
    data[:4]=data[4]
    data[-4:]=data[-5]
    return byte(data)

def finish_map():
    # glTF uses the green channel for roughness and blue for metalness.
    image=Image.new('RGB',(256,256),(255,37,0))
    rough=(151,141,98,77,91,81,109,132,172,152,96,175,53,47,168,191)
    for k,value in enumerate(rough):
        x,y=64*(k%4),128+32*(k//4)
        image.paste((255,value,{PLUG:192,RUST:86,CASE:52,GRATE:97}.get(k,0)),(x,y,x+64,y+32))
    return image

def atlas(skin):
    diffuse,emit=Image.new('RGB',(1024,1024)),Image.new('RGB',(1024,1024))
    a,b=glass()
    diffuse.paste(a,(0,0))
    emit.paste(b,(0,0))
    for k in range(16):
        diffuse.paste(tissue(k,skin),((k%4)*256,512+(k//4)*128))
    return diffuse,emit.resize((512,512),Image.Resampling.BILINEAR)
