"""Skin pigments, oscillator traces, ventral granules, reflections and synthesized frog calls."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
ROOT='models/players/flyback/'
SKINS={'default':(48,122,82),'red':(151,53,46),'blue':(41,97,155)}

def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))

def hide(p,skin,u,v,field,limb=False):
    """Dark broken reticulation, little gold islands and a pale dorsolateral fold.
    Sample the broad forms in chart space so they follow the animal around bends."""
    ink=np.array(SKINS[skin])*.24+[4,10,16]
    gold=np.array({'default':[202,213,111],'red':[249,178,98],'blue':[152,222,201]}[skin])
    if limb:
        # Taper the distortion at the UV seam so the stripe wraps cleanly.
        field=field*np.clip(np.minimum(u,1-u)*12,0,1)
        fade=np.clip(np.minimum(v,1-v)*6,0,1)
        tide=np.cos(5*np.pi*v+.79*np.sin(4*np.pi*u)+field*.38)
        p=mix(p,ink,np.clip((tide-.18)*.54,0,.48)*fade)
        p=mix(p,gold,np.exp(-((tide-.17)*7)**2)*.26*fade)
        # Small pigmented spots on the knuckle and the outer leg.
        spot=np.sin(22*np.pi*u+.67*field)*np.sin(13*np.pi*v+.48*field)
        return mix(p,gold,np.clip((spot-.76)*2.73,0,1)*fade*.82)
    a=np.abs(u-.5)
    fade=np.clip((v-.025)*8,0,1)*np.clip((.912-v)*13,0,1)
    # The stripe follows the break of the back, then turns towards the scopes.
    path=.215+.027*np.sin(7*v)-.19*np.maximum(0,v-.43)-.26*np.maximum(0,v-.63)
    edge=a-path-.0038*field-.004*np.cos(31*v+9*u)
    orbit=np.hypot((a-.102)/.045,(v-.788)/.072)
    mask=np.maximum(np.exp(-((edge-.008)/.047)**4),np.exp(-((orbit-.8)/.72)**4))
    p=mix(p,ink,fade*mask*.69)
    p=mix(p,gold,np.exp(-((edge+.032)/(.009+.0025*np.sin(v*26)))**2)*fade*.76)
    p=mix(p,gold,np.exp(-((edge-.04)/.006)**2)*fade*.48)
    p=mix(p,gold,np.exp(-((orbit-1.31-.06*field)/.152)**2)*.6)
    # Vary the discontinuities on either side. Cream dots sit inside the dark mask.
    rng=np.random.default_rng(6609)
    for side in (-1,1):
        for j in range(53):
            y=rng.uniform(.06,.86)
            x=.215+.027*np.sin(7*y)-.19*max(0,y-.43)-.26*max(0,y-.63)
            x+=rng.uniform(-.018,.034) if j<28 else rng.uniform(-.164,-.058)
            r=rng.uniform(.003,.011) if j<28 else rng.uniform(.008,.021)
            region=(np.abs(u-.5-side*x)<.052)&(np.abs(v-y)<.092)
            dist=np.hypot(u[region]-.5-side*x,.58*(v[region]-y))/r+.14*field[region]
            fall=fade[region]*np.clip((.79-v[region])*9,0,1) if j>=28 else fade[region]
            spot=p[region]
            spot=mix(spot,ink,np.clip((1.52-dist)*3,0,1)*fall*.69)
            spot=mix(spot,gold,np.clip((.97-dist)*3.6,0,1)*fall*(.94 if j<28 else .41))
            if j>=28:spot=mix(spot,ink,np.clip((.71-dist)*4.3,0,1)*.77*fall)
            p[region]=spot
    return p

def rear_hide(flank,skin,jade,cream):
    """Paint the rump in transverse coordinates so the grain crosses the tip."""
    from geometry import CROWN_ANGLES,RUMP_CENTER,RUMP_AXES,RUMP_START,RUMP_JOIN
    from face import PIVOT,BRIDGE,SCALE,RADII
    y,x=np.mgrid[148:253,2:134]
    u=(x-RUMP_CENTER[0])/RUMP_AXES[0]
    v=(y-RUMP_CENTER[1])/RUMP_AXES[1]
    r=np.hypot(u,v)
    rng=np.random.default_rng(3827)
    def field(a,b):
        return noise(rng,a,b,(x.shape[1],x.shape[0]))
    def sample(a,s,t):
        i,j=np.floor(s).astype(int),np.floor(t).astype(int)
        return mix(mix(a[j,i],a[j,i+1],s-i),mix(a[j+1,i],a[j+1,i+1],s-i),t-j)
    cloud=.64*field(7,5)+.38*field(17,13)+.24*field(32,24)
    pores=field(91,74)
    back=sample(jade,122+83*u,126+71*v)
    back+=(8.4*cloud+3.2*pores)[...,None]
    belly=sample(cream,127+94*u,132+72*v)
    belly+=(3.4*cloud+1.5*pores)[...,None]
    # Break up the ends of the lateral bands with progressively smaller
    # islands of the same pigment, leaving the centre softly mottled.
    gold={'default':[202,213,111],'red':[249,178,98],'blue':[152,222,201]}[skin]
    ink=np.array(SKINS[skin])*.24+[4,10,16]
    for cx,cy,size in [(-.746,-.115,.065),(-.60,-.17,.043),(-.52,-.07,.032),
                       (-.65,.03,.028),(.73,-.19,.049),(.64,-.08,.036),(.52,-.19,.022)]:
        d=np.hypot(u-cx+.18*(v-cy),.88*(v-cy))/size+.062*pores
        back=mix(back,ink,.52*np.clip((1.56-d)*1.8,0,1))
        back=mix(back,gold,.59*np.clip((1.-d)*3.1,0,1))
    back=mix(back,[211,219,187],np.clip((pores-1.87)*.32,0,.32))
    def smooth(t):
        t=np.clip(t,0.,1.)
        return t*t*(3-2*t)
    margin=.307+.092*u*u+.029*cloud+.012*pores
    patch=mix(back,belly,smooth(.5+(v-margin)/.209))
    # Continue the longitudinal chart in an annulus along the join, including
    # a small gutter for bilinear filtering. Never sample it at the pole.
    angle=np.arctan2(abs(u),v)
    side=np.interp(angle,np.r_[0.,CROWN_ANGLES+np.pi/2],np.r_[0.,.5-.22*RADII])
    around=np.where(u>=0,side,1.-side)
    at_join=(RUMP_JOIN-RUMP_START)*.57/(PIVOT[0]+BRIDGE*SCALE-RUMP_START)
    # Match the two texel footprints where small yellow spots cross the seam.
    # Outside this thin band the original flank pigment stays untouched.
    j=round(11.02+232.96*at_join)
    band=flank[j-2:j+3]
    soft=(np.roll(band,2,1)+np.roll(band,-2,1)+4*np.roll(band,1,1)+
          4*np.roll(band,-1,1)+6*band)/16
    band[:]=mix(band,soft,np.array([.18,.67,1.,.67,.18])[:,None])
    depth=at_join+.24*np.clip(r-1.,-.31,.19)
    border=sample(flank,11.02+488.96*around,11.02+232.96*depth)
    keep=r<1.18
    flank[y[keep],x[keep]]=mix(patch,border,smooth((r-.69)/.29))[keep]

def marsh(skin):
    """Dorsal mottling, white flecks, cream ventral granulation and subdermal bruises."""
    jade=SKINS[skin]
    colors=[(0,0,0),jade,(212,194,156),(194,180,147),(67,109,62),(136,173,77),
            (129,159,77),(111,118,67),(216,224,184),(90,50,46),(9,12,11),(171,62,71),
            (175,167,92),(155,163,91),(208,196,179),(140,161,85)]
    canvas=Image.new('RGB',(1024,1024))
    rng=np.random.default_rng(8123)
    y,x=np.mgrid[0:256,0:256]
    def fuzz(w,h=None):return noise(rng,w,h or w,(256,256))
    for k,tint in enumerate(colors):
        p=np.ones((*x.shape,3))*tint
        broad=.83*fuzz(5)+.43*fuzz(11)+.25*fuzz(28)
        grain=fuzz(256)
        if k==0:
            p[:]=0.  # Scope layer added after the host skin.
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
            p=np.array(SKINS[skin],float)+(4.*broad+2.*grain)[:,:,None]
            p=mix(p,p+[10.,7.,6.],np.exp(-((radial-.764)/.126)**2))
            p=mix(p,(98.,49.,54.),np.clip((.81-radial)/.28,0.,1.))
            p=mix(p,(47.,20.,23.),np.clip((.65-radial)/.49,0.,1.))
        if k in (10,11):
            # A soft wet line along each lid makes the meeting edge visible.
            d=(y-11.)/233.
            u=(x-127.5)/107.
            tint=np.array(SKINS[skin],float)
            if k==11:tint=tint*.63+np.array([167.,172.,135.])*.37
            p=tint+(3.6*broad+grain*2.5)[:,:,None]
            p+=np.exp(-((d-.21)/.28)**2)[:,:,None]*[5.,5.,3.]
            p-=np.exp(-((d-.0005)/.012)**2)[:,:,None]*[50.,61.,42.]
            p+=np.exp(-((d-.027)/.014)**2)[:,:,None]*[9.,9.,6.]
            p-=np.square(u)[:,:,None]*[8.,14.,8.]
        if k==1:
            p=hide(p,skin,(x-11)/233,(y-11)/233,broad,True)
            jade=p.copy()
        if k==15:
            # Digit chart from knuckle to distal adhesive surface.
            a=(x-11.)/233
            b=(y-11.)/233
            side=np.cos(a*2*np.pi)
            pad=np.array(SKINS[skin])*.19+[159.,149.,54.]
            p=np.array(SKINS[skin],float)+(broad*7.+grain*2.6)[...,None]
            p=mix(p,p*.49+[15.,23.,19.],np.exp(-((b-.356+.013*side)/.018)**2))
            p=mix(p,p+[29,27,8],np.exp(-((b-.305)/.036)**2))
            p=mix(p,pad+(broad*8+grain*5)[...,None],np.clip((b-.467+.061*side)*5.46,0,1))
            p=mix(p,[102,76,34],np.exp(-((b-.563+.032*side)/.018)**2)*.66)
            p=mix(p,[236,224,129],np.exp(-((side+.25)/.25)**2)*np.clip((b-.51)*12,0,1)*.78)
            p=mix(p,[77,48,33],np.exp(-((side-.18)/.154)**2)*np.clip((b-.56)*10,0,1)*.79)
            p=mix(p,[180,113,57],np.clip((side-.28)*2,0,.87)*np.clip((b-.52)*8,0,1))
            p+=(np.sin(117*b+.41*broad)*np.clip(side*4-1,0,1)*np.clip((b-.6)*8,0,1)*10)[...,None]
            p=mix(p,pad*.914,np.clip((b-.91)/.09,0,1))
        if k==2:cream=p.copy()
        canvas.paste(byte(p),(256*(k%4),256*(k//4)))
    # Two tiles cover the entire midsection and face. Use the same texture
    # coordinates at the top of the back and at the rear edge of the skull.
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
    jade=hide(jade,skin,u,v,variation)
    cream=np.concatenate([cream,cream[:,::-1]],axis=1)
    ripple=np.concatenate([broad,broad[:,::-1]],axis=1)
    margin=.16+.104*np.clip(v/.57,0,1)**2+.009*np.sin(15*v)+.004*ripple
    # Let the dorsal green wrap around the roots of the front arms.
    shoulder=np.exp(-((v-.579)/.154)**2)*np.clip((.28-np.minimum(u,1.-u))/.048,0.,1.)
    margin-=.134*shoulder
    mantle_mask=np.clip((np.minimum(u,1.-u)-margin)/(.041+.052*shoulder)+.5,0.,1.)
    p=mix(cream,jade,mantle_mask*mantle_mask*(3.-2.*mantle_mask))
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
    p=mix(p,np.array(jade.mean(axis=(0,1))),np.clip((.055-v)*22.,0,1))
    # Bruised subcutaneous tissue around the spinal graft and each damaged eardrum.
    d=np.hypot((abs(u-.5)-.113)/.068,(v-.219)/.172)
    bruises=np.maximum(np.exp(-d*d), .9*np.exp(-.26*r*r))
    p=mix(p,[101.,33.,45.],bruises*np.clip(.61+.4*variation,0,1))
    p=mix(p,[137.,11.,24.],bruises*np.clip(.47*variation-.33,0,1))
    rear_hide(p,skin,unspotted,cream)
    canvas.paste(byte(p),(512,256))
    # The outer circle shares its edge color with the last band of the trunk.
    y,x=np.mgrid[0:256,0:256]
    sx,sy=(x-127.5)/(.91*256),(y-127.5)/(.91*256)
    phi=np.mod(np.arctan2(sx,sy)/(2*np.pi),1.)
    r=np.hypot(sx,sy)
    # Continue both axes of the flank texture into the throat so the
    # flecks around the shoulder do not stretch into radial streaks.
    depth=np.rint(144.29-215.*np.maximum(0.,.47-r)).astype(int)
    edge=p[depth,np.rint(11.02+phi*488.96).astype(int)]
    throat=np.asarray(canvas.crop((512,768,768,1024)),dtype=float)
    throat=throat*.35+cream[:,:256]*.37+np.array([222.,211.,195.])*.28
    # Tissue stretches across the call sac. Fine bifurcating vessels
    # show through the thin centre. Leave the boundary untouched.
    membrane=Image.new('L',(256,256))
    pen=ImageDraw.Draw(membrane)
    rng2=np.random.default_rng(602)
    for j in range(16):
        a=j*.393+rng2.uniform(-.14,.14)
        x0,y0=127.5+np.cos(a)*96,127.5+np.sin(a)*96
        for h in range(rng2.integers(7,16)):
            a+=rng2.uniform(-.39,.39)
            x1,y1=x0-5*np.cos(a),y0-5*np.sin(a)
            pen.line((x0,y0,x1,y1),fill=178-h*8,width=2 if h<4 else 1)
            if h in (3,7):
                b=a+.78*(-1)**j
                pen.line((x0,y0,x0-14*np.cos(b),y0-14*np.sin(b)),fill=90)
            x0,y0=x1,y1
    veins=np.asarray(membrane.filter(ImageFilter.GaussianBlur(1.13)))/255.
    throat=mix(throat,[193,102,63],.44*np.exp(-((r-.19)/.17)**2))
    throat=mix(throat,[117,34,55],veins*1.25)
    pleat=np.cos(2*np.pi*(phi*18+1.3*r)+.29*fuzz(8))
    throat+=((pleat*9-5)*np.exp(-((r-.31)/.13)**2))[:,:,None]
    blend=np.clip((r-.312)/.158,0.,1.)
    canvas.paste(byte(mix(throat,edge,blend*blend*(3.-2.*blend))),(512,768))
    # The right forearm and left thigh share the untorn skin along all
    # UV borders. Underneath the lifted patch the muscle runs lengthwise.
    p=np.asarray(canvas.crop((256,0,512,256)),float)
    wrinkle=fuzz(11,13)
    grain=fuzz(43,36)
    noisy=fuzz(93,76)
    fields=[]
    for cx,cy,wx,wy in [(116,63,24,37),(145,84,15,21),(90,57,10,21),
                          (72,174,16,31),(56,184,6,14),(197,153,7,38),(168,70,5,10)]:
        fields.append(np.hypot((x-cx-.29*(y-cy)+2.1*wrinkle)/wx,(y-cy)/wy))
    r=np.min(fields,axis=0)+.076*wrinkle+.082*grain+.029*noisy
    flesh=np.asarray(tissue(MUSCLE,skin).resize((256,256),Image.Resampling.BICUBIC),float)
    border=np.clip((np.minimum(np.minimum(x,255-x),np.minimum(y,255-y))-16)/17,0,1)
    bruising=np.clip((2.33-r)*.59,0.,1.)*border
    p=mix(p,[79,31,40],bruising)
    p=mix(p,[141.,21.,24.],border*np.clip(1.22-r+grain*.4,0.,1.))
    p=mix(p,flesh,np.clip(9*(.98-r),0,1)*border)
    p-=np.exp(-((r-.97)/.077)**2)[:,:,None]*[49,31,27]
    p+=np.exp(-((r-1.107)/.082)**2)[:,:,None]*[43,27,12]
    for _ in range(129):
        cx,cy=rng.uniform(28,226,2)
        size=rng.uniform(.39,2.81)
        blood=np.clip(size-np.hypot((x-cx)*.81,(y-cy)*.61)+grain*.27,0,1)
        p=mix(p,[107,10,17],blood*bruising)
    canvas.paste(byte(p),(512,0))
    return canvas

# Cathode's monitor face and organic material charts, reprojected onto the jaw.
SKIN,FAT,MUSCLE,MEAT,TOOTH,CLAW,MARROW,SCAB,RUBBER,CORD,PLUG,RUST,BLOOD,SALIVA,CASE,GRATE=range(16)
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
    base=sky[:,:,None]*np.array([11,39,33])+grain[:,:,None]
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
                d.line((a,b,nx,ny),255,width=max(2,7-j//2))
                if rng.random()<.41:
                    fork=angle+rng.choice([-1,1])*rng.uniform(.48,1.34)
                    d.line((a,b,a+49*np.cos(fork),b+39*np.sin(fork)),210,width=3)
                a,b=nx,ny
    fracture(802,258,11,16)
    fracture(190,92,7,9)
    fracture(343,465,5,6)
    for i in range(70):
        a,b=rng.normal((805,262),(41,27))
        d.line((a,b,a+rng.uniform(-18,21),b+rng.uniform(-6,9)),205,width=2)
    broken=np.asarray(cracks,dtype=float)/255
    # Catch a glint on the chipped glass even after reducing the frame.
    rgb+=np.roll(broken,5,axis=0)[:,:,None]*[146,174,176]
    rgb=mix(rgb,(3,4,5),broken)
    glow*=(1-broken)[:,:,None]
    rgb+=np.exp(-((y-97+.17*x)/47)**2)[:,:,None]*[12,30,36]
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
    if tile in (SKIN,FAT,MUSCLE,MEAT,MARROW,SCAB):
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
        if tile==MEAT: data+=fuzz(24,3)[:,:,None]*10
        data=mix(data,(51,4,8),np.clip(bruise+m*.53-1.16,0,1)*.71)
    elif tile in (TOOTH,CLAW):
        crust=fuzz(46,5)
        data+=m[:,:,None]*12+crust[:,:,None]*6+grain[:,:,None]*3
        data=mix(data,(95,49,15),.7-y/95+m*.31)
        data=mix(data,(97,14,11),1.47-y/27+crust*.32)
        data=mix(data,(46,25,12),(m+.33*crust-1.13)*1.95)
        data=mix(data,(120,79,36),(y-108)/22+.25*crust)
    elif tile in (RUBBER,CORD,PLUG):
        data+=grain[:,:,None]*2
        data*=np.where(y[:,:,None]%12<2,.65,1.0)
        if tile==PLUG:
            edge=np.exp(-((y-40)/5.)**2)+np.exp(-((y-94)/4.)**2)
            data+=m[:,:,None]*16+np.cos(y[:,:,None]*.72)*10
            data=mix(data,[52,90,76],np.clip((bruise-.56)*1.1,0,1)*.82)
            data+=(edge*46+np.sin(1.4*x)*9)[...,None]
        if tile==RUBBER:
            # Cloth print and amber tracer on the cable jacket.
            a=(x-11.)/233.
            b=(y-5.5)/117.
            rib=np.cos(2*np.pi*(b*19+np.sin(2*np.pi*a)*.105))
            data+=(rib*3+np.cos(2*np.pi*a*4)*3+5)[...,None]
            band=np.exp(-((abs(b-.5)-.335)/.014)**4)
            data=mix(data,[163,97,42],.83*band)
            paint=np.cos(2*np.pi*(a*3+1.0*b))
            data=mix(data,[121,74,39],np.clip((paint-.892)*8,0,1)*.67)
    elif tile in (RUST,CASE,GRATE):
        data+=m[:,:,None]*14+grain[:,:,None]*5
        data=mix(data,(65,30,15),(bruise-.7))
        if tile==GRATE:
            grille=((x%17)<9)&(y>13)&(y<114)
            data[grille]=[6,5,5]
    else:
        data+=m[:,:,None]*9+grain[:,:,None]*2.25
    if tile in (MUSCLE,MEAT):
        # Wrap the torn jaw and lip around their lateral seam.
        z=np.clip((np.abs(x-127.5)-92)/21,0,1)
        r=((x-11+116)%233-116)+127
        data=mix(data,data[y,r],z*z*(3-2*z))
    return byte(data)


def scope(phase=0):
    """Faint concentric calibration graticule and phosphor trace on smoked glass."""
    y,x=np.mgrid[-127.5:128.,-127.5:128.]/113.
    r=np.hypot(x,y)
    q=2*np.pi*phase/16
    t=.067*np.cos(x*17.+3*q)+.34*np.sin(x*12.6+2*q)*np.exp(-((x+.025+.4*np.sin(q))*3.)**2)
    trace=np.abs(y-t)
    grid=(np.cos(10*np.pi*x)**36+np.cos(10*np.pi*y)**36)*.12
    grid+=.18*np.exp(-((r-.67)/.012)**2)+.15*np.exp(-((r-.77)/.018)**2)
    mask=np.clip((.86-r)*16.,0.,1.)
    scan=.83+.17*np.cos(y*158)
    a=mask*scan*(.16+grid+.41*np.exp(-trace*5.)+1.73*np.exp(-trace*49))
    base=[4,6,9]+a[:,:,None]*[22,61,38]
    base+=np.exp(-((r-.912)/.032)**2)[:,:,None]*[87,56,26]
    ticks=np.cos(32*np.arctan2(y,x))
    base+=np.exp(-((r-.868)/.052)**4)[...,None]*np.clip(5*ticks-2,0,1)[...,None]*[144,99,46]
    glow=a[:,:,None]*[79,182,118]
    for u,v,w in [(-.39,-.43,.079),(-.256,-.5,.026),(.38,.32,.022)]:
        base=mix(base,[225,255,249],np.clip((1.-np.hypot(x-u,y-v)/w)*7,0.,1.))
    base+=np.exp(-((x+.36)**2/.11+(y+.43)**2/.028))[:,:,None]*[29,44,54]
    return byte(base),byte(glow)

def atlas(skin):
    from geometry import IRIS,GLASS,ENAMEL,FIBRE,GUM,WIRE,BRASS
    diffuse=marsh(skin)
    emission=Image.new('RGB',diffuse.size)
    def put(tile,base,light=None):
        pt=tile%4*256,tile//4*256
        for image,dest in [(base,diffuse),(light,emission)]:
            if image is not None:
                dest.paste(image.resize((256,256),Image.Resampling.LANCZOS),pt)
    for tile,source in [(ENAMEL,TOOTH),(GUM,MEAT),(WIRE,RUBBER),(FIBRE,MUSCLE),(BRASS,PLUG)]:
        put(tile,tissue(source,skin))
    put(GLASS,*glass())
    put(IRIS,*scope())
    return diffuse,emission.resize((512,512),Image.Resampling.BILINEAR)
