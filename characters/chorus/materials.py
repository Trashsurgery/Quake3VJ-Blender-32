"""Skin pigments, iris fibres, ventral granules, reflections and synthesized frog calls."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageFilter
ROOT='models/players/chorus/'
TINTS=[(88,168,103),(51,150,134),(136,175,75)]
SKINS={'default':(40,58,58),'red':(142,38,32),'blue':(33,65,131)}

def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))

def marsh(skin):
    """Dorsal mottling, white flecks, cream ventral granulation and glassy eyes."""
    singer=skin
    jade=TINTS[skin]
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
            p[:]=[175,130,83]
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
            p=np.array(TINTS[skin],float)+(4.*broad+2.*grain)[:,:,None]
            p=mix(p,p+[10.,7.,6.],np.exp(-((radial-.764)/.126)**2))
            p=mix(p,(98.,49.,54.),np.clip((.81-radial)/.28,0.,1.))
            p=mix(p,(47.,20.,23.),np.clip((.65-radial)/.49,0.,1.))
        if k in (10,11):
            # A soft wet line along each lid makes the meeting edge visible.
            d=(y-11.)/233.
            u=(x-127.5)/107.
            tint=np.array(TINTS[skin],float)
            if k==11:tint=tint*.63+np.array([167.,172.,135.])*.37
            p=tint+(3.6*broad+grain*2.5)[:,:,None]
            p+=np.exp(-((d-.21)/.28)**2)[:,:,None]*[5.,5.,3.]
            p-=np.exp(-((d-.0005)/.012)**2)[:,:,None]*[50.,61.,42.]
            p+=np.exp(-((d-.027)/.014)**2)[:,:,None]*[9.,9.,6.]
            p-=np.square(u)[:,:,None]*[8.,14.,8.]
        if k==0:
            # Copper rings and a limbal shadow below the raised eyelid.
            p+=np.exp(-((r-.717)/.091)**2)[:,:,None]*[16,4,-9]
            p-=np.clip(-b-.21,0,.62)[:,:,None]*[35,27,16]
            p+=np.exp(-((a+.31)**2+(b+.29)**2)/.005)[:,:,None]*[37,39,34]
        if k==2:
            d=(y-11.)/233.
            # The roll above the vocal sac and the lip catch different light.
            p+=np.array([8,5,1])
            p+=np.exp(-((d-.92)/.081)**2)[:,:,None]*[15,12,9]
            p-=np.exp(-((d-.45)/.072)**2)[:,:,None]*[13,15,17]
            p-=np.clip((.33-d)*2.4,0,1)[:,:,None]*[13,19,23]
            p+=np.cos(x*.73+broad*.63)[:,:,None]*np.exp(-((d-.17)/.2)**2)[:,:,None]*4
        if k==9:
            u,v=(x-128)/233.,(y-11)/233.
            p=[41,13,24]+(3*broad+1.5*grain)[:,:,None]
            # Rounded tongue with a narrow medial groove and damp lower lip.
            curve=.46-.96*(u/.23)**2-.058*np.exp(-(u/.019)**2)
            tongue=np.clip((curve-v)*19+.5,0,1)
            flesh=[233,93,98]+(6*broad+4*grain-74*v+10*np.sin(17*v))[:,:,None]
            p=mix(p,flesh,tongue)
            p+=np.exp(-((curve-v-.05)/.032)**2-((u+.055)/.074)**2)[:,:,None]*[42,40,36]
            p+=np.exp(-((v-.12)/.087)**2)[:,:,None]*[40,14,5]
            p-=np.clip((v-.61)*2.,0,1)[:,:,None]*[17,8,9]
        if k==13:
            # The unused web tile carries an unwrapped brass pipe wall. A
            # rubbed axial highlight, scribed collar and dark rolled bore.
            u,v=(x-11)/233.,(y-11)/233.
            roll=np.cos(np.pi*4*u+.26*skin)
            glint=np.clip(roll,0,1)**6
            p=[211.,139.,60.]+roll[:,:,None]*[15,17,12]+glint[:,:,None]*[26,41,38]
            p+=np.expand_dims(fuzz(184,9)*4+grain*3+6*broad,2)
            etch=np.abs(v-.51+.019*np.cos(16*np.pi*u))
            p-=np.exp(-((etch-.019)/.005)**2)[:,:,None]*[59,47,27]
            patina=np.clip(1.-v*5.,0,1)+np.exp(-((v-.655)/.042)**2)
            p=mix(p,[49,90,75],np.clip(broad+.7*fuzz(41,19)-.59,0,1)*.64*patina)
            p+=np.exp(-((v-.886)/.024)**2)[:,:,None]*[37,42,30]
            p*=np.clip(1.-(v-.931)*11,.19,1.)[:,:,None]
        if k==12:
            p+=np.array([31.,17.,7.])+(np.sin(y*.09)+broad)[:,:,None]*4.
        if k==1:jade=p.copy()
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
    cream=np.concatenate([cream,cream[:,::-1]],axis=1)
    ripple=np.concatenate([broad,broad[:,::-1]],axis=1)
    margin=.16+.104*np.clip(v/.57,0,1)**2+.009*np.sin(15*v)+.004*ripple
    # Let the dorsal green wrap around the roots of the front arms.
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
    p=mix(p,np.array(jade.mean(axis=(0,1))),np.clip((.055-v)*22.,0,1))
    # A few irregular, pale speckles along the cheek ridges, different on each singer.
    flecks=np.random.default_rng(9807+singer)
    for side in (-1,1):
        for _ in range(18):
            xx=255.5+side*flecks.uniform(46,89)
            yy=215-.56*(abs(xx-255.5)-48)+flecks.normal()*6
            blob=flecks.uniform(1.06,2.26)-np.hypot((x-xx)*.93,y-yy)
            p=mix(p,[239,236,181],np.clip(blob+.62,0,1)*.74)
    p+=np.exp(-((r-1.15)/.187)**2)[:,:,None]*[15,15,7]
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
    blend=np.clip((r-.312)/.158,0.,1.)
    canvas.paste(byte(mix(throat,edge,blend*blend*(3.-2.*blend))),(512,768))
    return canvas



def leather(skin):
    """Four by four samples of the coat full grain, rubbed edges and hardware."""
    rng=np.random.default_rng(311)
    hide=np.array(SKINS[skin],float)
    brim=np.array([41,35,43])
    gold=[229,163,75]
    ribbon=[179,42,31] if skin=='default' else hide*.66
    samples=[hide,hide*1.34+[13,7,3],hide*.42,gold,hide*1.09+[7,3,0],brim,
             [36,26,25],ribbon,[31,21,21],[193,144,87],[93,53,31],gold,hide,brim,hide, [229,157,65]]
    y,x=np.mgrid[:256,:256]
    def fuzz(w,h=None):return noise(rng,w,h or w,(256,256))
    dst=Image.new('RGB',(1024,1024))
    for j,color in enumerate(samples):
        p=np.zeros((256,256,3),float)+color
        drift=.62*fuzz(6)+.39*fuzz(14)+.29*fuzz(21)+.26*fuzz(45)
        grit=fuzz(256)
        if j==12:
            grain=x+11*fuzz(5)+4*fuzz(17)+1.23*grit
            incision=np.sin(grain*.38)+.83*np.sin(grain*.64)+.51*fuzz(79,4)+.51*grit
            p=[120.,62.,31.]+incision[:,:,None]*[18.,14.,7.]+drift[:,:,None]*[9,7,4]
            p+=np.sin(grain*.093)[:,:,None]*[13,10,4]
        elif j==2:
            p=[237.,220.,177.]+(5*drift+3*grit+3*fuzz(90,7))[:,:,None]
            p-=np.clip((abs(x-128)-88)/31.,0,1)[:,:,None]*[12,17,24]
        elif j==11:
            dist=np.hypot(x-128,y-128)
            p=[46.,36.,30.]+(12*np.sin(.58*dist)+4*grit+8*drift)[:,:,None]
        elif j==13:
            p=[255.,161.,37.]+(14*grit)[:,:,None]
        elif j==14:
            p=[19.,43.,51.]+(13*drift+5*grit)[:,:,None]
        elif j==15:
            p=[81.,85.,86.]+(11*drift+6*grit+11*fuzz(15,136))[:,:,None]
        elif j in (3,10):
            vein=drift+fuzz(16,132)*.42
            p+=(vein*12+grit*9+np.sin(y*.096)*5)[:,:,None]
            if j==3:
                p+=np.sin(x*.104+.09*drift)[:,:,None]*[14,12,6]
                p+=np.exp(-((x-173.)/12)**2)[:,:,None]*[22,31,27]
            p=mix(p,[69,86,68],np.clip(vein+grit*.3-1.,0.,1.)*.68)
        elif j in (5,6,7):
            nap=fuzz(187,97)+.21*fuzz(34)
            p+=(drift*3.7+nap*4.1+grit*3.5)[:,:,None]
            if j==7:p+=np.sin(x*.8)[:,:,None]*10
        elif j==9:
            p+=(grit*11+drift*8)[:,:,None]
        else:
            veins=fuzz(89,77)+.57*fuzz(113)
            grain=np.clip((np.abs(veins)-.46)*1.35,-1,1)
            sheen=np.clip(fuzz(71)+drift-.62,0,1)
            p+=(drift*7.1+grain*6.1+grit*5.1+sheen*4.2)[:,:,None]
            # Fine scratches collect on the rounded edges.
            for i in range(39):
                u,v=rng.uniform(0,256,2)
                a=rng.normal()*1.3
                edge=abs((x-u)*cos(a)+(y-v)*sin(a)+.26*veins)
                dist=(x-u)**2+(y-v)**2
                score=np.exp(-dist/rng.uniform(54.,800.)-np.square(edge/.55))
                p+=score[:,:,None]*[45,33,26]
            selvedge=np.exp(-((abs(y-128)-114.)/4.5)**2)
            p+=selvedge[:,:,None]*[17,11,6]
        if j in (0,4):
            edge=np.clip((np.abs(y-128)-92)/28,0,1)**2
            p+=edge[:,:,None]*[19,14,7]+np.sin(y*.08+.4*drift)[:,:,None]*3.7
        if j==1:
            # Selvedge, saddle thread and the shadows under the stitches.
            u,v=(x-11)/233.,(y-11)/233.
            stitch=np.clip(1.16-((v*21%1-.5)/.39)**4,0,1)
            line=np.exp(-(np.cos(u*np.pi*3)/.28)**2)*stitch
            p+=line[:,:,None]*[111,78,47]
        dst.paste(byte(p),(256*(j%4),256*(j//4)))
    return dst

def atlas(skin):
    if not _frog:
        for index in range(3):
            tex=marsh(index)
            iris=tex.crop((0,0,256,256))
            emit=iris.point(lambda u:max(0,(u-222)*1.25))
            _frog.append((tex,emit))
    diffuse=Image.new('RGBA',(2048,2048))
    emission=Image.new('RGB',diffuse.size)
    for i,(a,b) in enumerate(_frog):
        origin=(1024*(i%2),1024*(i//2))
        diffuse.paste(a,origin)
        emission.paste(b,origin)
    diffuse.paste(leather(skin),(1024,1024))
    emission.paste((244,85,14),(1280,1792,1536,2048))
    return diffuse.resize((1024,1024),Image.Resampling.LANCZOS),emission.resize((512,512),Image.Resampling.BILINEAR)

from math import sin,cos
_frog=[]
