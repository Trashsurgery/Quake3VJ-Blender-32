"""Skin pigments, iris fibres, ventral granules, reflections and synthesized frog calls."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageFilter
from geometry import MOSS,TOE
ROOT='models/players/moss/'
SKINS={'default':(86,151,83),'red':(177,88,54),'blue':(56,133,165)}

def spare_regions():
    # Leave the original borders of these unreferenced tiles for filtering.
    for tile in (MOSS,TOE):
        x,y=(tile%4)*256,(tile//4)*256
        yield x+16,y+16,x+240,y+240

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
    jade=SKINS[skin]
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
    canvas.paste(byte(p),(512,256))
    # The two disks meet opposite ends of the trunk.
    y,x=np.mgrid[0:256,0:256]
    sx,sy=(x-127.5)/(.91*256),(y-127.5)/(.91*256)
    phi=np.mod(np.arctan2(sx,sy)/(2*np.pi),1.)
    r=np.hypot(sx,sy)
    # The unused SPOT tile takes the rounded rear. Paint in the disk plane
    # so even the center keeps the same skin grain. Continue the flank
    # texels across the outer edge, including the cream belly boundary.
    from sculpt import REAR_V,REAR_RADIUS
    boundary=.145+.07*(sx/.4)**2+.006*ripple[:,:256]
    belly=np.clip((sy-boundary)/.042+.5,0.,1.)
    rear=mix(jade[:,:256],cream[:,:256],belly**2*(3.-2.*belly))
    depth=np.rint(11.02+256*.91*REAR_V+166.*(r-REAR_RADIUS)).astype(int)
    edge=p[depth.clip(0,255),np.rint(11.02+phi*488.96).astype(int)]
    blend=np.clip((r-REAR_RADIUS+.103)/.103,0.,1.)
    canvas.paste(byte(mix(rear,edge,blend**2*(3.-2.*blend))),(0,512))
    # Continue both axes of the flank texture into the throat so the
    # flecks around the shoulder do not stretch into radial streaks.
    depth=np.rint(144.29-215.*np.maximum(0.,.47-r)).astype(int)
    edge=p[depth,np.rint(11.02+phi*488.96).astype(int)]
    throat=np.asarray(canvas.crop((512,768,768,1024)),dtype=float)
    throat=throat*.35+cream[:,:256]*.37+np.array([222.,211.,195.])*.28
    blend=np.clip((r-.312)/.158,0.,1.)
    canvas.paste(byte(mix(throat,edge,blend*blend*(3.-2.*blend))),(512,768))
    # Do not store random fine grain behind unused atlas tiles. Keep each
    # 16-pixel block's mean color so the distant mipmaps remain stable.
    for box in spare_regions():
        region=canvas.crop(box)
        mean=region.resize((14,14),Image.Resampling.BOX)
        canvas.paste(mean.resize(region.size,Image.Resampling.NEAREST),box)
    return canvas

def atlas(skin):
    diffuse=marsh(skin)
    # Low-level catchlight only, the rest of the animal is lit by the environment.
    emission=Image.new('RGB',(1024,1024))
    reflection=diffuse.crop((0,0,256,256)).point(lambda u:max(0,(u-214)*1.35))
    emission.paste(reflection,(0,0))
    return diffuse,emission.resize((512,512),Image.Resampling.BILINEAR)
