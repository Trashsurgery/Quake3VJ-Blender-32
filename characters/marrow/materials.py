"""Muscle fibers, castings and the eight-state phosphor display."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from math import sin,cos,pi
ROOT='models/players/marrow/'
SKINS={'default':(201,129,31),'red':(189,29,31),'blue':(29,88,197)}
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


# The game animates a shader even when head.md3 uses only frame zero.
# The monitor occupies two 128x128 atlas cells reserved for its fullbright pass.
SCREENS=[ROOT+f'crt{i}.tga' for i in range(8)]
def display(samples=8):
    """A scarred green tube. Video tears move under the fixed broken glass."""
    y,x=(np.mgrid[:256,:512]+.5)/4.
    rng=np.random.default_rng(6601)
    def field(w,h):return noise(rng,w,h,(512,256))
    grain=field(512,256)
    lid_noise=field(37,18)*.53+field(78,33)*.28+grain*.106
    blotches=field(19,10)*.44+field(42,28)*.29+field(105,54)*.18
    # Exposure cracks radiate from two chips. A thin reflection on the
    # upper edge follows the glass, unaffected by horizontal sync loss.
    cracks=Image.new('L',(512,256))
    pen=ImageDraw.Draw(cracks)
    def split(p,a,length,w,depth):
        step=3.4
        for j in range(round(length/step)):
            q=p+step*np.array([cos(a),sin(a)])*rng.uniform(.7,1.32)
            pen.line([tuple(p*4),tuple(q*4)],255,max(1,round(4*w)))
            if depth and rng.random()<.16:
                split(q,a+rng.choice([-1,1])*rng.uniform(.43,1),length*rng.uniform(.18,.45),w*.57,depth-1)
            p=q
            a+=rng.uniform(-.45,.45)
            w*=.94
    for cx,cy,count,r in [(103,15,12,3.8),(13,43,6,2.)]:
        c=np.array([cx,cy])
        pen.ellipse([(cx-r)*4,(cy-r)*4,(cx+r)*4,(cy+r)*4],238)
        for j in range(count):
            split(c,2*pi*j/count+rng.uniform(-.13,.13),rng.uniform(9,53),rng.uniform(.64,1.36),2)
    glass=np.asarray(cracks)/255.
    reflected=np.maximum(0,np.roll(glass,2,axis=0)-glass)
    radial=((x-64)/57.6)**4+((y-32)/27.6)**4
    edge=np.clip(1.16-.85*radial,0,1)
    chip=np.hypot(x-103,y-15)<(4.+lid_noise)
    # Tortuous limbal vessels, branching outward from both corners. These
    # travel with the distorted image under the fixed impact fractures.
    vessels=Image.new('L',(512,256))
    blood=ImageDraw.Draw(vessels)
    def artery(p,heading,count,radius,depth):
        angle=heading
        for j in range(count):
            angle=.66*angle+.34*heading+rng.uniform(-.76,.76)
            q=p+rng.uniform(.87,2.6)*np.array([cos(angle),sin(angle)])
            w=radius*(1.-j/count)**.54
            blood.line([tuple(p*4),tuple(q*4)],int(rng.uniform(187,256)),max(1,round(w*4)))
            if depth and rng.random()<.16:
                artery(q,angle+rng.choice([-1,1])*rng.uniform(.48,1.25),int(rng.integers(3,10)),w*.72,depth-1)
            p=q
    for k in (-1,1):
        for h in range(4):
            c=np.array([64+k*(45-abs(h-1.5)*3.4),33.+(h-1.5)*6.4])
            artery(c,(0 if k<0 else pi)+rng.uniform(-.47,.47),
                   int(rng.integers(14,22)),rng.uniform(1.56,2.67),2)
        for h in range(6):
            c=np.array([28+14*h,32+k*21.])
            artery(c,-pi/2*k+rng.uniform(-.56,.56),int(rng.integers(5,12)),rng.uniform(.85,1.47),1)
        for path in [[(45,0),(39,-.7),(35,2),(30,1.1),(26,3.8),(22,3),(16,6.3),(11,5.6)],
                     [(36,1.5),(33,6),(30,8),(26,8),(22,11.5)],
                     [(31,1),(28,-3),(23,-4),(19,-9),(15,-10)],
                     [(23,-4),(16,-2),(13,-3.5)]]:
            y0=32.+2*k
            for step,((x1,y1),(x2,y2)) in enumerate(zip(path,path[1:])):
                blood.line([((64+k*x1)*4,(y0+k*y1)*4),((64+k*x2)*4,(y0+k*y2)*4)],255,10-step)
    red=np.asarray(vessels)/255.
    stain=np.asarray(vessels.filter(ImageFilter.GaussianBlur(6)))/255.
    # Saccades, uneven dilation, a failed blink and a snap back to centre.
    phases=[(-2.,.1,0.,5.8),(-20.,3.2,.06,2.7),(-17.,-4.,.25,3.6),
            (19.,-2.,0.,7.7),(13.,5.,.13,3.2),(-8.,-.5,.01,9.3),
            (-1.,1.,.94,4.2),(15.,1.,.43,3.3)]
    jitterKeys=[field(1,82)*.23 for _ in range(8)]
    for index in range(samples):
        phase=index*8/samples
        frame=int(phase)
        t=phase-frame
        t=t*t*(3-2*t)
        dx,dy,blink,pupil=(1-t)*np.array(phases[frame])+t*np.array(phases[(frame+1)%8])
        jitter=(1-t)*jitterKeys[frame]+t*jitterKeys[(frame+1)%8]
        offset=(12,22,39,47,20,34,51,43)[frame]
        error=np.abs(y-offset)<1.19
        track=np.abs(y-42.4)<.76
        U=x+jitter+error*(6.5*(-1)**frame)+track*3.5
        V=y+.14*grain
        u=U-64.
        v=V-32.47+.046*u+lid_noise*.62
        t=u/51.5
        arc=np.maximum(0.,1.-np.abs(t)**1.68)**.69
        bottom=17.3*arc*(1.+t*.15)+1.14*np.sin(t*6.)+.88*lid_noise
        top=-20.81*arc*(1.-t*.17)+1.6*np.sin(t*4.8)+1.08*lid_noise
        a=top*(1.-blink)+.25*bottom*blink
        b=bottom*(1.-.75*blink)
        d=np.minimum(np.minimum(v-a,b-v),50.1-np.abs(u))
        rim=16+9*blotches+3.6*grain
        rim+=np.exp(-((d+1.)/.83)**2)*(108+42*blotches)
        rim+=np.exp(-((v-top+4.4+1.4*blotches)/1.38)**2)*48.
        rim+=np.exp(-((v-bottom-3.97-.4*lid_noise)/1.06)**2)*34.
        skin=rim[:,:,None]*[.96,.45,.28]+[4,9,8]
        # The cornea floats over a web of torn blood vessels. The matte
        # under each red strand cuts the scleral glow rather than adding to it.
        i=np.clip(np.rint(V*4-.5).astype(int),0,255)
        j=np.clip(np.rint(U*4-.5).astype(int),0,511)
        sclera=142+16*blotches-21*t*t+9*grain
        eye=sclera[:,:,None]*[.82,.97,.74]
        eye=mix(eye,[125,19,15],.51*stain[i,j]+.28*t*t+.33*np.exp(-d*d/65))
        eye=mix(eye,[103,0,4],red[i,j]*1.66)
        # A ragged iris with variable pupil, large corneal glints and
        # uneven radial striae. Its fibres stay aligned as the globe darts.
        ix=(u-dx)*(1.+abs(dx)*.009)
        iy=v-dy
        theta=np.arctan2(iy,ix)
        radius=np.hypot(ix,iy)
        r=radius+.28*np.sin(theta*7.+.1*radius)+.48*np.sin(theta*11)+.26*lid_noise
        pits=27*np.sin(theta*67+.73*r)+18*np.cos(95*theta+blotches)+11*np.sin(37*theta+.91*r)
        tissue=87.+pits+21*blotches+16*np.cos(.91*r)
        iris=tissue[:,:,None]*[.69,.89,.45]+[1.,9.,4.]
        iris+=np.exp(-((r-12.8)/1.35)**2)[:,:,None]*[46,41,5]
        iris=mix(iris,[11,20,9],(r-13.4)*.76)
        aperture=np.hypot((ix+.046*iy)*1.19,iy*.84)+.63*np.sin(theta*5.)+.34*lid_noise
        iris+=np.exp(-((aperture-pupil-1.)/.94)**2)[:,:,None]*[62,41,11]
        iris=mix(iris,[2,1,3],(pupil+.39-aperture)*3)
        eye=mix(eye,iris,(16.12-r)*1.64)
        eye*=np.clip(.58+.12*d,.44,1.)[:,:,None]*np.clip(.5+.066*(v-a),.38,1.)[:,:,None]
        glint=np.exp(-((ix+5.77)/2.34)**2-((iy+6.6)/1.64)**2)
        glint+=np.exp(-((ix+1.84)/.64)**2-((iy+6.12)/.94)**2)
        eye+=glint[:,:,None]*[216,219,201]
        source=np.where((d>0)[:,:,None],eye,skin)
        scan=np.where((y%3.)<1.06,.062,1.)
        phosphor=(source+.115*np.roll(source,-9,axis=1))*scan[:,:,None]*(1.+.068*grain)[:,:,None]
        phosphor[track]=phosphor[track]*.33+11*grain[track,None]
        phosphor[error]=phosphor[error]*.69+16+18*grain[error,None]
        colour=phosphor
        colour[:,:,0]=np.roll(colour[:,:,0],1,axis=1)
        colour[:,:,2]=np.roll(colour[:,:,2],-3,axis=1)
        colour+=np.array([4,7,7])
        colour=colour*edge[:,:,None]
        colour+=np.exp(-((y-10+.0014*(x-35)**2)/2.57)**2-.0016*(x-34)**2)[:,:,None]*[31,57,54]
        colour*=1.-glass[:,:,None]*.97
        colour+=reflected[:,:,None]*[74,134,122]
        colour=np.where(chip[:,:,None],np.maximum(1.,blotches[:,:,None]*56.),colour)
        screen=Image.new('RGBA',(512,512))
        screen.paste(byte(colour).resize((256,128),Image.Resampling.LANCZOS),(0,384))
        yield screen

def atlas(skin='default',first=None):
    rng=np.random.default_rng(809231)
    canvas=Image.new('RGBA',(1024,1024),(0,0,0,255))
    glow=Image.new('RGB',(512,512))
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
            (9,[88,47,66],.20,[49,27,46]),(10,[205,125,118],.24,[91,31,52]),
            (14,[174,24,28],1.52,[103,3,19]),(15,[40,6,19],.19,[99,23,42])]:
        fibers=(streak*14+groove*15)*grain_scale
        meat=colour+(fibers+grain*6+9*n+f(5,4)*16)[:,:,None]*[1,.78,.73]
        bruising=f(4,4)*.57+f(24,18)*.27+grain*.11
        meat=mix(meat,[62,6,28],(bruising-.39)*.94)
        if k not in [8,9,15]:meat=mix(meat,[237,181,154],(n+f(54,18)+streak-2.1)*.18)
        if k==14:
            strands=streak*.61+.42*groove
            meat=mix(meat,[249,181,139],(strands-.52)*.66)
            meat=mix(meat,[74,4,12],(-strands-.41)*.67)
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
    # Non-shader viewers still see the damaged glass and exact scanlines.
    canvas.paste((0,0,0,255),(0,768,512,1024))
    face=first if first is not None else next(display())
    glow.paste(face.crop((0,384,256,512)).convert('RGB'),(0,384))
    return canvas,glow
