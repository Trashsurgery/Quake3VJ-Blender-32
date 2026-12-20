"""Local colour, gloss and light for the two eyes and the coat."""
from geometry import *
from PIL import Image,ImageDraw
from functools import lru_cache

def shade(image,other,alpha):
    return image+(np.asarray(other)-image)*np.clip(alpha[...,None],0,1)

@lru_cache(None)
def pelt(tile):
    """Bake layered hairs in the tangent coordinates of the UV panels."""
    rng=np.random.default_rng(4143+tile)
    res=512
    y,x=np.mgrid[:res,:res]/res
    pal={
        MANE:[(33,20,16),(52,31,22),(63,39,26),(75,48,33),(88,58,37)],
        COAT:[(51,30,23),(81,46,28),(139,82,44),(179,118,67),(160,101,57)],
        FAWN:[(73,42,28),(109,65,39),(155,96,56),(194,143,90),(224,189,139)]
    }
    gradient=np.stack([np.interp(y,np.linspace(0,1,5),channel)
                       for channel in np.array(pal[tile]).T],-1)
    def tint(shade,value):
        return tuple(np.clip(shade+np.asarray([1.,.88,.71])*value,4,255).astype(int))
    # Large tonal patches break up both the underfur and the guard hairs.
    def noise(w,h):
        a=rng.normal(size=(h,w)).astype('float32')
        return np.asarray(Image.fromarray(a).resize((res,res),Image.Resampling.BICUBIC))
    fur=gradient+(noise(19,6)*9+noise(73,21)*7+noise(5,4)*6)[...,None]
    im=Image.fromarray(np.clip(fur,0,255).astype('uint8'))
    d=ImageDraw.Draw(im,'RGBA')
    for count,spread,width,alpha in [(1780,1.,4,115),(5200,.81,2,157),(5300,.68,1,197)]:
        values=rng.uniform(size=(count,7))
        for u,v,scale,skew,tilt,tone,sheen in values:
            a=u*res
            b=v*(res+89)
            root=fur[min(res-1,int(b)),int(a)]
            slope=.093*sin(u*20+v*8)+.105*cos(u*51+v*4)+.24*(skew-.5)
            length=(36+68*scale)*spread*(1.32 if tile==MANE else .8)
            change=length*slope
            bend=(tilt-.5)*length*.15
            value=(tone-.51)*73+(42 if sheen>.91 else 0)
            c=(a,b)
            m=(a+.63*change+bend,b-.66*length)
            e=(a+change,b-length)
            d.line((c,m),tint(root,value-17)+(alpha,),width)
            d.line((m,e),tint(root,value+23)+(alpha,),max(1,width-1))
    return im.resize((256,256),Image.Resampling.LANCZOS)

@lru_cache(None)
def wisps():
    rng=np.random.default_rng(552)
    im=Image.new('RGBA',(512,512))
    d=ImageDraw.Draw(im)
    # Four individual swatches. The opaque core holds at the smaller LODs.
    for q,col in enumerate([(60,37,26),(151,92,51),(185,123,73),(105,64,40)]):
        ox=256*(q%2)
        oy=256*(q//2)
        d.rectangle((ox,oy,ox+255,oy+255),(*col,0))
        for j in range(38):
            u=rng.uniform(-1,1)
            x=ox+128+99*u
            length=rng.uniform(125,249)*(1-.39*u*u)
            shift=-18*u+rng.uniform(-18,18)
            w=rng.uniform(2.18,7.43)
            tint=rng.uniform(-35,41)
            c=np.clip(np.array(col)+tint*np.array([1.,.79,.59]),6,250).astype(int)
            d.polygon([(x-w,oy+3),(x+w,oy+3),(x+w*.52+shift*.55,oy+length*.64),
                       (x+shift,oy+length),(x-w*.44+shift*.53,oy+length*.62)],(*c,255))
    return im.resize((256,256),Image.Resampling.LANCZOS)

def glass_eye(tile):
    y,x=(np.mgrid[:256,:256]-127.5)/118.
    u=(x-.071)*1.39
    v=y*.91+.13*x-.035
    r=np.hypot(u,v)
    a=np.arctan2(v,u)
    if tile==IRIS:
        # Cool desaturated pigment under a cloudy, wet cornea. No light map.
        thread=7*np.sin(76*a+np.sin(8*r)*2)+4*np.cos(131*a+7*r)+5*np.cos(38*a+12*r)
        haze=5*np.sin(13*v+4*u)+6*np.cos(11*u-5*v)+2*np.cos(23*v-16*u)
        value=185+thread+haze+v*18+20*np.exp(-((r-.52)/.24)**2)
        col=value[...,None]*[.934,.991,1.01]
        pup=(abs(u/.69)**2.7+abs(v/.265)**2.15)**.5
        col=shade(col,(107,129,141),np.exp(-pup*pup)*.65)
        col=shade(col,(105,124,128),(r-.68)*3.1)
        col=shade(col,(43,48,51),(r-.94)*3.2)
        col=shade(col,(38,39,37),(np.hypot(x,y)-.82)*5.9)
        col=shade(col,(231,239,239),np.exp(-((y+.44+.15*x)/.16)**2)*.32)
    else:
        r=np.hypot(x,y)
        a=np.arctan2(y,x)
        value=9+9*np.cos(8*a+3*r)+26*np.exp(-((r-.67)/.16)**2)
        col=value[...,None]*[.26,.49,.79]+[2,10,18]
        col=shade(col,(4,8,17),(.63-r)*17)
        col=shade(col,(55,86,123),np.exp(-((r-.81)/.04)**2))
        col=shade(col,(84,118,164),np.exp(-((y+.44+.3*x)/.16)**2)*.76)
    gleam=np.exp(-((x-.27)/.116)**2-((y+.33)/.091)**2)
    gleam+=.68*np.exp(-((x-.48)/.047)**2-((y+.194)/.052)**2)
    return shade(col,(248,254,255),gleam*1.54),None

@lru_cache(None)
def face_hair():
    # Angular coordinate from forehead to jaw, longitudinal coordinate from
    # poll to nose. The final strip of the swatch lines both pinnae.
    rng=np.random.default_rng(721)
    n=512
    y,x=np.mgrid[:n,:n]/n
    t=(x-.026)/(.948*.73)
    u=(y-.026)/.948
    def mark(a,b,w,h):return np.exp(-((t-a)/w)**2-((u-b)/h)**2)
    value=68+54*mark(.59,.39,.36,.42)+32*mark(.36,.79,.24,.26)
    value+=64*mark(.35,.39,.109,.17)+43*mark(.57,.36,.088,.125)
    value-=51*mark(.43,.49,.1,.14)+32*mark(.1,.48,.19,.32)+17*mark(.8,.25,.27,.22)
    value+=77*mark(.79,.82,.19,.18)+96*mark(.93,.76,.13,.21)
    value-=30*mark(.5,.2,.24,.124)
    value+=rng.normal(size=x.shape)*5
    col=value[...,None]*[1.,.705,.474]+[0.,1.,3.]
    col=shade(col,[198,172,133],mark(.38,.38,.09,.13)*.69)
    col=shade(col,[222,193,157],mark(.969,.772,.071,.13)*.64)
    ear=85+113*np.sin(np.clip((x-.737)/.2,0,1)*pi)**.6+38*u
    col=shade(col,ear[...,None]*[1.,.838,.631],(t-1.006)*40)
    # Irregular transition from short muzzle fur into the bare nose pad.
    margin=.883+.035*np.cos(7*t)+.057*t+.034*np.sin(11*t)+.007*rng.normal(size=t.shape)
    col=shade(col,[46,38,30],np.minimum((u-margin+.011)*37,(1-t)*24))
    im=Image.fromarray(np.clip(col,0,255).astype('uint8'))
    pen=ImageDraw.Draw(im,'RGBA')
    for i in range(33000):
        a,b=rng.integers(n,size=2)
        value=rng.normal(0,31)
        d=rng.uniform(9,29)
        skew=.62*sin(b*.012)*sin(4.5*a/n)+rng.normal(0,.184)
        if a>.74*n:skew=rng.normal(0,.16)
        rgb=tuple(np.clip(col[b,a]+value*np.array([1,.92,.8]),3,255).astype(int))
        pen.line((a,b,a+skew*d,b-d),rgb+(177,),2 if i<11300 else 1)
    return im.resize((256,256),Image.Resampling.LANCZOS)
