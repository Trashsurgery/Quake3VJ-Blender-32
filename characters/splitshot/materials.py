"""Pigment, weave, wear, facial shading, ink and insignia on a six by six atlas."""
from io import BytesIO
from identity import PLAYER
from geometry import *
from PIL import Image,ImageDraw,ImageFilter
ROOT='models/players/'+PLAYER+'/'
SKINS={'default':(185,31,19),'red':(232,38,19),'blue':(35,103,226)}
def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))



def enamel(im):
    """Enamel over exposed metal, upright on both outward-facing mounts.

    The cap UV has +Z toward the first image row. Measure clockwise from
    twelve, so the lower blades start exactly at three and nine o'clock.
    The cap samples 112 px of radius and the far polygon retains 106 px.
    """
    y,x=np.mgrid[:256,:256].astype(float)
    x-=127.5
    y-=127.5
    r=np.hypot(x,y)
    angle=(np.arctan2(x,-y)+pi/3)%(2*pi/3)-pi/3
    # Distance from the paint line for the rim, the blades and central boss.
    blades=np.minimum(np.minimum(r-32.8,91.2-r),r*np.sin(pi/6-abs(angle)))
    rim=np.minimum(104.8-r,r-94.2)
    dist=np.maximum(np.maximum(blades,15.6-r),rim)
    rng=np.random.default_rng(124)
    grain=rng.normal(size=r.shape)
    patches=noise(rng,26,28,(256,256))
    chips=noise(rng,80,73,(256,256))+.72*patches+grain*.4
    falloff=np.clip(1-abs(dist)/11,0,1)
    worn=np.clip((chips-2.86+falloff*.97)*1.8,0,1)
    paint=np.array([246,175,34])+(grain*5+patches*6-y*.089)[...,None]*[.79,1.,.7]
    substrate=np.array([92,85,73])+(grain*17+patches*9)[...,None]
    gold=mix(paint,substrate,worn)
    gy,gx=np.gradient(np.clip(dist,-4,1))
    key=-.52*gx-.85*gy
    bevel=np.clip((dist+5)*.98,0,1)*np.clip(2-dist,0,1)
    black=np.array([11,13,14])+(grain*1.8+bevel*(34+25*key)+patches*1.8)[...,None]
    gold+=key[...,None]*42*bevel[...,None]
    im.paste(byte(mix(black,gold,np.clip(dist+.5,0,1))))


def insignia(im,trefoil):
    d=ImageDraw.Draw(im)
    if trefoil:return enamel(im)
    else:
        d.ellipse((8,8,247,247),fill=(229,203,156))
        d.pieslice((8,8,247,247),90,270,fill=(25,19,20))
        for y,col,k in [(68,(229,203,156),(20,16,19)),(187,(25,19,20),(225,206,171))]:
            d.ellipse((68,y-60,187,y+60),fill=col)
            d.ellipse((111,y-17,145,y+17),fill=k)

def ink(im,seed):
    d=ImageDraw.Draw(im,'RGBA')
    for sign in [-1,1]:
        for i in range(3):
            path=[]
            for f in np.linspace(0,1,85):
                a=sign*(1.57+f*4.95)+i*.42
                path.append((126+sign*(38+i*13)+(33+26*(1-f))*cos(a),127+82*(1-f)*sin(a)+i*13))
            for line,col in [(19,(39,24,19,206)),(11,(54,84,43,210)),(3,(212,145,48,208))]:
                d.line(path,fill=col,width=line,joint='curve')
            x,y=path[0]
            d.polygon([(x-7,y),(x+6,y+2),(x+sign*32,y-53)],fill=(48,34,24,212))
    for i in range(13):
        x=118+19*sin(i*.41)
        y=18+15*i
        d.arc((x-16,y-11,x+17,y+13),16,174,fill=(56,39,24,215),width=5)
    d.polygon([(93,41),(121,52),(172,17),(155,52),(124,68),(117,88),(79,76),(99,63)],fill=(39,48,29,226))
    d.ellipse((109,60,121,68),fill=(255,163,52,255))

def monk_complexion(x,y,base,grain):
    """Facial pigment in the same coordinates as the sculpt, seam at the nape."""
    u=((x+.5)/256-.044)/.912
    z=((y+.5)/256-.044)*9./.912
    side=(u-.5)/.119
    a=abs(side)
    def spot(c,w,h,d):
        return np.exp(-((a-c)/w)**2-((z-h)/d)**2)
    # A quiet stubble shadow follows the ramus, not the back of the head.
    face=np.array(base)+(.66*grain)[...,None]
    beard=np.clip((2.24+.43*a-z)*1.9,0,1)*np.clip((3.24-a)*3,0,1)
    face=mix(face,[88,74,75],beard*np.clip(.195+.008*grain,0,.39))
    shade=-25*spot(1.45,1.59,4.37,.58)-22*spot(.28,.68,2.98,.23)
    shade+=24*spot(2.01,.69,3.59,.31)-24*spot(2.12,.54,2.77,.48)
    shade+=18*spot(.63,.78,.87,.38)-14*spot(0,.19,.81,.23)
    shade-=26*spot(0,.95,1.47,.185)+17*spot(.06,.19,2.47,.32)
    shade+=12*spot(.26,.105,2.52,.34)+21*spot(.05,.21,3.70,.49)
    shade-=24*spot(1.29-.75*(z-2.16),.086,2.37,.52)
    shade+=11*spot(1.16-.75*(z-2.16),.093,2.36,.5)
    shade-=23*spot(1.34,.133,1.95,.18)+16*spot(.17,.09,5.56,.31)
    shade+=13*spot(1.13,1.1,5.73,.27)-15*spot(.12,2.7,6.72,.22)
    face+=shade[...,None]
    # Match the lip rows below the moustache.
    w=np.clip((1.39-a)*2.65,0,1)
    face=mix(face,[129,49,29],w*np.exp(-((z-2.059)/.132)**4)*.83)
    face=mix(face,[149,71,52],w*np.exp(-((z-1.832)/.117)**4)*.76)
    face=mix(face,[52,21,18],np.clip((1.5-a)*5,0,1)*np.exp(-((z-1.966)/.055)**2))
    face=mix(face,[67,27,20],spot(.50,.196,3.016+.12*a,.074))
    # Forehead folds and crow's feet stay on the skin as the head turns.
    for i in range(3):
        arc=5.71+.34*i+.062*side**2
        fade=np.exp(-(a/2.19)**6)
        face=mix(face,[80,32,17],.72*fade*np.exp(-((z-arc)/.048)**2))
        face+=11*(fade*np.exp(-((z-arc-.075)/.043)**2))[...,None]
    for i in range(2):
        face=mix(face,[77,35,23],.61*spot(1.94,.57,3.91-.154*i+.24*(a-1.69),.058))
    # Join the nape at identical pigment rather than the two noisy tile edges.
    return mix(face,base, np.clip((a-3.65)*3,0,1))


def gunner_complexion(u,z,base,grain):
    """Facial pigment in the same coordinates as the sculpt, seam at the nape."""
    side=(u-.5)/.119
    a=abs(side)
    def spot(c,w,h,d):
        return np.exp(-((a-c)/w)**2-((z-h)/d)**2)
    # A quiet stubble shadow follows the ramus, not the back of the head.
    face=np.array(base)+(.75*grain)[...,None]
    beard=np.clip((2.35+.325*a-z)*1.9,0,1)*np.clip((3.24-a)*3,0,1)
    face=mix(face,[88,74,75],beard*np.clip(.179+.012*grain,0,.427))
    shade=-25*spot(1.45,1.59,4.37,.58)-22*spot(.28,.68,2.98,.23)
    # Let the geometry cast the main shadow. Keep pigment close to the
    # slanted cheek edge and carry the jaw highlight out to the corner.
    ridge=3.42+.34*(a-1.65)
    shade+=25*spot(1.83,.77,ridge,.254)-9*spot(1.91,.69,ridge-.37,.215)
    shade+=13*spot(2.44,.46,1.55,.66)+9*spot(1.56,.39,2.55,.56)
    shade-=10*spot(1.87,.28,1.56,.59)+12*spot(2.2,.86,.45+.31*(a-1.58),.29)
    shade+=21*spot(.71,.84,.81,.37)-27*spot(0,.111,.72,.22)
    shade-=29*spot(0,1.03,1.446,.14)+17*spot(.06,.19,2.47,.32)
    shade+=12*spot(.26,.105,2.52,.34)+21*spot(.05,.21,3.70,.49)
    shade-=24*spot(1.29-.75*(z-2.16),.086,2.37,.52)
    shade+=16*spot(1.16-.75*(z-2.16),.099,2.36,.5)
    shade-=23*spot(1.34,.133,1.95,.18)+32*spot(.112+.28*(z-5.28),.065,5.56,.36)
    shade+=13*spot(1.13,1.1,5.73,.27)-15*spot(.12,2.7,7.16,.27)
    shade+=22*spot(.3+.37*(z-5.32),.125,5.61,.38)
    for i in range(3):
        arch=5.89+.214*i+.088*a+.018*np.sin(9*side+.3*i)
        shade-=14*spot(.75,.95,arch,.038)
        shade+=8*spot(.75,.95,arch+.067,.047)
    shade-=17*spot(1.34-.58*(z-2.2),.061,2.51,.29)*np.clip(.57-side*.53,0,1)
    face+=shade[...,None]
    # Pinched lips. The painted enamel is a narrow strip on the recessed
    # mouth row. It tapers to zero before the deep folds at both corners.
    def ramp(x):return np.clip(x+.5,0,1)
    w=ramp((1.37-a)*4.3)
    dz=z-1.965-.017*np.cos(5.75*side)
    grin=np.clip(1-((side+.21)/1.16)**2,0,1)
    edge=.069*grin+.022
    upper=np.exp(-((dz-edge-.044)/.106)**4)
    lower=np.exp(-((dz+edge+.062)/.117)**4)
    face=mix(face,np.array([139,61,44])+(grain-12*a)[...,None],upper*w*.82)
    face=mix(face,np.array([176,83,58])+(grain+44*spot(.26,.51,1.795,.058))[...,None],lower*w*.83)
    face=mix(face,[46,17,14],ramp((1.44-a)*9)*ramp((edge+.023-abs(dz))*38))
    enamel=224-32*(1-np.cos(18*side))**4/16-61*(1-grin)-38*(dz/.097)**2
    face=mix(face,np.stack([enamel+11,enamel,enamel-22],-1),
             ramp((edge-abs(dz+.007)-.017)*46)*ramp((grin-.15)*8))
    face=mix(face,[60,22,14],spot(.49,.184,3.013+.126*a,.068))
    # Low blond brows, shaded roots and a pinched inner arch.
    arch=5.127+.304*np.sin((a-.22)*1.19)
    brow=ramp((a-.235)*9)*ramp((2.52-a)*3.2)
    brow*=np.exp(-((z-arch)/(.095+.061*np.exp(-((a-.93)/.91)**2)))**4)
    face=mix(face,np.array([137,77,34])+(grain*2.57+(z-arch)*160)[...,None],brow)
    # Join the nape at identical pigment rather than the two noisy tile edges.
    return mix(face,base, np.clip((a-3.65)*3,0,1))

def atlas(skin):
    rng=np.random.default_rng(1620)
    base=(223,148,109)
    tan=(184,101,67)
    accent=SKINS[skin]
    colors=[base,(137,63,42),(165,80,56),tan,(68,25,22),(231,217,179),
            (48,39,36),(24,25,29),(73,76,82),(161,163,163),(224,160,55),(156,93,35),
            accent,(110,32,26) if skin=='default' else np.array(accent)*.58,(38,39,49),(46,44,54),
            (15,13,18),(230,175,81),(255,221,128),(14,19,31),
            (98,43,29),(39,30,30),(48,41,39),(42,37,35),accent if skin!='default' else (32,106,102),base,tan,tan,
            (86,73,63),tan,(80,50,37),(80,53,44),(85,37,29),(214,189,152),(235,58,8),(101,89,72)]
    y,x=np.mgrid[:256,:256]
    def g(w,h):return noise(rng,w,h,(256,256))
    canvas=Image.new('RGBA',(1536,1536),(40,27,23,255))
    light=Image.new('RGB',canvas.size)
    for tile,col in enumerate(colors):
        pore=g(256,256)
        cloud=g(9,13)
        grain=(3*pore+3*cloud+g(41,53)*2)
        if tile in (SKIN,FACE,ARM,CHEST,MONK,SHADOW,LIGHT,ROSE):
            grain+=g(2,6)*4+g(75,66)*2
            grain-=np.clip(1.4*cloud+pore-3.9,0,2)*16
            if tile in (CHEST,ARM):grain+=13*np.sin(y*.012-1.1)
        elif tile in (HAIR,STREAK,STRAND,BEARD):
            grain+=g(232,4)*32+g(112,7)*21+.23*(y-122)
            if tile==BEARD:grain*=.36
        elif tile in (STEEL,BRASS,GOLD,GUN):
            grain+=g(6,182)*9+g(6,11)*13+25*np.cos((x+.29*y)*.063)
            grain+=np.where(cloud+g(65,76)>2.7,47.,0.)
        elif tile==GLASS:
            grain=7*np.sin(y*.061)+19*np.exp(-((y+8*np.sin(x*.017)-168)/7)**2)
            grain+=55*np.exp(-((x-y*.64-44)/5)**2)+20*np.exp(-((x-y*.64-60)/12)**2)
        elif tile in (LEATHER,RUBBER,GRIP,TEAM,SOLE,WRAP):
            grain+=g(31,37)*5+pore*4+g(8,57)*4+np.clip(cloud+pore-3.1,0,1)*35.
        elif tile in (CLOTH,SEAM,PANTS,FOLD):
            grain+=g(11,24)*4+5*np.sin(1.72*(x+y))+4*np.cos(x*2.8)
            grain+=10*np.cos(y*.18+2*np.sin(.035*x)+cloud*.22)*np.cos(y*.051)
        im=byte(np.array(col)+grain[...,None])
        if tile==MONK:im=byte(monk_complexion(x,y,col,grain))
        if tile==ROSE:
            # Black acetate shades. Only a faint cool reflection in diffuse.
            u=(x-128)/110
            v=(y-128)/105
            sheen=18*np.exp(-((v-.53+u*.21)/.23)**2-((u+.34)/.6)**2)
            sheen+=53*np.exp(-((v-.61+u*.26)/.07)**2-((u+.37)/.27)**2)
            sheen+=13*np.exp(-((v+.72)/.36)**2)
            im=byte(np.array([9,9,13])+sheen[...,None]*[.77,.92,1.14])
        if tile==HAIR:
            # Short, dense strands. The centre-front locks fan out from the peak.
            u=(x-128)/116.7
            v=np.clip((y-11)/233.,0,1)
            strand=(x-.24*v*(x-128)+2.6*np.sin(6*u+v*1.9))*1.68
            fibers=pore*7+cloud*6+grain*.34+25*np.sin(strand)+19*np.cos(strand*.53+v)+9*np.sin(strand*1.49-.5*v)
            root=np.clip(v*2.2+.068*fibers*.25,0,1)
            gold=mix(np.array([140,76,32]),[230,167,73],root)
            glow=55*np.exp(-((v-.755)/.149)**2)
            im=byte(gold+fibers[...,None]*[.83,.94,.89]+glow[...,None]*[.61,1.,1.56])
        if tile==STREAK:
            top=cloud*9+pore*17+10*np.sin(x*.67+.23*y)
            im=byte(np.array([211,151,58])+top[...,None])
        if tile in (YIN,MARK):insignia(im,tile==MARK)
        if tile in (CHEST,ARM) :ink(im,tile)
        if tile in (STEEL,GUN,LEATHER,TEAM):
            d=ImageDraw.Draw(im,'RGBA')
            for i in range(67):
                u,v=rng.integers(0,256,2)
                d.line((u,v,u+int(rng.integers(3,62)),v-int(rng.integers(0,15))),(255,226,199,int(rng.integers(13,91))),1)
        xy=tile%6*256,tile//6*256
        canvas.paste(im,xy)
        if tile==HOT:light.paste((255,97,12),(*xy,xy[0]+256,xy[1]+256))
        if tile==GLASS:light.paste(byte(np.maximum(0,grain[...,None])*[.36,.69,1.25]),xy)
    # Paint the gunner last so the RNG stream of clothing, tattoos and
    # the swordsman's face stays fixed. Sample the same continuous texture
    # beyond each edge to fill the gutters for bilinear filtering.
    fg=3*noise(rng,512,512,(512,512))+2*noise(rng,22,24,(512,512))+2*noise(rng,92,83,(512,512))
    for tile,left,right,low,high in DUKE_REGIONS:
        u=left+((x+.5)/256-.044)*(right-left)/.912
        z=low+((y+.5)/256-.044)*(high-low)/.912
        grain=fg[np.clip((z*64+11).astype(int),0,511),np.clip((u*490+11).astype(int),0,511)]
        face=byte(gunner_complexion(u,z,base,grain))
        canvas.paste(face,(tile%6*256,tile//6*256))
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),light.resize((512,512),Image.Resampling.LANCZOS)
