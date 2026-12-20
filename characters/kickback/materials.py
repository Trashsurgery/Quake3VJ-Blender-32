"""Pigment, weave, wear, facial shading, ink and insignia on a six by six atlas."""
from io import BytesIO
from identity import PLAYER,DUKE
from geometry import *
from PIL import Image,ImageDraw,ImageFilter
ROOT='models/players/'+PLAYER+'/'
SKINS={'default':(184,29,22) if DUKE else (119,29,20),'red':(232,38,19),'blue':(35,103,226)}
def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))



def insignia(im):
    d=ImageDraw.Draw(im)
    if DUKE:
        d.ellipse((4,4,251,251),fill=(24,21,17),outline=(255,194,53),width=10)
        for a in [-120,0,120]:d.pieslice((21,21,234,234),a+32,a+88,fill=(249,183,24))
        d.ellipse((92,92,163,163),fill=(21,17,13))
        d.ellipse((105,105,150,150),fill=(255,188,33))
    else:
        d.ellipse((8,8,247,247),fill=(229,203,156))
        d.pieslice((8,8,247,247),90,270,fill=(25,19,20))
        for y,col,k in [(68,(229,203,156),(20,16,19)),(187,(25,19,20),(225,206,171))]:
            d.ellipse((68,y-60,187,y+60),fill=col)
            d.ellipse((111,y-17,145,y+17),fill=k)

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

def complexion(x,y,base,grain):
    """Facial pigment in the same coordinates as the sculpt, seam at the nape."""
    u=((x+.5)/512-.022)/.956
    z=((y+.5)/512-.022)*7.64/.956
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

def machinery(tile,im,skin):
    """Cold-rolled panels. Isolate the scratch sequence from the driver atlas."""
    if tile not in (LIGHT,MOUTH,SOLE,ALLOY,HAZARD,GRIP,ENAMEL):return im
    y,x=np.mgrid[:256,:256]
    r=np.random.default_rng(8125+tile)
    def g(a,b):return noise(r,a,b,(256,256))
    grit=5*g(256,256)+8*g(23,17)+8*g(4,6)
    steel=grit+8*g(83,11)+7*np.sin(.034*x+1.2*g(5,8))
    inset=np.minimum.reduce([x-10,y-10,245-x,245-y])
    radius=np.hypot(x-128,y-128)
    if tile==LIGHT:
        accent=np.array([97,111,122] if skin=='default' else SKINS[skin])*.88
        im=byte(accent+(steel-27*(inset<13)+29*(inset<5))[...,None])
        d=ImageDraw.Draw(im)
        d.rounded_rectangle((22,21,233,234),17,outline=(28,31,32),width=4)
        d.line((39,29,212,29),(158,168,169),3)
        # Recess, four screw heads and narrow gunmetal inlays.
        for side in (38,218):
            for u in (45,207):
                d.ellipse((u-10,side-10,u+10,side+10),fill=(36,33,29),outline=(190,172,158),width=2)
                d.regular_polygon((u,side,6),n_sides=6,fill=(141,143,141))
                d.line((u-3,side+3,u+3,side-3),fill=(27,26,24),width=2)
            d.line((side,62,side,189),fill=(45,46,51),width=3)
        for j in range(3):
            y0=63+j*15
            d.polygon(((67,y0),(187,y0),(180,y0+7),(60,y0+7)),fill=(21,26,32))
            d.line((67,y0+8,179,y0+8),fill=(164,170,173),width=2)
    if tile==MOUTH:
        im=byte([43,52,63]+steel[...,None])
        d=ImageDraw.Draw(im)
        for j in range(6):
            y0=j*33+34
            d.rounded_rectangle((23,y0,230,y0+25),7,fill=(14,14,18),outline=(35,32,29),width=3)
            d.line((32,y0+23,221,y0+23),fill=(146,145,138),width=3)
            d.line((41,y0+6,215,y0+6),fill=(79,72,64),width=3)
    if tile==SOLE:
        # Machined secondary piston. Dark oil gathers in the lathe marks.
        rings=11*np.sin(radius*1.7)+4*np.cos(radius*2.4)
        im=byte([92,98,104]+(.45*grit+rings+18*np.cos(.052*x))[...,None])
    if tile==ENAMEL:
        # Concentric edge chips on the orange bearing, grease around the nut.
        rim=18*np.sin(radius*.18)+11*np.cos(radius*.7)
        im=byte(np.asarray(im,dtype=float)*(.63+.35*np.clip((radius-74.)/27,0,1))[...,None]+rim[...,None])
    if tile in (ENAMEL,HAZARD,LIGHT,GRIP,ALLOY):
        wear=g(67,52)+g(19,11)*.52+.55*g(256,256)
        exposure=1.28*np.exp(-np.abs(radius-117.)*.107) if tile==ENAMEL else 1.1*np.exp(-abs(inset)/11.)
        chips=np.clip((wear+exposure-2.57)*2.7,0,1)
        under=np.where((grit>0)[...,None],[184,166,137],[66,47,34])
        im=byte(mix(np.asarray(im,dtype=float),under, chips))
        d=ImageDraw.Draw(im,'RGBA')
        for _ in range(127):
            u,v=r.integers(0,255,2)
            d.line((u,v,u+int(r.integers(2,26)),v-int(r.integers(1,14))),
                   (246,231,213,int(r.integers(20,143))),int(r.integers(1,3)))
    return im


def atlas(skin):
    rng=np.random.default_rng(761 if DUKE else 835)
    base=(220,147,106) if DUKE else (179,96,60)
    accent=SKINS[skin]
    colors=[base,(137,63,42),(165,80,56),(246,178,125) if DUKE else (214,137,84),(68,25,22),(231,217,179),
            (48,39,36),(24,25,29),(73,76,82),(161,163,163),(224,160,55),(156,93,35),
            accent,(110,32,26) if skin=='default' else np.array(accent)*.58,(61,63,75) if DUKE else (32,32,38),(46,44,54),
            (15,13,18),(223,169,83) if DUKE else (33,24,20),(255,217,131) if DUKE else (116,97,83),(14,19,31),
            (98,43,29),(39,30,30),(48,41,39),(42,37,35),accent if skin!='default' else (68,46,40),base,base,base,
            (86,73,63),(139,92,72),(80,50,37),(80,53,44),(85,37,29),(214,189,152),(235,58,8),(201,167,126)]
    y,x=np.mgrid[:256,:256]
    def g(w,h):return noise(rng,w,h,(256,256))
    canvas=Image.new('RGBA',(1536,1536),(40,27,23,255))
    light=Image.new('RGB',canvas.size)
    for tile,col in enumerate(colors):
        pore=g(256,256)
        cloud=g(9,13)
        grain=(3*pore+3*cloud+g(41,53)*2)
        if tile in (SKIN,FACE,ARM,CHEST,SHADOW,LIGHT,ROSE):
            grain+=g(2,6)*4+g(75,66)*2
            grain-=np.clip(1.4*cloud+pore-3.9,0,2)*16
            if tile in (CHEST,ARM):grain+=13*np.sin(y*.012-1.1)
        elif tile in (HAIR,STREAK,STUBBLE):
            grain+=g(232,4)*32+g(112,7)*21+.23*(y-122)
            if tile==STUBBLE:grain+=pore*16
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
        if tile==LENS:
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
        if tile==MARK:insignia(im)
        if tile==GRIP:
            # Cold blued steel with a narrow milled edge and enamel team finish.
            finish=np.array([66,78,93] if skin=='default' else accent)*.86
            im=byte(finish+(grain*.72+12*np.cos(x*.033)+5*np.sin(y*1.4))[...,None])
        if tile==HAZARD:
            # Keep the existing skin and weapon maps on their original noise sequence.
            rng.bit_generator.advance(5919)
            slash=((x+.41*y+11)%113)<51
            color=np.where(slash[...,None],[232,147,27],[34,31,30])
            im=byte(color+(cloud*7+pore*13)[...,None])
        if tile in (ALLOY,RUST):
            warp=7*g(11,6)+3*g(21,7)+g(76,24)
            lines=np.sin((x+.13*warp)*.49)+.53*g(23,4)
            grain=(10*g(85,6)+5*pore+6*lines+9*cloud)[:,:,None]
            im=byte([86,92,107]+grain*[.83,.9,1.])
        if tile==ENAMEL:im=byte([230,121,18]+(g(24,8)*15+pore*8+cloud*8)[:,:,None])
        if tile in (GUM,BLOOD):im=byte([127,12,11]+(g(85,9)*25+pore*6+cloud*13)[:,:,None]*[1,.4,.32])
        if tile==CONE:
            rad=np.hypot(x-128,y-128)
            im=byte(np.array([64,55,49])*(.79+.16*np.sin(.44*rad)+.09*np.cos(.97*rad)+pore*.12)[:,:,None])
        if tile==BAR:
            rail=byte([155,155,151]+(g(28,175)*11+pore*8+cloud*7)[:,:,None])
            im=splatter(rail,rng,[(41,156,28),(150,65,41),(202,201,45),(223,88,36),(130,183,23)])
        if tile in (STEEL,GUN,LEATHER,TEAM):
            d=ImageDraw.Draw(im,'RGBA')
            for i in range(67):
                u,v=rng.integers(0,256,2)
                d.line((u,v,u+int(rng.integers(3,62)),v-int(rng.integers(0,15))),(255,226,199,int(rng.integers(13,91))),1)
        im=machinery(tile,im,skin)
        xy=tile%6*256,tile//6*256
        canvas.paste(im,xy)
        if tile==HOT:light.paste((255,97,12),(*xy,xy[0]+256,xy[1]+256))
        if tile==GLASS:light.paste(byte(np.maximum(0,grain[...,None])*[.36,.69,1.25]),xy)
    # Preserve the grain and wear of the original panels and cigar. Copy
    # their existing swatches before painting the higher-resolution face.
    def tile_origin(tile):return (tile%6*256, tile//6*256)
    for source in (PANTS,WRAP):
        x,y=tile_origin(source)
        canvas.paste(canvas.crop((x,y,x+256,y+256)),tile_origin(ATLAS_TILES[source]))
    fy,fx=np.mgrid[:512,:512]
    fg=3*noise(rng,512,512,(512,512))+2*noise(rng,22,24,(512,512))+noise(rng,92,83,(512,512))*2
    canvas.paste(byte(complexion(fx,fy,base,fg)),tile_origin(ATLAS_TILES[FACE]))
    return canvas.convert("RGB").resize((1024,1024),Image.Resampling.LANCZOS),light.resize((512,512),Image.Resampling.LANCZOS)
