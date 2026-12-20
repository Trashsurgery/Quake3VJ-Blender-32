"""Pigment, weave, wear, facial shading, ink and insignia on a six by six atlas."""
from io import BytesIO
PLAYER, DUKE = 'duke', True
from geometry import *
BICEPS,WEB,TAG,DIAL,SLIDE,ASH,TWILL=FACE,INK,MOUTH,GLASS,LINE,STUBBLE,CORD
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
    # Rougher beard at the mandible and temple shadow under the acetate.
    shade-=14*spot(2.59,.42,4.98,.16)+8*spot(2.78,.47,5.98,.55)
    shade-=np.maximum(0,-grain-2)*3.47*beard
    shade+=8*spot(1.61,.87,3.4,.12)-11*spot(1.73,.44,2.71,.29)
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
    enamel=229-50*(1-np.cos(18*side))**4/16-61*(1-grin)-38*(dz/.097)**2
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

def stamp(im,word,x,y,size,fill):
    # Hand-drawn 5 x 7 stamps avoid platform font substitution in a rebuild.
    letters={'D':(30,17,17,17,17,17,30),'U':(17,17,17,17,17,17,14),
        'K':(17,18,20,24,20,18,17),'E':(31,16,16,30,16,16,31),
        'N':(17,25,25,21,19,19,17),'3':(30,1,1,14,1,1,30),
        '4':(2,6,10,18,31,2,2),'5':(31,16,16,30,1,1,30),
        '.':(0,0,0,0,0,6,6)}
    d=ImageDraw.Draw(im)
    for char in word:
        for sy,bits in enumerate(letters[char]):
            for i in range(5):
                if bits&(16>>i):
                    u=x+i*size;v=y+sy*size
                    d.rectangle((u,v,u+size-1,v+size-1),fill=fill)
        x+=6*size

def arm(x,y,grain,base):
    a=(x-128)/116.7*pi
    h=(y-11.26)*19.94/233.47-16.43
    def mark(u,w,z,d):return np.exp(-((a-u)/w)**2-((h-z)/d)**2)
    # Value changes follow the deltoid insertion and the elbow fold.
    v=grain*.79+13*mark(.12,.69,-5.05,1.53)+13*mark(1.58,.79,.19,2.21)
    v-=17*mark(.08,1.39,-9.19+.31*np.cos(2*a),.52)
    v-=22*mark(.91-.16*(h+4),.15,-4.08,1.17)
    v-=23*mark(1.45,.24,-5.81,1.57)
    v+=11*mark(1.61,.22,-5.61,1.81)
    v-=21*mark(1.49,.71,-2.84-.78*np.cos(3*a),.34)
    v-=22*mark(1.12,.75,-15.86,.59)
    v+=15*mark(.75,.42,-12.95,1.77)
    v-=14*mark(1.48+.19*(h+12),.13,-13.27,2.52)
    v-=16*mark(-.31,.27,-8.69,.31)
    v-=14*mark(-1.36,.53,-1.17,2.72)
    v+=11*mark(2.51,.46,-5.29,2.01)
    vein=.46+.16*np.sin(h*1.25)+.067*np.cos(h*2.15)
    v+=13*mark(vein,.062,-6.3,2.39)-11*mark(vein+.079,.054,-6.3,2.42)
    v+=14*mark(.21+.076*(h+13),.055,-13.22,1.84)-12*mark(.29+.076*(h+13),.073,-13.32,1.83)
    heat=mark(1.83,1.58,-8.69,1.32)+.57*mark(1.22,1.02,.61,1.75)
    return byte(np.array(base)+v[...,None]*[.96,1.,.88]+heat[...,None]*[2,-15,-17])

def tailoring(im,tile,x,y,grain,pore,cloud,base,accent,skin):
    d=ImageDraw.Draw(im)
    if tile==BICEPS:return arm(x,y,grain,base)
    if tile in (WEB,TEAM):
        col=([57,37,32] if tile==WEB else ([93,53,33] if skin=='default' else np.array(accent)*.81))
        v=grain*.79+4*np.sin(1.3*x)+3*np.cos(1.36*y)
        for edge in (x,255-x):
            v-=27*np.exp(-((edge-36)/5)**2)
            v+=28*np.exp(-((edge-26)/6)**2)
            v+=np.where((abs(edge-43)<3)&(y%14<8),65 if tile==WEB else 74,0)
        im=byte(col+v[...,None]*[1,.91,.76])
    if tile==TAG:
        v=4*pore+6*cloud+11*np.cos(y*.052)+6*np.sin(y*.9)
        im=byte([151,159,155]+v[...,None])
        d=ImageDraw.Draw(im)
        d.rounded_rectangle((16,17,239,238),radius=20,outline=(75,72,67),width=6)
        d.rounded_rectangle((25,25,230,230),radius=16,outline=(224,216,203),width=3)
        d.ellipse((109,30,150,56),fill=(51,40,31),outline=(239,201,139),width=3)
        for word,yy,n in [('DUKE',67,8),('3D',138,6)]:
            xx=128-(6*len(word)-1)*n//2
            stamp(im,word,xx,yy+3,n,(227,226,211))
            stamp(im,word,xx,yy,n,(45,43,39))
        for j in [0,1,2,4,5,8,10,11,12,14,15,16,17,20,21,23]:
            d.line((56+6*j,191,56+6*j,209),fill=(57,53,49),width=4)
    if tile==SLIDE:
        v=grain*.63+7*np.sin(y*.64)+7*np.cos(y*.091)
        im=byte([42,51,63]+v[...,None])
        d=ImageDraw.Draw(im)
        d.rectangle((14,21,241,231),outline=(118,129,140),width=5)
        for j in range(4):
            u=29+j*14
            d.polygon([(u,178),(u+11,178),(u+24,76),(u+13,76)],fill=(199,129,54))
        for j in range(3):d.line((111,79+j*47,226,79+j*47),fill=(114,129,141),width=12)
    if tile==DIAL:
        im=byte([11,19,24]+(grain*.38)[...,None])
        d=ImageDraw.Draw(im)
        for j in range(60):
            theta=j*pi/30
            def pos(r):return (128+r*sin(theta),128-r*cos(theta))
            d.line([pos(86 if j%5==0 else 99),pos(107)],fill=(213,215,182),width=9 if j%5==0 else 3)
        d.line([(87,99),(128,128),(192,83)],fill=(235,222,179),width=10)
        d.line([(128,128),(104,211)],fill=(251,77,27),width=5)
        d.ellipse((119,119,137,137),fill=(247,177,61))
    if tile==ASH:
        im=byte([112,98,82]+(pore*19+12*cloud+6*np.sin(y*.21))[...,None])
    if tile==WRAP:
        ridge=np.clip((y+.75*x)%71,0,71)
        v=grain+14*np.exp(-((ridge-7)/3)**2)-21*np.exp(-((ridge-14)/4)**2)
        im=byte([113,55,31]+v[...,None])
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
        if tile==ROSE:
            # Black acetate shades. Only a faint cool reflection in diffuse.
            u=(x-128)/110
            v=(y-128)/105
            sheen=34*np.exp(-((v-.53+u*.21)/.23)**2-((u+.34)/.6)**2)
            sheen+=87*np.exp(-((v-.61+u*.26)/.07)**2-((u+.37)/.27)**2)
            sheen+=21*np.exp(-((v+.72)/.36)**2)
            sheen+=13*np.exp(-((v-.16+.06*u)/.13)**2)
            im=byte(np.array([8,10,16])+sheen[...,None]*[.77,.92,1.14])
        if tile==HAIR:
            # Short, dense strands. The centre-front locks fan out from the peak.
            u=(x-128)/116.7
            v=np.clip((y-11)/233.,0,1)
            strand=(x-.24*v*(x-128)+2.6*np.sin(6*u+v*1.9))*1.68
            fibers=pore*7+cloud*6+grain*.34+25*np.sin(strand)+19*np.cos(strand*.53+v)+9*np.sin(strand*1.49-.5*v)
            root=np.clip(v*2.2+.068*fibers*.25,0,1)
            gold=mix(np.array([140,76,32]),[230,167,73],root)
            glow=55*np.exp(-((v-.755)/.149)**2)
            fibers+=10*np.sin(2.73*x+v*8*u)+7*np.sin(x*2.26+2*v)
            im=byte(gold+fibers[...,None]*[.83,.94,.89]+glow[...,None]*[.61,1.,1.56])
        if tile==STREAK:
            top=cloud*10+pore*26+14*np.sin(x*1.77+.23*y+cloud)+6*np.cos(y*.16)
            im=byte(np.array([211,151,58])+top[...,None])
        if tile==MARK:insignia(im)
        if tile in (CHEST,ARM) and not DUKE:ink(im,tile)
        if tile in (STEEL,GUN,LEATHER,TEAM):
            d=ImageDraw.Draw(im,'RGBA')
            for i in range(67):
                u,v=rng.integers(0,256,2)
                d.line((u,v,u+int(rng.integers(3,62)),v-int(rng.integers(0,15))),(255,226,199,int(rng.integers(13,91))),1)
        if tile==PANTS:
            v=grain*.71+4*np.sin(.97*x+1.49*y)+2.2*np.cos(2.9*x-1.2*y)
            v+=14*np.sin(.053*x+.41*cloud)*np.exp(-((y-139)/81)**2)
            v-=19*np.exp(-((y-38-7*np.sin(x*.076))/9)**2)
            im=byte([63,69,81]+v[...,None])
        if tile==CLOTH:
            v=grain*.84+3.7*np.sin(1.71*x)-21*np.exp(-((y-112)/16.)**2)*np.exp(-((x-128)/42.)**2)
            im=byte(np.array(accent)+v[...,None])
        if tile in (GUN,STEEL,GOLD,BRASS):
            c={GUN:[61,70,81],STEEL:[159,166,169],GOLD:[232,175,73],BRASS:[178,109,42]}[tile]
            v=grain*.53+4*pore+16*np.exp(-((y-194)/15)**2)
            v+=18*np.exp(-((y-22)/8)**2)-9*np.exp(-((y-39)/6)**2)
            im=byte(c+v[...,None])
        im=tailoring(im,tile,x,y,grain,pore,cloud,base,accent,skin)
        xy=tile%6*256,tile//6*256
        canvas.paste(im,xy)
        if tile==HOT:light.paste((255,97,12),(*xy,xy[0]+256,xy[1]+256))
        if tile==DIAL:light.paste(byte(np.asarray(im)*[.08,.22,.19]),xy)
    # Face spans tiles 26, 27, 32 and 33. Preserve the texture dimensions
    # and the same RNG sequence for every unrelated garment and team colour.
    fy,fx=np.mgrid[:512,:512]
    fg=3*noise(rng,512,512,(512,512))+2*noise(rng,22,24,(512,512))+noise(rng,92,83,(512,512))*2
    canvas.paste(byte(complexion(fx,fy,base,fg)),(512,1024))
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),light.resize((512,512),Image.Resampling.LANCZOS)
