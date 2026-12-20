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

def atlas(skin='default'):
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
        xy=tile%6*256,tile//6*256
        canvas.paste(im,xy)
        if tile==HOT:light.paste((255,97,12),(*xy,xy[0]+256,xy[1]+256))
        if tile==GLASS:light.paste(byte(np.maximum(0,grain[...,None])*[.36,.69,1.25]),xy)
    # Paint eleven exposed tissue swatches over unused cloth / skin detail tiles.
    def paste(k,img):
        tile={0:MUSCLE,1:FASCIA,2:GUM,3:IVORY,8:BLOOD,9:VEIN,13:INTESTINE,14:MARROW,15:THROAT}[k]
        canvas.paste(img,(256*(tile%6),256*(tile//6)))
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
            (9,[88,47,66],.20,[49,27,46]),(13,[205,125,118],.24,[91,31,52]),
            (14,[119,70,44],.28,[123,10,24]),(15,[40,6,19],.19,[99,23,42])]:
        fibers=(streak*14+groove*15)*grain_scale
        meat=colour+(fibers+grain*6+9*n+f(5,4)*16)[:,:,None]*[1,.78,.73]
        bruising=f(4,4)*.57+f(24,18)*.27+grain*.11
        meat=mix(meat,[62,6,28],(bruising-.39)*.94)
        if k not in [8,9,15]:meat=mix(meat,[237,181,154],(n+f(54,18)+streak-2.1)*.18)
        paste(k,veins(byte(meat),7,vessel_col))
    tooth=[218,194,151]+(13*streak+7*grain+7*n)[:,:,None]
    tooth=mix(tooth,[103,16,11],(.27-y*.0041+n*.09+streak*.071)*2.55)
    paste(3,splatter(byte(tooth),rng,[(72,35,23),(86,195,16),(204,98,13)]))
    # Move the cigar wrapper to the old single face tile. The neighbouring
    # tissue tiles, including THROAT under the jaw, retain their locations.
    def tile_origin(t):return (256*(t%6),256*(t//6))
    x0,y0=tile_origin(WRAP)
    canvas.paste(canvas.crop((x0,y0,x0+256,y0+256)),tile_origin(CIGAR))
    fy,fx=np.mgrid[:512,:512]
    fg=3*noise(rng,512,512,(512,512))+2*noise(rng,22,24,(512,512))+noise(rng,92,83,(512,512))*2
    canvas.paste(byte(complexion(fx,fy,base,fg)),tile_origin(PORTRAIT))
    # Reserve four dormant swatches for the graft. Keep the portrait
    # and all hardware identical. The long axis of the fibre runs along V.
    crack=np.sin((x+warp*.81)*.154+1.6*np.sin(y*.045))
    ridge=np.maximum(crack,0.)**9
    scales=(10*n+grain*6+10*streak+9*groove)
    horn=[36,23,35]+scales[...,None]*[.65,.52,.67]
    horn=mix(horn,[122,65,61],np.clip((y-98)*.005+.24*cloud,0,.74))
    horn=mix(horn,[208,146,104],np.clip((y-202)*.018+.12*n+.08*groove,0,.83))
    horn+=ridge[...,None]*[36,21,15]
    patina=np.exp(-((y+np.sin(x*.024)*35-114)/38)**2)
    horn+=patina[...,None]*[13,28,37]
    horn+=np.cos(y*.57+warp*.15)[...,None]*[5,5,5]
    canvas.paste(byte(horn),tile_origin(CHITIN))
    tendon=[225,166,121]+(6*n+9*streak+11*groove+3*grain)[...,None]
    tendon=mix(tendon,[98,11,27],np.clip(.38+.19*n+.13*cloud+.14*streak-.006*y,0,1))
    canvas.paste(veins(byte(tendon),5,[131,55,45]),tile_origin(LIGAMENT))
    clot=[83,8,24]+(15*groove+11*streak+8*n+4*grain)[...,None]*[1.,.52,.44]
    clot=mix(clot,[51,21,32],np.clip(.33*cloud+.06*streak,0,1))
    canvas.paste(veins(byte(clot),14,[174,42,39]),tile_origin(SCAR))
    wet=[170,30,30]+(11*n+6*grain+22*groove+17*streak)[...,None]*[1.,.65,.51]
    wet=mix(wet,[247,159,115],np.clip(ridge*.50+.25*cloud+.12*n,0,.85))
    wet=mix(wet,[88,8,24],np.clip((128-y)*.005+.24*n,0,.8))
    canvas.paste(veins(byte(wet),10,[105,11,37]),tile_origin(STRIATION))
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),light.resize((512,512),Image.Resampling.LANCZOS)
