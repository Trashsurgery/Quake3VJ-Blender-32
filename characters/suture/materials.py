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
    # Shading follows lip rows before the corner and cigar deformation.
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

def atlas(skin='default'):
    rng=np.random.default_rng(835)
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
            if tile in (SKIN,CHEST,ARM):grain*=np.clip((np.minimum.reduce([x,255-x,y,255-y])-13)/22.,0.,1.)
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
        if tile==FACE:im=byte(complexion(x,y,col,grain))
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
    # Paint nine exposed tissue swatches over unused cloth / skin detail tiles.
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
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),light.resize((512,512),Image.Resampling.LANCZOS)
