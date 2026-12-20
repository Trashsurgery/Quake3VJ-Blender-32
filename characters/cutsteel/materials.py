"""Pigment, weave, wear, facial shading, ink and insignia on a six by six atlas."""
from io import BytesIO
from identity import PLAYER
from geometry import *
from PIL import Image,ImageDraw,ImageFilter
ROOT='models/players/'+PLAYER+'/'
SKINS={'default':(142,21,19),'red':(232,38,19),'blue':(35,103,226)}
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

def sprig(rng,bright):
    # Forking stems with individual, overlapping needles. Extend colour
    # into the transparent gutter so mipmaps do not introduce white fringes.
    im=Image.new('RGBA',(256,256),(29,53,37,0))
    d=ImageDraw.Draw(im)
    def needle(a,b,w):
        d.line([tuple(a),tuple(b)],(70,63,33,255),max(1,w))
        v=b-a
        f=v/np.linalg.norm(v)
        t=np.array([-f[1],f[0]])
        for j in range(31):
            p=a+v*(j/34)
            for s in [-1,1]:
                q=p+(f*rng.uniform(.49,1.1)+s*t*rng.uniform(.2,.98))*rng.uniform(8.,20.)
                color=np.array([54,94,50])*rng.uniform(.54,1.17)+np.array([32,38,11])*(j/34+bright)
                cc=tuple(np.clip(color.astype(int),0,255))+(255,)
                d.line([tuple(p),tuple(q)],cc,int(rng.integers(2,6)))
    a=np.array([14.,125.])
    d.line([(11,125),(229,128)],(64,49,32,255),5)
    for j in range(10):
        u=j/10
        for s in [-1,1]:
            p=a+[u*175,rng.normal(0,2.3)]
            q=p+[rng.uniform(38,71)*(1-.64*u),s*(1.-u*.67)*rng.uniform(65,103)]
            needle(p,q,3)
    needle(np.array([132.,128.]),np.array([225.,125.]),4)
    return im

def atlas(skin):
    rng=np.random.default_rng(835)
    base=(182,94,51)
    accent=SKINS[skin]
    colors=[base,(137,63,42),(165,80,56),(214,137,84),(68,25,22),(231,217,179),
            (48,39,36),(24,25,29),(73,76,82),(161,163,163),(224,160,55),(156,93,35),
            accent,(110,32,26) if skin=='default' else np.array(accent)*.58,(32,32,38),(46,44,54),
            (15,13,18),(17,18,21),(71,74,77),(14,19,31),
            (98,43,29),(39,30,30),(48,41,39),(42,37,35),accent if skin!='default' else (40,54,54),base,base,base,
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
            if tile==FACE:
                for h,v,rx0,ry0,s in [(128,48,34,26,32),(128,84,50,17,12),(114,126,10,11,81),
                                        (142,126,10,11,81),(128,188,43,16,-14),(128,153,50,4,9)]:
                    grain-=s*np.exp(-((x-h)/rx0)**2-((y-v)/ry0)**2)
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
        if tile in (SKIN,FACE,ARM,CHEST):
            copper=np.asarray(im,dtype=float)
            pits=g(64,42)+cloud*.77+pore*.4
            copper+=((g(24,125)*4.7+np.sin((x+y*.23)*.06)*9)[:,:,None])
            copper=mix(copper,[77,99,88],(pits-1.79)*.86)
            im=byte(copper)
        if tile==MARK:
            insignia(im)
            rad=np.hypot(x-128,y-128)
            im=byte(np.asarray(im,dtype=float)+(grain*.8+8*np.cos((x+y)*.034)-21*np.exp(-((rad-112)/3)**2))[...,None])
        if tile==JADE:
            m=(g(89,74)+g(37,31)*.7)*11+cloud*9+pore*6
            vein=np.sin(.061*(x+y*.71+8*cloud)+g(7,9)*.34)
            im=byte([32,101,74]+m[:,:,None]*[.53,.87,.66]+np.exp(-vein**2*61)[...,None]*[21,32,18])
        if tile==FLESH:im=byte([127,12,11]+(g(85,9)*25+pore*6+cloud*13)[:,:,None]*[1,.4,.32])
        if tile==OXIDE:im=byte([202,84,15]+(g(24,8)*16+pore*8+cloud*8)[:,:,None])
        if tile==CONE:
            rad=np.hypot(x-128,y-128)
            im=byte(np.array([69,58,52])*(.76+.19*np.sin(.44*rad)+.1*np.cos(.97*rad)+pore*.12)[:,:,None])
        if tile==BARK:
            warp=5*g(11,6)+3*g(21,7)+g(76,24)
            groove=np.sin((x+warp)*.49)+.51*g(23,4)
            im=byte([92,51,27]+(21*g(85,6)+11*pore+21*groove+11*cloud)[:,:,None]*[1,.81,.54])
        if tile==SPRUCE:im=sprig(rng,.22)
        if tile in (CHEST,ARM):ink(im,tile)
        if tile in (STEEL,GUN,LEATHER,TEAM):
            d=ImageDraw.Draw(im,'RGBA')
            for i in range(67):
                u,v=rng.integers(0,256,2)
                d.line((u,v,u+int(rng.integers(3,62)),v-int(rng.integers(0,15))),(255,226,199,int(rng.integers(13,91))),1)
        im=finish(im,tile,x,y,cloud,pore,grain)
        xy=tile%6*256,tile//6*256
        canvas.paste(im,xy)
        if tile==HOT:
            light.paste((255,101,12),(*xy,xy[0]+128,xy[1]+128))
    # One contiguous luminous island with a shared gutter in all three skins.
    fittings(canvas,light,accent)
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),light.resize((512,512),Image.Resampling.LANCZOS)


def finish(im,tile,x,y,field,pore,grain):
    """Edge darkening in joints, resistance-worn metal, brocade and enamel."""
    v=np.asarray(im,dtype=float)
    d=np.minimum.reduce([x,y,255-x,255-y])
    rim=np.exp(-((d-14)/5)**2)
    if tile in (SKIN,FACE,ARM,CHEST):
        stain=np.clip((field+pore*.49-1.23)*1.4,0,1)
        if tile==FACE:
            # Section y grows from chin to crown, with the face centered at u=.5.
            stain*=np.clip(.024*(abs(x-128)-11),0,1)
            eye=np.exp(-((abs(x-128)-17)/10)**2-((y-142)/18)**2)
            v*=1-.36*eye[...,None]
            v+=np.exp(-((y-112)/12)**2-((abs(x-128)-21)/8)**2)[...,None]*[31,17,7]
        v=mix(v,[49,106,89],.78*stain)
        v+=(.85*grain+np.sin((x+y*.4)*1.1)*2.2)[...,None]*[1,.68,.49]
    if tile in (GUN,STEEL,BRASS,GOLD):
        v+=(-19+41*rim+22*np.exp(-((y-34)/7)**2)-17*np.exp(-((y-45)/4)**2))[...,None]
        if tile in (BRASS,GOLD):
            v=mix(v,[39,85,77],np.maximum(0,.54*field+.16*pore-.64)*.7)
        else:
            v=v*[.91,.99,1.055]
    if tile in (TEAM,CLOTH,SEAM,WRAP):
        # Overlapping wave crests in the woven binding.
        dist=np.full(x.shape,100.)
        for j in range(-1,8):
            q=(x+32*(j%2))%64-32
            r=np.hypot(q,y-36*j)
            dist=np.minimum(dist,np.where(y<36*j,np.abs((r+4)%9-4)+(r>42)*10,100))
        v+=np.exp(-(dist/1.65)**2)[...,None]*([12,11,7] if tile==TEAM else [32,19,6])
        v*=1.-.21*np.exp(-((d-10)/12)**2)[...,None]
    if tile==BONE:
        v+=(-42*np.exp(-((y-12)/69)**2)+5*np.sin(.39*x+.67*field))[...,None]*[.48,.77,1.1]
    if tile==LEATHER:
        for z in (21,235):
            v+=(-15*np.exp(-((y-z)/6)**2)+np.where((x%22<15)&(abs(y-z)<2),67,0))[...,None]
    if tile==GRIP:
        # The rows meet at the hidden seam. Two cords cross above a
        # lozenge of the same silk as the sash, over and under by turn.
        u,w=((x+.5)/256-.044)/.912,((y+.5)/256-.044)/.912
        p=5*w+2*u
        q=5*w-2*u
        over=np.cos(2*pi*w*5)>0
        v=np.array([193,44,21])+grain[...,None]*.8
        for z in [np.where(over,q,p),np.where(over,p,q)]:
            d=(z+.5)%1-.5
            l=24+34*np.cos(7*d)+grain*.46+6*np.cos(126*d)+37*np.exp(-((d+.2)/.036)**2)
            v=mix(v,l[...,None]*[.9,.86,.91],np.clip((.272-abs(d))*48,0,1))
    if tile==CONE:
        r=np.hypot(x-128,y-128)
        v*=np.clip(.55+r/290,.5,1.1)[...,None]
        v+=np.exp(-((r-99)/3.)**2)[...,None]*[18,18,19]
    if tile==PANTS:
        v+=((np.cos(.59*(x-y))+np.cos(.65*(x+y)))*3.9+3*field)[...,None]
    return byte(v)

def fittings(canvas,light,accent):
    # Dedicated UV patches for rivet heads, slots, soles and bar steel.
    rng=np.random.default_rng(380)
    def paint(x,y,size,base,draw):
        im=Image.new('RGB',size,base)
        draw(ImageDraw.Draw(im,'RGBA'))
        h,w=im.height,im.width
        brush=noise(rng,6,h,(w,h))*6+noise(rng,w,h,(w,h))*5
        canvas.paste(byte(np.asarray(im)+brush[...,None]),(x,y))
    def pin(d):
        for a,c in [(2,'#49251d'),(7,'#b96a21'),(16,'#452e20'),(20,'#ecc16c'),(28,'#bb7332'),(40,'#92511c')]:
            d.ellipse([a,a,127-a,127-a],fill=c)
        d.line((43,81,86,45),fill='#fae4ae',width=15)
        d.line((42,79,85,43),fill='#392622',width=11)
    def vent(d):
        for a,c in [(1,'#553522'),(9,'#2a1b1a'),(13,'#ba7d46'),(19,'#211f1f')]:
            d.ellipse([a,a,127-a,127-a],fill=c)
        for i in range(5):
            y=30+16*i
            dx=round(np.sqrt(39**2-(y-64)**2))
            d.line((64-dx,y,64+dx,y),fill='#836649',width=6)
            d.line((64-dx,y-3,64+dx,y-3),fill='#d49e61',width=2)
    def sole(d):
        for i in range(14,115,16):
            d.line((15,i,59,i+7,106,i),fill='#131419',width=11)
            d.line((15,i+4,59,i+11,106,i+4),fill='#777276',width=3)
    def panel(d):
        for a,c,w in [(10,'#352326',8),(14,'#d78f39',4),(20,'#e5b557',2)]:
            d.rounded_rectangle((a,a,255-a,127-a),radius=20,outline=c,width=w)
        for i in range(32,221,17):
            d.line((i,36,i+8,29),fill='#fcce77',width=4)
            d.line((i,97,i+8,90),fill='#fcce77',width=4)
        for i in range(3):
            u=72+56*i
            d.arc((u-29,51,u+29,107),205,335,fill='#ffc671',width=4)
            d.arc((u-21,60,u+21,98),205,335,fill='#edb658',width=4)
    def rail(d):
        for i in range(14,114,4):
            d.line((0,i,255,i),fill=(248,247,221,int(rng.integers(10,90))),width=1)
        for i in (18,109):
            d.line((0,i,255,i),fill='#dfd9c7',width=4)
            d.line((0,i+4,255,i+4),fill='#393b3d',width=3)
        for i in range(80):
            a,b=rng.integers(0,240),rng.integers(22,105)
            d.line((a,b,a+26,b-7),fill=(240,230,190,60),width=1)
    paint(896,1280,(128,128),(54,39,35),pin)
    paint(768,1408,(128,128),(35,34,27),vent)
    paint(896,1408,(128,128),(56,55,54),sole)
    paint(768,0,(256,128),accent,panel)
    paint(768,128,(256,128),(104,111,111),rail)
    # Brass-hot lamp tile with slightly darker edges.
    y,x=np.mgrid[:128,:128]
    v=np.exp(-((x-64)**2+(y-64)**2)/1550)
    canvas.paste(byte([190,36,5]+v[...,None]*[82,89,6]),(768,1280))
    light.paste(byte([207,58,4]+v[...,None]*[57,109,21]),(768,1280))
