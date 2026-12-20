"""Dry brush ridges, iris fibres, violet sap and ivory enamel on a six by six atlas."""
from io import BytesIO
import pigment
from identity import PLAYER
from geometry import *
from geometry import ROOT as ROOT_TILE
from PIL import Image,ImageDraw,ImageFilter
ROOT='models/players/'+PLAYER+'/'
SKINS={'default':(99,62,145),'red':(232,38,19),'blue':(35,103,226)}
def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))



def iris(rng):
    # A full four tiles are reserved for the front cornea. Fibres vary in length,
    # thickness and hue and scatter near the edge of the painted disc.
    n=512
    y,x=np.mgrid[:n,:n]
    x,y=(x-255.5)/232.,(y-255.5)/232.
    r=np.hypot(x,y)
    a=np.arctan2(y,x)
    grain=rng.normal(size=(n,n))
    warp=noise(rng,17,17,(n,n))*.008
    t=a+warp+.021*np.sin(17*a+4*r)+.008*np.cos(69*a-4*r)
    strokes=np.sin(t*53+7*r)*.37+np.cos(126*t+3*r)*.27+.16*np.sin(235*t-.63*r)
    colour=np.zeros((n,n,3))+[37,113,119]
    colour+=np.exp(-((r-.48)/.43)**2)[...,None]*[14,34,26]
    colour+=strokes[...,None]*[34,61,64]+grain[...,None]*8
    colour+=np.sin(5*a+2*r)[...,None]*[-3,8,12]
    im=byte(colour)
    d=ImageDraw.Draw(im,'RGBA')
    for k in range(1400):
        phi=rng.random()*2*pi
        start=rng.uniform(.16,.92)
        length=min(rng.uniform(.071,.58),1.-start)
        width=rng.uniform(.001,.017)
        skew=rng.normal()*.035
        def polar(u,v):
            h=(start+u*length)*232
            z=phi+u*skew+v*width
            return 256+h*cos(z),256+h*sin(z)
        c=[(7,24,49,104),(6,54,59,112),(126,225,204,107),(195,250,224,96),(21,100,104,133)][k%5]
        d.polygon([polar(0.,0.),polar(.61,-1.),polar(1.,-.19),polar(.79,.81)],fill=c)
    rgb=np.asarray(im,dtype=float)
    edge=np.clip((r+.005*grain-.875)*9,0,1)
    rgb=mix(rgb,[8,43,51],edge)
    rgb=mix(rgb,[13,28,43],np.clip((.42-r)*3.5,0.,1.))
    # A broken citron collarette, dark crypts and sea-green radial
    # filaments surround the moving pupil. The black margin stays intact.
    corona=.455+.021*np.sin(11*a)+.018*np.sin(22*a+1.6)+.012*np.sin(42*a+warp)
    fire=np.exp(-((r-corona)/.067)**2)*(.65+.31*np.cos(93*t+16*r))
    rgb+=fire[...,None]*[106,44,-36]
    pockets=np.exp(-((r-corona-.055)/.043)**2)*np.maximum(np.sin(39*t),0)**3
    rgb=mix(rgb,[9,52,48],pockets*.91)
    rgb+=np.exp(-((r-.733)/.24)**2)[...,None]*[-12,3,9]
    rgb+=np.exp(-((r-.835)/.031)**2)[...,None]*[11,29,23]
    rgb+=np.exp(-((r-.57)/.4)**2)[...,None]*np.cos(a+1.87)[...,None]*[10,17,29]
    rgb+=grain[...,None]*3
    return byte(rgb),byte(rgb*[.26,.35,.32])

def enamel(index):
    # Gingival stains, bare dentine, pits and hairline fractures.
    rng=np.random.default_rng(8677+index)
    y,x=np.mgrid[:256,:256]
    u,v=x/255.,y/255.
    field=noise(rng,12,7,(256,256))
    streak=noise(rng,79,6,(256,256))
    grain=rng.normal(size=x.shape)
    gumline=.34+.034*field+.047*np.sin(12*u+index)
    stain=np.clip((gumline-v)*4.37+.059*streak,0,1)
    tone=np.array([[239,212,163],[233,213,177],[247,218,177],[195,153,101],[215,193,150]])[index]
    pigment=tone+(7*field+6*streak+4*grain)[...,None]
    pigment=mix(pigment,[111,44,26],stain)
    pigment=mix(pigment,[96,54,21],np.clip((.37-v)*4,0,.51)*np.clip(field+.41*streak,0,1))
    pigment+=np.maximum(0,v-.51)[...,None]*[18,26,39]
    im=byte(pigment)
    d=ImageDraw.Draw(im,'RGBA')
    for i in range(42):
        a,b=rng.integers(47,214),int(255*rng.uniform(.14,.87)**1.54)
        r=int(rng.choice([1,1,2,3,4]))
        d.ellipse((a-r,b-r,a+r,b+r),fill=(56,22,11,int(rng.integers(30,108))))
    for i in range(4):
        px=124+index*5-10 if i==0 else int(rng.integers(16,237))
        py=244 if i%2==0 else 39
        direction=-1 if i%2==0 else 1
        drift=rng.choice([-1,1])*rng.uniform(3,9)
        path=[(px,py)]
        for j in range(int(rng.integers(4,10))):
            px+=int(rng.uniform(-9,10)+drift)
            py+=int(rng.uniform(8,19)*direction)
            path.append((px,py))
        d.line([(x+3,y) for x,y in path],(255,248,211,156),4)
        d.line(path,(77,32,19,195),3)
        d.line([path[2],(path[2][0]-drift*1.59,path[2][1]+11*direction),path[4]],(88,41,23,188),2)
    return im

def tongue_paint():
    rng=np.random.default_rng(18343)
    y,x=np.mgrid[:256,:256]
    u=(x/255.-.044)/.912
    t=(y/255.-.044)/.912
    grain=noise(rng,88,131,(256,256))
    veins=noise(rng,14,7,(256,256))
    side=np.cos(2*pi*u+.044*veins)
    relief=np.exp(-(.092*grain+side/.19)**2)
    rgb=mix(np.array([105,13,42]),[211,53,94],.15+1.08*t)
    rgb+=veins[...,None]*[8,4,8]+grain[...,None]*[10,5,5]
    rgb=mix(rgb,[66,9,34],relief*.85)
    saliva=np.exp(-((abs(side)-.36+.062*veins)/.074)**2)*np.clip(.9*grain+.72,0,1)
    rgb+=saliva[...,None]*[68,74,66]+np.sin(48*t+side*2.+.28*veins)[...,None]*[12,6,6]
    im=byte(rgb)
    d=ImageDraw.Draw(im,'RGBA')
    for j in range(265):
        x0,y0=rng.integers(8,247,2)
        r=int(rng.choice([1,1,2,2,3]))
        d.ellipse((x0-r,y0-r,x0+r,y0+r),fill=(90,2,33,132))
        d.ellipse((x0-r,y0-r+1,x0+r-1,y0+r),fill=(249,109,131,179))
        d.point((x0-1,y0+1),fill=(255,231,210,239))
    return im

def atlas(skin):
    rng=np.random.default_rng(52913)
    accent=SKINS[skin]
    a=np.array(accent)
    team=skin!='default'
    colors=[(72,48,110), (101,79,147), (57,40,88), (241,212,241), (162,122,196),(253,141,142),
            (142,36,32),(184,52,46),(232,216,193),(54,150,143),(14,11,23),(253,245,211),
            (124,91,166),(74,31,55),a,(245,220,169),(103,14,27),(23,7,24),
            (54,25,49),(172,94,61),(201,76,55),(88,64,117), (150,93,104),
            (36,14,41), a,(234,172,79),(252,90,68),(253,178,95),
            (145,44,52),(177,94,92),(39,22,62),(146,67,114),(212,178,228),(43,26,69),
            (158,82,148),(197,143,151)]
    if team:
        for k in (VINE,LEAF,THORN,ROOT_TILE,STEM,BUD):
            colors[k]=.43*np.array(colors[k])+.57*a
        for k in (GUM,MEAT,SCAR):
            colors[k]=.15*np.array(colors[k])+.73*a
    colors[LANTERN]=np.array(colors[VINE])+[9,0,9]
    colors[PALATAL]=np.asarray(colors[MEAT])*.81+[9,1,17]
    colors[BARK]=np.array(colors[ROOT_TILE])+[22,11,18]
    y,x=np.mgrid[:256,:256]
    def g(w,h):return noise(rng,w,h,(256,256))
    canvas=Image.new('RGBA',(1536,1536),(31,18,40,255))
    light=Image.new('RGB',canvas.size)
    for tile,col in enumerate(colors):
        grain=g(256,256)
        brush=g(63,12)
        field=g(7,9)
        v=4.4*grain+3.5*g(34,49)+6*field
        tint=np.zeros((256,256,3))
        if tile in (PUPIL,DEEP):
            v*=.35
        elif tile==SCLERA:
            v+=5*g(133,11)+6*brush
            tint+=field[...,None]*[1,2,5]
            for i in range(9):
                dx=np.abs(x-i*33-7*np.sin(y*.045+i*5.01)-2*np.cos(y*.138))
                tint+=np.exp(-dx*dx*.23-((y-60)/102)**2)[...,None]*[3,-34,-28]
        elif tile in (TEETH,TOOTHROOT):
            v+=8*brush+3*g(147,6)
            tint+=np.exp(-((y-13.)/49.)**2)[...,None]*[-47,-125,-87]
            tint+=np.exp(-((y-221.)/37.)**2)[...,None]*[11,16,24]
            tint+=np.cos(.031*x)[...,None]*[-3,7,19]
        elif tile in (GUM,MEAT,BLOOD,SCAR):
            v+=8*brush+5*g(22,32)
            v+=10*np.sin(x*.23+field*.77-y*.028)
            tint+=field[...,None]*[14,1,4]
        else:
            v+=brush*10+6.3*g(142,4)+4.8*g(18,19)
            v+=8*np.cos(.081*x+.021*y+field*.7)
            tint+=field[...,None]*[6,0,8]
        im=byte(np.array(col)+tint+v[...,None])
        if tile not in (DEW,PUPIL,DEEP):
            d=ImageDraw.Draw(im,'RGBA')
            for i in range(100):
                u,v=rng.integers(-24,248,2)
                w,h=rng.integers(1,9),rng.integers(14,119)
                dx=int(rng.normal()*12)
                c=(249,234,211,int(rng.integers(10,58))) if i%3 else (35,9,33,49)
                d.polygon([(u,v),(u+w,v+h*.23),(u+dx,v+h),(u+dx*.47-1,v+h*.59)],fill=c)
        xy=tile%6*256,tile//6*256
        if tile==SCLERA:im=pigment.vascular()
        if tile in (MEAT,GUM,PALATAL,SCAR,BLOOD,BARK,SEED):
            im=pigment.organic(tile,np.array(col),field,brush,grain)
        canvas.paste(im,xy)
        if tile in (DEW,SEED,ROSE,VEIN,TIP):
            light.paste({DEW:(142,139,122),SEED:(51,18,4),ROSE:(137,40,51),VEIN:(33,16,39),TIP:(49,39,62)}[tile],(*xy,xy[0]+256,xy[1]+256))
        if tile in (LEAF,LANTERN):
            blade,venation=pigment.blade(tile,np.array(col),field,grain)
            canvas.paste(blade,xy)
            light.paste(venation,xy)
    for i,tile in enumerate(ENAMEL):
        canvas.paste(enamel(i),(tile%6*256,tile//6*256))
    canvas.paste(tongue_paint(),(TONGUE%6*256,TONGUE//6*256))
    front,glow=iris(rng)
    canvas.paste(front,(1024,1024))
    light.paste(glow,(1024,1024))
    # Mirror each swatch boundary into a small gutter before the mips
    # are made. Reserve the entire two-by-two cornea without splitting it.
    for image in (canvas,light):
        for k in range(36):
            if k in (28,29,34,35):continue
            a,b=k%6*256,k//6*256
            cell=np.array(image.crop((a,b,a+256,b+256)))
            cell[:6]=cell[6]
            cell[-6:]=cell[-7]
            cell[:,:9]=cell[:,9:10]
            cell[:,-9:]=cell[:,-10:-9]
            if k in (SCLERA,LEAF,LANTERN,GUM,SCAR,PALATAL,BARK,SEED,MEAT,BLOOD):
                # Blend matching longitudinal edges for the seam at u=0/1.
                for j in range(5):
                    d=(cell[:,11+j].astype(float)+cell[:,244-j])*.5
                    for x0 in (11+j,244-j):
                        cell[:,x0]=cell[:,x0]*(j/5)+d*(1-j/5)
                cell[:,:11]=cell[:,11:12]
                cell[:,245:]=cell[:,244:245]
            image.paste(Image.fromarray(cell),(a,b))
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),light.resize((512,512),Image.Resampling.LANCZOS)
