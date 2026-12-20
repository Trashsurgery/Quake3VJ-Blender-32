"""Blistered paint, capillaries, striated muscle and pressure dials on a six by six atlas."""
from io import BytesIO
from identity import PLAYER
from geometry import *
from PIL import Image,ImageDraw,ImageFilter
ROOT='models/players/'+PLAYER+'/'
SKINS={'default':(53,113,107),'red':(232,38,19),'blue':(35,103,226)}
def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def byte(a): return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def mix(a,b,t): return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def noise(rng,w,h,dest):
    return np.asarray(Image.fromarray(rng.normal(size=(h,w)).astype('float32')).resize(dest,Image.Resampling.BICUBIC))



def markings(im,tile):
    brush=ImageDraw.Draw(im,'RGBA')
    if tile==MARK:
        brush.ellipse((4,4,252,252),fill=(222,205,159),outline=(48,36,25),width=10)
        for i in range(41):
            a=(137+6.57*i)*np.pi/180.
            def point(r):return (128+cos(a)*r,128+sin(a)*r)
            brush.line((point(98),point(70 if i%5==0 else 88)),fill=(45,30,23) if i<31 else (147,31,12),width=6 if i%5==0 else 3)
        brush.arc((22,22,234,234),331,402,fill=(151,34,27),width=11)
        brush.ellipse((56,157,199,193),fill=(57,46,34))
        brush.text((85,161),'PSI',fill=(238,218,159),font_size=27)
    elif tile in (PLATE,CREAM):
        brush.rounded_rectangle((9,8,247,245),radius=15,fill=(28,32,27),outline=(213,180,119),width=10)
        for i in [25,229]:
            for j in [29,224]:brush.ellipse((i-7,j-7,i+7,j+7),fill=(217,172,100))
        brush.text((39,28),'AIR  PUMP' if tile==PLATE else 'BELT  No.',fill=(247,225,175),font_size=35)
        brush.line((25,82,231,82),fill=(227,196,151),width=4)
        brush.text((43,77),'04-B' if tile==PLATE else '06-A',fill=(230,207,162),font_size=76)
        brush.line((25,172,231,172),fill=(227,196,151),width=4)
        brush.text((65,180),'1943',fill=(247,225,175),font_size=45)

def atlas(skin):
    rng=np.random.default_rng(41687)
    accent=SKINS[skin]
    colors=[(194,142,119),(140,74,68),(171,52,51),(135,36,43),(89,16,27),(221,191,130),
        (78,42,30),(37,31,32),(68,69,61),(137,135,120),(171,83,39),(192,133,55),
        (142,126,75),(116,53,31),(160,91,79),(157,117,85),(21,10,16),(231,204,148),
        (242,143,33),(20,12,13),(246,230,189),(206,114,95),(198,181,151),(23,25,24),
        accent,(222,172,105),(82,46,64),(188,153,96),(72,99,105),(75,47,33),
        (111,102,88),(105,80,47),(102,55,69),(231,193,155),(254,227,181),(164,124,85)]
    y,x=np.mgrid[:256,:256]
    def g(w,h):return noise(rng,w,h,(256,256))
    canvas=Image.new('RGBA',(1536,1536),(40,27,23,255))
    light=Image.new('RGB',canvas.size)
    for tile,col in enumerate(colors):
        pore=g(256,256);cloud=g(11,14)
        value=6*pore+4*cloud+3*g(46,51)
        tint=np.zeros((256,256,3))
        if tile in (SKIN,LIVID,PALM,EYE,BRUISE,SCAR):
            # Branching purple veins against yellow inflammation.
            value+=5*g(7,8)+4*g(49,39)
            tint+=cloud[...,None]*[6,-2,-2]
            for j in range(10):
                u=rng.integers(4,252)
                path=np.abs(x-u-.25*(y-128)*sin(j)-7*np.cos(y*.04+j)-2.2*np.cos(y*.14+j))
                vein=np.exp(-(path/(.6+.58*(j%3)))**2-((y-115)/148)**2)
                tint+=vein[...,None]*([-39,-33,-14] if j%2 else [-15,-44,-36])
            tint+=np.minimum(2,np.maximum(0,cloud+g(94,62)-2.15))[...,None]*[-14,-30,-17]
            if tile==EYE:value+=18*np.cos((y-128)*.019)
        elif tile in (GUM,MEAT,BLOOD,VEIN,FAT):
            value+=18*np.sin(.42*x+.066*y+.8*cloud)+g(136,3)*11+12*g(7,9)
            value+=np.where(pore+cloud>2.6,46,0)
            tint+=cloud[...,None]*[14,2,-2]
        elif tile in (TOOTH,BONE,NAIL):
            value+=11*g(93,4)+14*g(7,7)
            value+=32*np.tanh(.058*(y-89))
            tint+=np.exp(-y[...,None]*.018)*[2,-39,-31]
        elif tile in (BRASS,COPPER,GUN,STEEL,TEAM,COOL,CHAIN,PORT,SOOT,RUST):
            value+=g(8,202)*9+g(6,11)*12+21*np.cos((x+.29*y)*.063)
            value+=np.where(cloud+g(65,76)>2.7,32.,0.)
            paint=np.minimum.reduce([x,y,255-x,255-y])
            wear=np.clip(.96*g(8,15)+.5*pore+.31*g(45,49)+1.36*np.exp(-paint*.045)-1.43,0,1)
            tint+=wear[...,None]*(np.array([136,66,28])-np.asarray(col))
        elif tile in (LEATHER,RUBBER,CLOTH,LINE):
            value+=8*g(28,28)+6*g(4,37)+6*np.cos(x*.76)+6*np.sin(y*.85)
        elif tile==IRIS:
            r=np.hypot(x-128,y-128)
            a=np.arctan2(y-128,x-128)
            value+=21*np.cos(a*65)+12*np.cos(a*133+.03*r)+19*g(41,34)
            value-=np.maximum(0,r-85)*1.8
        im=byte(np.asarray(col)+tint+value[...,None])
        if tile in (MARK,PLATE,CREAM):markings(im,tile)
        if tile in (GUN,STEEL,TEAM,LEATHER,PLATE):
            d=ImageDraw.Draw(im,'RGBA')
            for j in range(88):
                u,v=rng.integers(0,256,2)
                d.line((u,v,u+int(rng.integers(3,55)),v-int(rng.integers(0,27))),(248,223,191,int(rng.integers(13,91))),2 if j%13==0 else 1)
        xy=tile%6*256,tile//6*256
        canvas.paste(im,xy)
        if tile in (HOT,IRIS,MARK):
            light.paste({HOT:(106,83,50),IRIS:(46,18,2),MARK:(25,20,15)}[tile],(*xy,xy[0]+256,xy[1]+256))
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS),light.resize((512,512),Image.Resampling.LANCZOS)
