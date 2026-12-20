"""Blistered tissue, oiled steel, old paint and a yellowed pressure gauge."""
from io import BytesIO
from geometry import *
from PIL import Image,ImageDraw,ImageFilter,ImageFont
ROOT='models/players/barrage/'
SKINS={'default':(62,131,122),'red':(222,47,23),'blue':(39,101,212)}
def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()
def mix(a,b,t):return a+(np.asarray(b)-a)*np.clip(t[...,None],0,1)
def byte(a):return Image.fromarray(np.clip(a,0,255).astype('uint8'))
def atlas(skin='default'):
    rng=np.random.default_rng(4146)
    accent=SKINS[skin]
    colors=[(141,73,73),(86,40,47),(154,30,38),(186,79,79),(178,101,74),(184,74,72),
            (147,60,52),(85,26,40),(15,4,11),(222,192,137),(165,51,65),(73,9,26),
            (115,10,41),(222,164,107),(72,18,29),(175,84,59),(192,98,78),(167,95,87),
            (62,66,64),(138,152,153),(35,51,59),(12,12,15),(197,135,55),(184,85,42),
            accent if skin!='default' else (53,88,82),(122,59,34),accent,(91,72,36),(74,40,24),(114,66,38),
            (70,65,57),(214,196,148),(52,45,37),(133,122,96),(25,22,18),(169,151,121)]
    def f(a,b):
        return np.asarray(Image.fromarray(rng.normal(size=(b,a)).astype('float32')).resize((256,256),Image.Resampling.BICUBIC))
    y,x=np.mgrid[:256,:256]
    base=Image.new('RGBA',(1536,1536),(77,41,31,255))
    reflect=Image.new('RGB',base.size)
    for k,col in enumerate(colors):
        small=f(256,256)
        cloud=f(8,9)
        d=f(41,38)
        grit=f(112,117)
        if k<18:
            cord=f(61,9)
            warp=x+f(7,9)*6.+1.57*d+2.44*f(17,5)
            g=5*np.sin(warp*.71)+7*cord+10.*np.sin(warp*.24)
            ridges=g if k in (SINEW,GORE,SUET,TOOTH) else .25*g+8.*np.sin(y*.23+cloud*1.5+.36*d)
            a=col+(4*small+14*cloud+d*5+grit*4+ridges)[:,:,None]*[1,.88,.7]
            if k==TOOTH:
                a=mix(a,[104,32,17],1.09-y*.008+.093*cord+.07*cloud)
                a=mix(a,[255,241,194],.29+.52*(y/256)**3+.11*d+.072*cord)
            elif k not in (MAW,THROAT):
                a=mix(a,[65,6,39],1.14*(f(6,7)*.41+.23*d+.12*grit-.38))
                a=mix(a,[237,195,158],.32*(cloud+d*.7+grit*.63-1.6))
            if k in (FOLD,BRINE):
                # X runs across the roll. Narrow ochre rim and radiating ribs.
                u=x/256
                band=y+2.36*d+cloud*4.1+9*np.sin(u*5.1+y*.095)
                ribs=np.sin(band*.355+.31*np.cos(u*13))
                a+=((8*ribs-15*(.5+.5*ribs)**8+7*cloud+3*grit)*np.sin(np.pi*u))[...,None]
                a=mix(a,[69,9,25],.87*(abs(u-.5)*2.)**3+.14*cloud)
                if k==FOLD:
                    a=mix(a,[213,149,95],np.exp(-((u-.52+.012*cloud)/.197)**2)*(.73+.16*d+.14*grit))
                    a=mix(a,[97,54,44],np.clip(.47-u*1.41,0,1))
            if k==SOLE:a+=(13*np.cos(.29*y+cloud*.81)-12*np.sin(x*.15)**8)[...,None]
            if k in (SKIN,MARBLE):
                line=.11*y+.46*np.cos(x*.04)+.16*cloud+.061*d
                a+=((.5+.5*np.cos(line))**6*-26+8*np.cos(line+.8)+10*cloud)[...,None]
                a=mix(a,[87,19,52],.22*cloud+.21*cord+.08*grit-.04)
                a=mix(a,[251,164,126],.39*(.5+.5*np.cos(1.5+line))**4+.09*d)
            if k==GUM:a+=(-18*(.5+.5*np.sin(x*.67+.49*cloud))**4+9*np.sin(y*.46))[...,None]
            if k in (MAW,THROAT):a*=.75
            im=byte(a)
            pen=ImageDraw.Draw(im,'RGBA')
            if k not in (TOOTH,MAW,THROAT,SOLE,FOLD):
                def vessels(x,y,angle,depth,n):
                    for j in range(n):
                        angle+=rng.uniform(-.49,.49)
                        X=x+6*cos(angle)
                        Y=y+6*sin(angle)
                        pen.line([x,y,X,Y],(68,9,34,int(152*(1-j/n)**.47)),depth+1)
                        if depth and rng.random()<.234:vessels(X,Y,angle+rng.uniform(.45,1.32)*(-1)**j,depth-1,n//2)
                        x,y=X,Y
                for i in range(16 if k in (MARBLE,SKIN,FLESH) else 7):vessels(rng.uniform(0,256),rng.uniform(0,256),rng.uniform(0,6.3),2,21)
            for i in range(15 if k in (TOOTH,MAW,THROAT) else 121):
                p=rng.integers(0,256,2)
                r=rng.uniform(.4,3.7)
                pen.ellipse([*p,*(p+[r,r*1.3])],(92,6,9,int(rng.integers(35,139))))
                if k in (FOLD,BRINE,GLAND,SKIN,FLESH,MARBLE):
                    u,v=p
                    pen.arc((u-1,v-1,u+r+1,v+r*1.3+1),54,157,(255,207,165,107),width=1)
            if k in (SKIN,MARBLE):
                seam=np.asarray(im,dtype=float).copy()
                for dim in (0,1):
                    arr=np.swapaxes(seam,dim,0)
                    for i in range(12):
                        left,right=arr[11+i],arr[244-i]
                        t=.5*(1-i/12)**2
                        left[:],right[:]=(1-t)*left+t*right,(1-t)*right+t*left
                    arr[:11]=arr[11]
                    arr[245:]=arr[244]
                im=byte(seam)
        else:
            oxide=.66*cloud+.41*d+.26*grit+small*.12
            score=f(8,150)*7+13*np.cos(.045*x+.078*y)+6*small+6*d
            if k in (BLACK,LEATHER,GREASE):score*=.46
            if k==WOOD:score+=21*np.sin(y*.71+f(5,12)*3)
            if k==TARNISH:
                strand=(x-11)*2*np.pi*3/234+(y-11)*2*np.pi*8/234
                score+=22*np.sin(strand)+7*np.sin(5*strand)+5*np.sin(strand*9)
                score-=23*(.5+.5*np.cos(strand))**4
            edge=np.minimum.reduce([x,y,255-x,255-y])
            if k==LEATHER:score+=f(39,174)*6.-32*np.exp(-((edge-17)/4.)**2)
            if k in (TEAM,PAINT,BLUED,IRON,BRASS):
                oxide+=(.58+grit*.17)*np.exp(-((edge-14)/13)**2)
                score+=24*np.exp(-((edge-13)/3)**2)-16*np.exp(-((edge-28)/7)**2)
            if k in (BRASS,COPPER):score+=12*np.cos(np.hypot(x-128,y-128)*1.22)
            a=col+score[...,None]+cloud[...,None]*6
            if k not in (GAUGE,BLACK,GREASE,BAND,CASE,LEATHER,WOOD,TARNISH):
                rust=[131,58,20]+(cloud*15+grit*9+small*11)[...,None]
                a=mix(a,rust,(oxide-(1.33 if k in (STEEL,BRASS,COPPER) else .94))*2.6)
                a=mix(a,[211,198,166],(oxide-1.42)*1.6)
            im=byte(a)
            pen=ImageDraw.Draw(im,'RGBA')
            for _ in range(26 if k in (WOOD,LEATHER,CASE,TARNISH,GAUGE) else 99):
                u,v=rng.integers(0,256,2)
                pen.line([u,v,u+rng.uniform(4,64),v+rng.uniform(-9,8)],(251,237,198,int(rng.integers(18,73))),1)
            if k==CASE:
                # Axial UV. A crimped copper point, brass case, dark steel
                # link and stepped foot share a single tile at every LOD.
                t=(y-11.)/234.
                u=(x-11.)/234.
                gloss=16*np.cos(2*pi*(2.*u+.07))+6*np.cos(2*pi*(6.*u+.04))
                age=6*cloud+5*d+4*grit+6*small
                brass=np.array([219,156,64])+(gloss+age)[...,None]
                copper=np.array([184,73,32])+(gloss+age*.57)[...,None]
                metal=np.array([41,53,58])+(10*np.cos(u*4*pi)+age*.45)[...,None]
                base_color=mix(brass,metal,((t>.32)&(t<.51)).astype(float))
                base_color=mix(base_color,copper,(t>.71).astype(float))
                for v,light,w in [(.036,34,.02),(.084,-72,.015),(.111,43,.012),(.29,-55,.012),(.331,62,.013),(.499,57,.011),(.52,-36,.012),(.638,38,.018),(.702,-65,.012),(.729,38,.018),(.911,-38,.012)]:
                    base_color+=(light*np.exp(-((t-v)/w)**2))[...,None]
                im=byte(base_color)
                # A repeating identification stripe gives the eye a reference
                # as the otherwise similar rounds pass through the guides.
                stripe=mix(base_color,[135,21,15]+(.55*age)[...,None],((t>.777)&(t<.95)).astype(float))
                stripe=mix(stripe,[239,216,161]+(.41*age)[...,None],((t>.747)&(t<.79)).astype(float))
                stripe=mix(stripe,[107,21,14]+(.57*age)[...,None],((t>.126)&(t<.20)).astype(float))
            if k==BAND:im=byte(stripe)
            if k==PRIMER:
                r=np.hypot(x-128,y-128)/112.
                a=np.arctan2(y-128,x-128)
                val=13*np.sin(a*3.)+21*np.sin(r*104.)*.21+9*grit+5*d
                blank=np.array([215,146,53])+(val+19*(1.-r))[...,None]
                blank=mix(blank,[58,36,24],((r<.48)&(r>.31)).astype(float))
                blank=mix(blank,[166,167,145],(r<=.31).astype(float))
                blank=mix(blank,[77,36,14],((r>.83)&(r<.91)).astype(float)*.76)
                blank=mix(blank,[87,46,16],((r>.56)&(r<.74)&(np.cos(a*12)>.6)).astype(float)*.87)
                im=byte(blank)
            if k==GAUGE:
                # Cream manometer card. The bezel and pointer are modeled separately.
                try:
                    numerals=ImageFont.truetype('arialbd.ttf',19)
                    smalltype=ImageFont.truetype('arialbd.ttf',17)
                except OSError:
                    numerals=ImageFont.load_default(size=19)
                    smalltype=ImageFont.load_default(size=17)
                pen.arc((27,27,229,229),-39,44,(168,36,19),9)
                for j in range(41):
                    t=2.34+j*4.745/40
                    x0,y0=cos(t),sin(t)
                    a=76 if j%5==0 else 88
                    pen.line([128+x0*a,128+y0*a,128+x0*100,128+y0*100],
                             (28,24,21) if j<28 else (132,13,6),5 if j%5==0 else 3)
                    if j%10==0:
                        pen.text((128+x0*61,128+y0*61),str(j*2),font=numerals,anchor='mm',fill=(30,24,23))
                pen.text((128,171),'PSI',font=smalltype,anchor='mm',fill=(48,33,25))
                pen.line((111,184,145,184),(107,28,24),width=3)
        xy=(k%6*256,k//6*256)
        base.paste(im,xy)
        if k in (BRASS,STEEL,TOOTH,SUET,GAUGE,CASE,PRIMER,BAND):
            reflect.paste(byte(np.asarray(im)*(.105 if k==GAUGE else .059)),xy)
    return base.resize((1024,1024),Image.Resampling.LANCZOS),reflect.resize((512,512),Image.Resampling.LANCZOS)



def surface_map(diffuse):
    """glTF green roughness and blue metalness. Oxide breaks up exposed metal."""
    a=np.array(diffuse.convert('RGB').resize((512,512)),float)/255.
    rough=np.array([.43,.62,.29,.32,.46,.31,.34,.27,.52,.31,.29,.37,.245,.38,.39,.36,.35,.53,
                    .61,.32,.36,.58,.31,.38,.54,.74,.48,.43,.72,.56,.61,.23,.81,.49,.41,.58])
    metal=np.zeros(36)
    metal[[IRON,STEEL,BLUED,BLACK,BRASS,COPPER,PAINT,RUST,TEAM,TRIM,CASE,TARNISH,PRIMER,BAND]]=[.68,.81,.74,.31,.76,.71,.26,.32,.25,.66,.7,.75,.75,.69]
    y,x=np.mgrid[0:512,0:512]
    index=(x*6//512)+6*(y*6//512)
    m=metal[index]
    oxide=np.clip(3*(a[:,:,0]-a[:,:,1]-.08),0.,1.)*(m>.4)*(index!=BRASS)*(index!=COPPER)
    r=rough[index]+.21*oxide+.10*(.5-a.mean(axis=2))
    return byte(255*np.stack((np.ones_like(r),r,m*(1-.71*oxide)),axis=2))
