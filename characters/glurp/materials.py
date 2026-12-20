"""Hand-painted chartreuse glaze, cloudy ivory and a pair of black glass beads."""
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from geometry import LIME, LOBE, NEAR_ARM, RECTS, GUM, DROP, FLANK, WHITE, PUPIL, PEARL, PALATE, THROAT, TONGUE
from geometry import RUBY, GLASS

NAME=Path(__file__).resolve().parent.name
NUMBER=71
ROOT='models/players/'+NAME+'/'
SKINS={'default':(159,197,22),'red':(220,52,28),'blue':(32,124,221)}

def pixels(image,fmt='TGA'):
    buf=BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()

def saturate(v):
    return np.clip(v,0,1)

def mix(color,tint,amount):
    return color+(np.asarray(tint)-color)*saturate(amount)[...,None]

def rest_points(surface,w,h):
    # Recover the position on the high resolution sculpt for each texel.
    # The smaller meshes sample the same coat of paint.
    p,rows=surface
    m,n=p.shape[:2]
    s=np.linspace(0,n,w)
    t=np.interp(np.linspace(0,1,h),rows,np.arange(m))
    i=s.astype(int)
    j=np.minimum(t.astype(int),m-2)
    pieces=(1-(s-i))[None,:,None]*p[:,i%n]+(s-i)[None,:,None]*p[:,(i+1)%n]
    return pieces[j]+(t-j)[:,None,None]*(pieces[j+1]-pieces[j])

def glaze(tile,base,pts,grain,wash,bristle):
    from design import ANGLE,ELEVATION
    x,y,z=pts.transpose(2,0,1)
    a,b=np.radians([ANGLE,ELEVATION])
    u=375+17.6*(np.cos(a)*y-np.sin(a)*x)
    depth=x*np.cos(a)+y*np.sin(a)
    v=546-17.6*(np.cos(b)*z-np.sin(b)*depth)
    def fade(x):
        x=saturate(x)
        return x*x*(3-2*x)
    def dot(cx,cy,wx,wy):
        return np.exp(-((u-cx)/wx)**2-((v-cy)/wy)**2)
    # A thin yellow-green topcoat over a forest green primer. Faint grooves
    # parallel the brushwork and cool scuffs cut across the shoulders.
    pigment=base.copy()
    wet=(.87+.09*fade(x/7.)+.075*np.sin(.29*z+.25*x)+.039*wash)
    color=wet[...,None]*pigment+(2.14*grain+1.25*bristle)[...,None]*[1,.85,.48]
    primer=base*.21+[0,7,5]
    dark=[19,31,12]
    lines=[]
    if tile==LIME:
        # The folded cheek, lip recesses and eye sockets receive light
        # from the current pose. Keep the small physical marks in the paint.
        lines=[(2.4,1,[(243,222),(248,226),(249,235),(253,236),(261,232)]),
               (1.2,.43,[(150,281),(155,313),(168,338),(183,356)]),
               (1.8,.4,[(168,275),(172,317),(187,349)]),
               (1.9,.36,[(187,271),(195,319),(201,326)]),
               (2.1,.81,[(376,236),(390,234),(421,236)]),
               (1.15,.38,[(401,237),(403,247),(406,258)]),
               (3.5,.82,[(381,249),(389,255),(383,259)]),
               (1.94,.85,[(372,461),(395,469),(407,461)]),
               (1.15,.34,[(230,473),(233,483),(238,503)]),
               (1.13,.42,[(207,517),(207,534),(213,551)]),
               (1.46,.53,[(271,514),(278,538),(293,545)]),
               (1.8,.77,[(125,432),(131,447),(149,455)]),
               (1.3,.35,[(285,379),(291,391),(299,397)])]
    if tile==FLANK:
        color*=1-(.65*fade((z+6)/10)*fade((x+7)/9)+.26*fade((-z-21)/3))[...,None]
        color=mix(color,primer,.62*fade((-x-10)/8)*fade((z+22)/10))
        color=mix(color,primer,fade((x-1)/4)*.56*dot(368,640,86,75))
        lines=[(1.37,.65,[(244,687),(284,701),(332,726)]),
               (1.27,.51,[(252,718),(302,739),(338,762)]),
               (1.53,.5,[(248,737),(274,754),(322,777)]),
               (1.63,.84,[(498,734),(531,739),(566,745)]),
               (1.62,.77,[(520,756),(538,757),(565,761)]),
               (2.14,.87,[(473,792),(495,793),(519,801)]),
               (1.22,.74,[(390,824),(428,836),(465,843)]),
               (2.12,.93,[(433,889),(430,904),(436,923),(442,968)]),
               (2.4,.78,[(227,861),(239,870)]),(2.6,.96,[(168,893),(179,899)]),
               (2.2,.78,[(230,899),(256,921),(267,942)]),
               (1.63,.84,[(151,922),(182,931),(226,949),(242,955)]),
               (3.4,.82,[(628,890),(649,908)])]
    if tile in (LOBE,NEAR_ARM):
        color*=1-(.26*fade((z+3.2)/4.7))[...,None]
        if tile==NEAR_ARM:
            chip=dot(469,562,22,29)+.69*dot(490,581,12,28)+.55*dot(452,538,16,18)
            color=mix(color,[53,71,46],fade(1.3*chip+wash*.31+.064*grain-.54)*.88)
            lines=[(2.83,.84,[(438,528),(451,532),(463,547),(488,568),(493,595)]),
                   (3.25,.91,[(471,579),(482,581),(494,596)]),
                   (3.17,.95,[(387,717),(361,733),(350,757),(342,765)]),
                   (1.62,.67,[(398,763),(375,784),(356,791)]),
                   (1.14,.58,[(410,710),(439,680),(460,654)]),
                   (1.27,.48,[(327,807),(316,833),(309,862)])]
        else:
            lines=[(1.7,.61,[(113,691),(124,704),(146,705)]),(1.8,.7,[(187,591),(177,611)])]
    for width,opacity,line in lines:
        # Taper both ends and shade the lip of each incision separately.
        ax,ay=np.min(line,0)-8
        bx,by=np.max(line,0)+8
        mask=(u>ax)&(u<bx)&(v>ay)&(v<by)&(depth>-2 if tile!=FLANK else True)
        if not mask.any():continue
        q=u[mask]+.31*wash[mask]
        r=v[mask]+.47*bristle[mask]
        for du,dv,target,weight in ((1.11,1.74,[237,244,142],.38),(0,0,dark,.84)):
            val=np.zeros(len(q))
            for j,((a,b),(c,d)) in enumerate(zip(line,line[1:])):
                f=saturate(((q-a-du)*(c-a)+(r-b-dv)*(d-b))/max((a-c)**2+(b-d)**2,1.))
                w=width*(.41+.77*np.sin(np.pi*(j+f)/(len(line)-1)))
                dist=np.hypot(q-du-a-f*(c-a),r-dv-b-f*(d-b))
                val=np.maximum(val,saturate((1.24+.78*w-dist)/2.28))
            val*=.83 if width>1.9 else .56
            color[mask]=mix(color[mask],target,opacity*weight*val)
    return color

def reservoir(tile,w,h):
    """Wrapped studio reflections and deep absorption in the red reservoir."""
    u,v=np.meshgrid(np.linspace(0,1,w),np.linspace(0,1,h))
    def band(x,center,width):
        return np.exp(-((x-center)/width)**2)
    def stripe(t,width):
        return band((u-t+.5)%1-.5,0,width)
    # Leave the middle of the cylinder clear. Narrow reflections follow
    # its length, splitting into shorter arcs around the two bevels.
    line=(.82*stripe(.135,.010)+.25*stripe(.164,.006)+.34*stripe(.347,.013)
          +.66*stripe(.64,.009)+.39*stripe(.833,.017)+.52*stripe(.922,.006))
    pools=.5+.5*np.cos(2*np.pi*(3*u+.315))
    if tile==RUBY:
        rgb=np.stack([np.interp(v,[0,.10,.17,.26,.31,.44,.585,.63,.656,.69,.73,.775,.92,1.],p)
                      for p in ([54,162,105,72,103,156,206,224,139,252,251,215,164,180],
                                [4,10,3,2,3,4,8,14,3,33,76,21,6,9],
                                [16,28,18,21,25,36,35,29,22,29,50,41,36,34])],axis=2)
        rgb*=(.74+.20*pools+.065*np.cos(4*np.pi*u-.5))[...,None]
        rgb[...,2]+=10.
        # Fade the angular variation before the centre of the fluid disk.
        rgb=mix(rgb,[155,7,29],saturate((v-.81)*6.7))
        rgb=mix(rgb,[255,188,159],line*(.17+.53*band(v,.24,.047)+.29*band(v,.69,.03)))
        glow=(.52+.48*pools)*(.35+.62*band(v,.56,.15)+.65*band(v,.71,.044))
        emissive=(glow*(1-.73*saturate((v-.74)*5.)))[...,None]*[48,3,6]
        alpha=np.full_like(u,255)
    else:
        rim=band(v,.62,.087)
        glint=(.66*band(v,.55,.019)+.75*band(v,.68,.024)+.28*band(v,.77,.023))
        striation=line*(.95-.69*band(v,.91,.18))
        rgb=np.full((h,w,3),[100.,94.,96.])
        rgb=mix(rgb,[44,27,35],.69*rim+.36*band(v,.09,.14))
        rgb=mix(rgb,[229,186,120],.51*band(v,.62,.041))
        rgb=mix(rgb,[238,247,246],.30*pools+striation+glint)
        alpha=np.minimum(242.,24+17*pools+140*rim+146*striation+78*glint)
        cap=saturate((v-.76)/.15)
        rgb=mix(rgb,[116,128,132],cap)
        alpha=alpha*(1-cap)+38*cap
        emissive=(striation+.29*glint)[...,None]*[76,76,69]
    return np.dstack([rgb,alpha]),emissive

def atlas(skin='default'):
    import design
    from geometry import Geometry
    model=Geometry(0)
    design.sculpt(model)
    base=np.array(SKINS[skin],float)
    diffuse=Image.new('RGBA',(1024,1024))
    light=Image.new('RGB',diffuse.size)
    rng=np.random.default_rng(1771)
    for tile,(u,v,tw,th) in enumerate(RECTS):
        w,h=tw-8,th-8
        if tile in (RUBY,GLASS):
            for im,field in zip((diffuse,light),reservoir(tile,w,h)):
                buf=np.pad(field,((4,4),(4,4),(0,0)),mode='edge')
                im.paste(Image.fromarray(np.clip(buf,0,255).astype('uint8')),(u,v))
            continue
        # Preserve the original noise sequence through the last skin tile.
        if tile==DROP:w=248
        def fleck(a,b):
            samples=rng.normal(size=(b,a)).astype('float32')
            return np.asarray(Image.fromarray(samples).resize((w,h),Image.Resampling.BICUBIC))
        grain=fleck(w,h)
        wash=fleck(14,11)+.38*fleck(26,22)+.21*fleck(69,47)
        bristle=fleck(w//2,12)
        if tile in (LIME,LOBE,FLANK,NEAR_ARM):
            pts=rest_points(model.surfaces[tile],w,h)
            rgb=glaze(tile,base,pts,grain,wash,bristle)
        elif tile in (GUM,DROP):
            rgb=base*(1.04 if tile==DROP else .94)+(6*wash+1.81*grain)[...,None]
        elif tile in (PALATE,TONGUE,THROAT):
            little=(2.56*grain+3.67*wash)[...,None]
            if tile==THROAT:
                rgb=np.array([24,12,18])+little*.45
            if tile==PALATE:
                pts=rest_points(model.surfaces[tile],w,h)
                x,y,z=pts.transpose(2,0,1)
                depth=np.linspace(0,1,h)[:,None]
                # The chartreuse enamel turns dusky violet behind the
                # teeth and falls off rapidly to a very dark throat.
                rgb=np.broadcast_to(np.array([109,61,70.]),(h,w,3))
                rgb=mix(rgb,[172,122,120],.85*np.exp(-((z-9.3)/2.63)**2))
                rgb=mix(rgb,base*.38,(1.-depth*6.6)**3)
                rgb=mix(rgb,[24,12,18],saturate((depth-.23)/.57)**.83)
                rgb+=little*.58
            if tile==TONGUE:
                pts=rest_points(model.surfaces[tile],w,h)
                x,y,z=pts.transpose(2,0,1)
                top=saturate((z-4.6)/3.4)
                rgb=np.broadcast_to([61.,27.,38.],(h,w,3))
                rgb=mix(rgb,[182,109,113],saturate((x-8.)/8.)*(.37+.63*top))
                # Subtle stippling and a central groove. Warm at the tip,
                # grey-mauve toward the shaded sides as in the sculpture.
                seam=np.exp(-((y-1.39-.14*np.sin(1.1*x))/.317)**2)*top
                rgb=mix(rgb,[103,54,64],.56*seam)
                rgb=mix(rgb,[182,151,147],.32*saturate(abs(y-1.4)/3.8))
                rgb+=little+((grain>1.38)*13*top)[...,None]
        else:
            pal={WHITE:[226,231,213],PUPIL:[30,33,31],PEARL:[255,255,248]}[tile]
            rgb=pal+(1.04*grain+2.81*wash)[...,None]
            if tile==PEARL: light.paste((186,202,201),(u,v,u+tw,v+th))
            if tile==WHITE:
                light.paste((11,12,12),(u,v,u+tw,v+th))
                # Cloudy blue flecks in the porcelain under the glaze.
                rgb=mix(rgb,[92,113,124],saturate((wash+.16*bristle-1.41)*.66)*.38)
        tex=Image.fromarray(np.clip(rgb,0,255).astype('uint8'))
        if tile in (LIME,FLANK,LOBE,NEAR_ARM,WHITE):
            d=ImageDraw.Draw(tex,'RGBA')
            for _ in range(w*h//2500):
                a,b=rng.uniform(0,w),rng.uniform(0,h)
                angle=rng.uniform(0,6.28)
                p=[(a,b)]
                for j in range(5):
                    angle+=rng.uniform(-.42,.41)
                    a+=2.12*np.cos(angle)
                    b+=3.1*np.sin(angle)
                    p.append((a,b))
                d.line([(a,b+1) for a,b in p],(255,255,234,33))
                d.line(p,((52,79,92) if tile==WHITE else (24,45,26))+(int(rng.integers(16,64)),))
        if tile in (LIME,FLANK):
            # Both cylindrical charts close on the same meridian.
            rgb=np.array(tex,dtype=float)
            band=10
            delta=.5*(rgb[:,:band]-rgb[:,:-band-1:-1])*np.linspace(1.,0.,band)[None,:,None]**2
            rgb[:,:band]-=delta
            rgb[:,:-band-1:-1]+=delta
            tex=Image.fromarray(rgb.astype('uint8'))
        if tile==DROP:tex=tex.resize((tw-8,h),Image.Resampling.LANCZOS)
        padding=np.pad(np.asarray(tex),((4,4),(4,4),(0,0)),mode='edge')
        diffuse.paste(Image.fromarray(padding),(u,v))
    # Give the two sides of the torso socket one continuous coat. Match
    # the first derivatives as well as the edge texels and repad both
    # charts so linear filtering doesn't bring back a dark outline.
    charts=np.array(diffuse)
    a=charts[4:508,4:508,:3].astype(float)
    b=charts[4:508,516:1020,:3].astype(float)
    width=24
    ramp=np.linspace(0,1,width)[:,None,None]
    ramp=ramp*ramp*(3-2*ramp)
    middle=(a[:5].mean(0)+b[-5:].mean(0))*.5
    for buf,off in [(a,0),(b[::-1],512)]:
        buf[:width]=middle*(1-ramp)+buf[:width]*ramp
        charts[:512,off:off+512,:3]=np.pad(buf if off==0 else buf[::-1],((4,4),(4,4),(0,0)),mode='edge')
    return Image.fromarray(charts),light.resize((512,512),Image.Resampling.LANCZOS)

def finish_map():
    # Roughness lives in the green channel. The darker crown of the eye
    # and the bare folds inside the mouth have different finishes.
    im=Image.new('RGB',(1024,1024))
    for tile,(x,y,w,h) in enumerate(RECTS):
        gloss={DROP:43,THROAT:187,PALATE:108,TONGUE:64,WHITE:63,PUPIL:31,PEARL:51,
               RUBY:36,GLASS:23}
        im.paste((255,gloss.get(tile,70),0),(x,y,x+w,y+h))
    return im
