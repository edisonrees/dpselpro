import json, numpy as np
D=json.load(open('mapdata.json'))
LON0,LON1,LAT0,LAT1 = 74.0,109.0, 9.0,-45.0
W,H = 760, 980
def X(lon): return (lon-LON0)/(LON1-LON0)*W
def Y(lat): return (LAT0-lat)/(LAT0-LAT1)*H
def poly(pts,**kw):
    d=" ".join(f"{X(lo):.1f},{Y(la):.1f}" for la,lo in pts)
    a=" ".join(f'{k.replace("_","-")}="{v}"' for k,v in kw.items())
    return f'<polyline points="{d}" {a} />'
s=[]
s.append(f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Reconstructed flight path of MH370 with Inmarsat ping arcs over the southern Indian Ocean">')
s.append('<defs><linearGradient id="sea" x1="0" y1="0" x2="0" y2="1">'
         '<stop offset="0" stop-color="var(--sea-a)"/><stop offset="1" stop-color="var(--sea-b)"/></linearGradient></defs>')
s.append(f'<rect width="{W}" height="{H}" fill="url(#sea)"/>')
# graticule
for lon in range(75,110,5):
    s.append(f'<line x1="{X(lon):.1f}" y1="0" x2="{X(lon):.1f}" y2="{H}" stroke="var(--grid)" stroke-width="0.5"/>')
    s.append(f'<text x="{X(lon)+3:.1f}" y="14" class="gl">{lon}°E</text>')
for lat in range(5,-45,-5):
    s.append(f'<line x1="0" y1="{Y(lat):.1f}" x2="{W}" y2="{Y(lat):.1f}" stroke="var(--grid)" stroke-width="0.5"/>')
    s.append(f'<text x="4" y="{Y(lat)-4:.1f}" class="gl">{abs(lat)}°{"N" if lat>0 else "S"}</text>')
# searched bands along the 7th arc
arc7=[p for p in D['arcs'][-1]['pts']]
def arcseg(a,b):
    return [p for p in arc7 if b<=p[0]<=a]
def band(a,b,off,cls,label,ly):
    seg=arcseg(a,b)
    if len(seg)<2: return
    up=[(la,lo+off) for la,lo in seg]; dn=[(la,lo-off) for la,lo in reversed(seg)]
    d=" ".join(f"{X(lo):.1f},{Y(la):.1f}" for la,lo in up+dn)
    s.append(f'<polygon points="{d}" class="{cls}"/>')
band(-25,-36,0.45,'oi18','OI 2018',0)
band(-33,-36,0.62,'oi25','OI 2025-26',0)
band(-36,-39.3,0.45,'atsb','ATSB 2014-17',0)
# ping arcs
for i,a in enumerate(D['arcs']):
    s.append(poly(a['pts'],fill="none",stroke="var(--arc)",stroke_width="1.1",
                  stroke_dasharray=("" if a['name']=="00:19" else "4 3"),opacity=("1" if a['name']=="00:19" else "0.55")))
    p=a['pts'][0]
    s.append(f'<text x="{X(p[1])+4:.1f}" y="{Y(p[0])+4:.1f}" class="al">{a["name"]}</text>')
# reconstructed track
s.append(poly([(p[1],p[2]) for p in D['path']],fill="none",stroke="var(--mag)",stroke_width="2.4",stroke_linecap="round"))
# known track KLIA -> IGARI -> back across peninsula -> radar fix
known=[(2.75,101.71),(6.93,103.59),(6.80,103.35),(5.30,102.20),(5.35,100.30),(6.30,98.40),(6.58,96.34)]
s.append(poly(known,fill="none",stroke="var(--known)",stroke_width="1.8",stroke_dasharray="6 4"))
# turn gap: radar fix to start of reconstructed leg
s.append(poly([(6.58,96.34),(D['path'][0][1],D['path'][0][2])],fill="none",stroke="var(--known)",
              stroke_width="1.2",stroke_dasharray="2 4",opacity="0.8"))
def dot(la,lo,cls,label,dx=6,dy=4):
    s.append(f'<circle cx="{X(lo):.1f}" cy="{Y(la):.1f}" r="3.6" class="{cls}"/>')
    s.append(f'<text x="{X(lo)+dx:.1f}" y="{Y(la)+dy:.1f}" class="pl">{label}</text>')
dot(*D['klia'],'pt','KLIA  16:42')
dot(*D['igari'],'pt','IGARI  17:21')
dot(*D['radar'],'pt','Last radar  18:22')
# recommended box
b=D['band']
la_n,lo_n=b[0]; la_s,lo_s=b[-1]
box=[(la_n+0.15,lo_n+0.62),(la_s-0.15,lo_s+0.62),(la_s-0.15,lo_s-0.62),(la_n+0.15,lo_n-0.62)]
d=" ".join(f"{X(lo):.1f},{Y(la):.1f}" for la,lo in box)
s.append(f'<polygon points="{d}" class="rec"/>')
sol=D['solution']['arc7']
s.append(f'<circle cx="{X(sol[1]):.1f}" cy="{Y(sol[0]):.1f}" r="6" class="sol"/>')
s.append(f'<circle cx="{X(sol[1]):.1f}" cy="{Y(sol[0]):.1f}" r="12" class="solring"/>')
s.append(f'<text x="{X(sol[1])-10:.1f}" y="{Y(sol[0])+5:.1f}" class="sl" text-anchor="end">38.1°S 89.0°E</text>')
s.append('</svg>')
open('map.svg','w').write("\n".join(s))
print("map.svg written", len("\n".join(s)), "bytes")

# bathymetry profile
B=D['bathy']
w,h=760,200
lats=[x['lat'] for x in B]; dep=[x['mean'] for x in B]; ro=[x['rough'] for x in B]
lo,hi=min(lats),max(lats)
def bx(l): return (hi-l)/(hi-lo)*w
def by(d): return 20+( -d-1400)/(5000-1400)*(h-45)
t=[f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Seafloor depth and relief along the 7th arc">']
t.append(f'<rect width="{w}" height="{h}" fill="none"/>')
pts=" ".join(f"{bx(l):.1f},{by(d):.1f}" for l,d in zip(lats,dep))
t.append(f'<polygon points="0,{h-18} {pts} {w},{h-18}" fill="var(--sea-b)" opacity="0.55"/>')
t.append(f'<polyline points="{pts}" fill="none" stroke="var(--arc)" stroke-width="1.8"/>')
for l,d,r in zip(lats,dep,ro):
    t.append(f'<line x1="{bx(l):.1f}" y1="{by(d)-r/28:.1f}" x2="{bx(l):.1f}" y2="{by(d)+r/28:.1f}" stroke="var(--mag)" stroke-width="2.2" opacity="0.75"/>')
# recommended zone shading
t.append(f'<rect x="{bx(-36.89):.1f}" y="14" width="{bx(-38.44)-bx(-36.89):.1f}" height="{h-32}" fill="var(--mag)" opacity="0.10"/>')
for l in range(-30,-41,-2):
    t.append(f'<text x="{bx(l):.1f}" y="{h-4}" class="gl" text-anchor="middle">{abs(l)}°S</text>')
for d in (-2000,-3000,-4000,-5000):
    t.append(f'<line x1="0" y1="{by(d):.1f}" x2="{w}" y2="{by(d):.1f}" stroke="var(--grid)" stroke-width="0.5"/>')
    t.append(f'<text x="3" y="{by(d)-3:.1f}" class="gl">{abs(d)} m</text>')
t.append('</svg>')
open('bathy.svg','w').write("\n".join(t))
print("bathy.svg written")
