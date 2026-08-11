import numpy as np, urllib.request, json, math, time
from model import *
def depth(lat,lon,retries=3):
    u=f"https://www.gmrt.org/services/PointServer?latitude={lat:.4f}&longitude={lon:.4f}&format=text"
    for i in range(retries):
        try:
            with urllib.request.urlopen(u,timeout=25) as r: return float(r.read().decode().strip())
        except Exception: time.sleep(1+i)
    return None
if __name__=="__main__":
    out=[]
    for lat in np.arange(-30.0,-42.01,-0.5):
        lon=arc_longitude(ARC7['t'],ARC7['bto'],float(lat))
        if lon is None: continue
        ds=[]
        for dlat,dlon in [(0,0),(0.12,0),(-0.12,0),(0,0.15),(0,-0.15),(0.08,0.1),(-0.08,-0.1)]:
            d=depth(lat+dlat,lon+dlon)
            if d is not None: ds.append(d)
        if not ds: continue
        out.append(dict(lat=float(lat),lon=lon,depth=ds[0],mean=float(np.mean(ds)),
                        rough=float(np.std(ds)),rng=float(max(ds)-min(ds))))
        print(f"{lat:6.1f} {lon:8.3f}  depth {ds[0]:7.0f} m   local mean {np.mean(ds):7.0f}  "
              f"relief(sd) {np.std(ds):6.0f} m   range {max(ds)-min(ds):6.0f} m", flush=True)
    json.dump(out,open('bathy.json','w'),indent=1)
