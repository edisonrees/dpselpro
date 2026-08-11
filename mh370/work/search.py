import numpy as np
from scipy.optimize import minimize
from model import *

t19 = ARCS[0]['t']

def start_on_arc(lat0):
    lo = arc_longitude(t19, ARCS[0]['bto'], lat0)
    return lo

def fit(lat0, mode="GC", use_bfo=True, x0=(220.0, 480.0)):
    lon0 = start_on_arc(lat0)
    if lon0 is None: return None
    def f(x):
        brg, gs_kt = x
        return chi2_path(lat0, lon0, brg%360, gs_kt*0.514444, mode=mode, use_bfo=use_bfo)
    best=None
    for b0 in range(0,360,30):
        r = minimize(f, [b0, x0[1]], method='Nelder-Mead',
                     options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000))
        if best is None or r.fun<best.fun: best=r
    return dict(lat0=lat0, lon0=lon0, brg=best.x[0]%360, gs_kt=best.x[1], chi2=best.fun)

if __name__=="__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv)>1 else "GC"
    ub = (len(sys.argv)<3 or sys.argv[2]!="btoonly")
    print(f"mode={mode}  use_bfo={ub}   (chi2 over 5 BTO + 5 BFO, sigma 30us / 3Hz)")
    print(f"{'lat19':>7} {'lon19':>8} {'brg':>7} {'GS kt':>7} {'chi2':>10}")
    res=[]
    for lat0 in np.arange(24,-27,-1.0):
        r=fit(float(lat0), mode=mode, use_bfo=ub)
        if r is None: continue
        res.append(r)
        print(f"{r['lat0']:7.1f} {r['lon0']:8.3f} {r['brg']:7.2f} {r['gs_kt']:7.1f} {r['chi2']:10.2f}")
    res.sort(key=lambda d:d['chi2'])
    print("\nBEST:")
    for r in res[:6]:
        print(f"  lat19={r['lat0']:6.1f} lon19={r['lon0']:8.3f} brg={r['brg']:6.2f} "
              f"GS={r['gs_kt']:6.1f} kt  chi2={r['chi2']:.2f}")
