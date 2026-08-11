import numpy as np, json
from scipy.optimize import minimize, brentq
from fit4 import *
from model import *
GSPRE=490*0.514444
def turn_solve(lat0,lon0,trk,gs,mode,alt):
    """Time at which the back-projected cruise leg is exactly GSPRE*(t-T22) from the radar fix."""
    def g(t):
        la,lo,_=propagate(lat0,lon0,trk,gs,[t],T19,mode,alt)[0]
        d,_=gc_dist_bear(*RFX,la,lo)
        return d - GSPRE*(t-T22)
    lo_,hi_=T22+60., T19-60.
    try:
        if g(lo_)*g(hi_)>0: return None,None,None
        tt=brentq(g,lo_,hi_,xtol=0.5)
    except Exception: return None,None,None
    la,lo,_=propagate(lat0,lon0,trk,gs,[tt],T19,mode,alt)[0]
    _,brg=gc_dist_bear(*RFX,la,lo)
    return tt,(la,lo),brg
if __name__=="__main__":
    import sys
    mode=sys.argv[1] if len(sys.argv)>1 else "GC"
    alt=float(sys.argv[2]) if len(sys.argv)>2 else 10668.
    out=[]; seed=[184.,480.,161.,151.]
    print(f"mode={mode} alt={alt:.0f}m")
    print(f"{'lat19':>6} {'lon19':>7} {'trk':>7} {'GS':>6} {'B':>6} {'chi2':>7} {'turn UTC':>9} {'turn pos':>15} {'preT':>5} {'7th arc':>17}")
    for lat0 in np.arange(6.0,-8.01,-0.5):
        lon0=arc_longitude(T19,ARCS[0]['bto'],float(lat0))
        if lon0 is None: continue
        best=None
        for s in (seed,[170.,470.,160.,150.],[195.,500.,165.,155.]):
            r=minimize(lambda p: float(np.sum(resid(p,mode,alt,float(lat0))**2)),s,
                       method='Nelder-Mead',options=dict(maxiter=5000,maxfev=5000,fatol=1e-9))
            if best is None or r.fun<best.fun: best=r
        seed=list(best.x); trk,gs,B,BC=best.x
        tt,tp,brg=turn_solve(float(lat0),lon0,trk,gs*0.514444,mode,alt)
        p7=propagate(float(lat0),lon0,trk,gs*0.514444,[ARC7['t']],T19,mode,alt)[0]
        ts=f"{int(tt//3600)%24:02d}:{int(tt%3600//60):02d}:{int(tt%60):02d}" if tt else "  none"
        ok = (tt is not None and 18*3600+28*60+14 <= tt <= 18*3600+39*60+55)
        out.append(dict(lat19=float(lat0),lon19=lon0,trk=trk,gs=gs,B=B,BC=BC,chi2=best.fun,
                        t_turn=tt,turn=tp,pre_trk=brg,lat7=p7[0],lon7=p7[1],feasible=bool(ok)))
        print(f"{lat0:6.1f} {lon0:7.2f} {trk:7.2f} {gs:6.1f} {B:6.1f} {best.fun:7.2f} {ts:>9} "
              f"{(f'{tp[0]:6.2f},{tp[1]:6.2f}' if tp else '     -   '):>15} {brg if brg else 0:5.0f} "
              f"{p7[0]:8.3f},{p7[1]:7.3f} {'<== FEASIBLE' if ok else ''}")
    json.dump(out,open(f'scan_{mode}_{int(alt)}.json','w'),indent=1)
