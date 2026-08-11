"""Fit the whole post-radar trajectory: NW leg -> turn -> cruise to the 7th arc."""
import numpy as np
from scipy.optimize import minimize
from model import *

T22 = 18*3600+22*60+12.0
RF  = (6.5777, 96.3409)          # last primary radar fix (Safety Investigation Report)
GS_PRE = 500*0.514444            # ground speed on the NW leg
TRK_PRE= 296.0

OBS = [dict(name="18:28", t=18*3600+28*60+14.904, bto=12480, bfo=143, kind='R'),
       dict(name="18:40", t=18*3600+40*60+ 0.0,   bto=None,  bfo=88,  kind='C'),
       *[dict(**a, kind='R') for a in ARCS],
       dict(name="23:14", t=23*3600+14*60+30.0,   bto=None,  bfo=218, kind='C'),
       dict(**ARC7, kind='R')]

def path_state(t, t_turn, gs, trk, mode, alt=10668.):
    """Aircraft (lat,lon,track) at time t: NW leg until t_turn, then cruise."""
    if t <= t_turn:
        la,lo = great_circle(*RF, TRK_PRE, GS_PRE*(t-T22))
        return la,lo,TRK_PRE,GS_PRE
    la0,lo0 = great_circle(*RF, TRK_PRE, GS_PRE*(t_turn-T22))
    pts = propagate(la0,lo0,trk,gs,[t],t_turn,mode,alt)
    la,lo,tk = pts[0]
    return la,lo,tk,gs

def residuals(p, mode="GC", bC=None, alt=10668.):
    t_turn, gs_kt, trk, B = p[:4]
    gs=gs_kt*0.514444
    bC = B if bC is None else bC
    out=[]
    for o in OBS:
        la,lo,tk,g = path_state(o['t'], t_turn, gs, trk, mode, alt)
        r,v = ac_state_from_track(la,lo,alt,g,tk)
        if o['bto'] is not None:
            out.append((predict_bto(o['t'],r)-o['bto'])/SIG_BTO)
        ua,uc,_ = bfo_terms(o['t'],r,v)
        pf = ua+uc+pilot_term(o['t']) + (bC if o['kind']=='C' else B)
        out.append((pf-o['bfo'])/SIG_BFO)
    return np.array(out)

def fit(mode="GC", alt=10668.):
    best=None
    for tt in (18*3600+30*60, 18*3600+35*60, 18*3600+38*60):
        for trk0 in (170,180,190,200,210):
            for gs0 in (450,480,500):
                f=lambda p: float(np.sum(residuals(p,mode,alt=alt)**2))
                r=minimize(f,[tt,gs0,trk0,145.],method='Nelder-Mead',
                           options=dict(maxiter=20000,maxfev=20000,fatol=1e-10,xatol=1e-6))
                if best is None or r.fun<best.fun: best=r
    return best

if __name__=="__main__":
    import sys
    for mode in ("GC","CTT"):
        for alt_ft,alt in ((35000,10668.),(39000,11887.),(30000,9144.)):
            b=fit(mode,alt)
            tt,gs,trk,B=b.x
            la,lo,_,_=path_state(ARC7['t'],tt,gs*0.514444,trk,mode,alt)
            la6,lo6,_,_=path_state(ARCS[-1]['t'],tt,gs*0.514444,trk,mode,alt)
            n=len(residuals(b.x,mode,alt=alt))
            print(f"mode={mode:4s} FL{alt_ft//100:3d} | turn {int(tt//3600)%24:02d}:{int(tt%3600//60):02d} "
                  f"GS={gs:5.1f}kt trk={trk:6.2f} B={B:6.1f} | chi2={b.fun:7.2f}/{n} dof "
                  f"| 00:11 {la6:7.3f},{lo6:7.3f} | 7th arc {la:7.3f},{lo:7.3f}")
