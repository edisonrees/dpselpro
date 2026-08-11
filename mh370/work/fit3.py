"""Fit the southbound cruise leg directly, anchored on the 18:25 ping arc."""
import numpy as np
from scipy.optimize import minimize
from fit2 import (SS,pterm,pbto,pbfo_nb,BTO_OBS,BFO_R,BFO_C,state as _st)
from model import *
import bfo as _b

T25=18*3600+25*60+27.421; BTO25=12520
def arc25_lon(lat):
    return arc_longitude(T25,BTO25,lat,alt=10668.)

def leg(p,mode,alt,times):
    lat0,trk,gs_kt=p[0],p[1],p[2]
    lon0=arc25_lon(lat0)
    if lon0 is None: return None
    return propagate(lat0,lon0,trk,gs_kt*0.514444,times,T25,mode,alt),lon0

def resid(p,mode="GC",alt=10668.,drift=False):
    lat0,trk,gs_kt,B,BC=p[:5]; B1=p[5] if drift else 0.0
    gs=gs_kt*0.514444
    lon0=arc25_lon(lat0)
    if lon0 is None: return np.full(21,1e3)
    out=[]
    tb=[t for t,_ in BTO_OBS]; pts=propagate(lat0,lon0,trk,gs,tb,T25,mode,alt)
    for (t,o),(la,lo,tk) in zip(BTO_OBS,pts):
        out.append((pbto(t,geodetic_to_ecef(la,lo,alt))-o)/SIG_BTO)
    tf=[t for t,_ in BFO_R]; pts=propagate(lat0,lon0,trk,gs,tf,T25,mode,alt)
    for (t,o),(la,lo,tk) in zip(BFO_R,pts):
        r,v=ac_state_from_track(la,lo,alt,gs,tk)
        out.append((pbfo_nb(t,r,v)+B+B1*(t-T25)/3600.0-o)/SIG_BFO)
    tc=[t for t,_ in BFO_C]; pts=propagate(lat0,lon0,trk,gs,tc,T25,mode,alt)
    for (t,o),(la,lo,tk) in zip(BFO_C,pts):
        r,v=ac_state_from_track(la,lo,alt,gs,tk)
        out.append((pbfo_nb(t,r,v)+BC+B1*(t-T25)/3600.0-o)/SIG_BFO)
    return np.array(out)

def fit(mode="GC",alt=10668.,drift=False):
    best=None
    x0extra=[0.0] if drift else []
    for lat0 in (7.0,6.0,5.0,4.0):
        for tk in (170,180,190,200):
            for gs in (460,485,510):
                p0=[lat0,tk,gs,150.,150.]+x0extra
                r=minimize(lambda p: float(np.sum(resid(p,mode,alt,drift)**2)),p0,
                           method='Nelder-Mead',options=dict(maxiter=20000,maxfev=20000,fatol=1e-9,xatol=1e-6))
                if best is None or r.fun<best.fun: best=r
    return best
