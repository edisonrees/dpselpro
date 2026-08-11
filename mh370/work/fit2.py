"""Definitive trajectory fit: NW leg -> final major turn -> cruise to the 7th arc."""
import numpy as np
from scipy.optimize import minimize
from model import *
import bfo as _b

_cache={}
def SS(t):
    k=round(t,3)
    if k not in _cache: _cache[k]=_b.sat_state(t)
    return _cache[k]

T22=18*3600+22*60+12.0; RF=(6.5777,96.3409); GSPRE=500*0.514444; TRKPRE=296.0
BUR=geodetic_to_ecef(53.3506,6.2764,5.0)

def pterm(t):
    sr,sv=SS(t); return (1.6e9/C)*rdot(sr,sv,BUR,np.zeros(3))
def pbto(t,r):
    sr,_=SS(t); return (2*(np.linalg.norm(sr-r)+np.linalg.norm(sr-GES))/C+BTO_BIAS)*1e6
def pbfo_nb(t,r,v):
    sr,sv=SS(t)
    return -(F_UP/C)*rdot(sr,sv,r,v) + (F_UP/C)*rdot(_b.SAT_NOM,np.zeros(3),r,v) + pterm(t)

BTO_OBS=[(18*3600+25*60+27.421,12520),(18*3600+27*60+3.905,12560),(18*3600+27*60+4.405,12520),
         (18*3600+27*60+8.404,12520),(18*3600+28*60+5.904,12500),(18*3600+28*60+14.904,12480)] + \
        [(a['t'],a['bto']) for a in ARCS] + [(ARC7['t'],ARC7['bto'])]
BFO_R=[(18*3600+28*60+5.904,144),(18*3600+28*60+14.904,143)]+[(a['t'],a['bfo']) for a in ARCS]
BFO_C=[(18*3600+40*60+0.0,88.0),(23*3600+14*60+30.0,218.0)]

def state(t,tt,gs,trk,mode,alt):
    if t<=tt:
        la,lo=great_circle(*RF,TRKPRE,GSPRE*(t-T22)); return la,lo,TRKPRE,GSPRE
    la0,lo0=great_circle(*RF,TRKPRE,GSPRE*(tt-T22))
    la,lo,tk=propagate(la0,lo0,trk,gs,[t],tt,mode,alt)[0]
    return la,lo,tk,gs

def resid(p,mode="GC",alt=10668.):
    tt,gs_kt,trk,B,BC=p; gs=gs_kt*0.514444; out=[]
    for t,o in BTO_OBS:
        la,lo,tk,g=state(t,tt,gs,trk,mode,alt)
        out.append((pbto(t,geodetic_to_ecef(la,lo,alt))-o)/SIG_BTO)
    for t,o in BFO_R:
        la,lo,tk,g=state(t,tt,gs,trk,mode,alt)
        r,v=ac_state_from_track(la,lo,alt,g,tk); out.append((pbfo_nb(t,r,v)+B-o)/SIG_BFO)
    for t,o in BFO_C:
        la,lo,tk,g=state(t,tt,gs,trk,mode,alt)
        r,v=ac_state_from_track(la,lo,alt,g,tk); out.append((pbfo_nb(t,r,v)+BC-o)/SIG_BFO)
    return np.array(out)

def fit(mode="GC",alt=10668.,seeds=None):
    best=None
    seeds=seeds or [(T22+dt,gs,tk) for dt in (60,300,700,1000) for gs in (460,490,510) for tk in (170,180,190,200)]
    for tt,gs,tk in seeds:
        r=minimize(lambda p: float(np.sum(resid(p,mode,alt)**2)),[tt,gs,tk,145.,90.],
                   method='Nelder-Mead',options=dict(maxiter=8000,maxfev=8000,fatol=1e-9,xatol=1e-5))
        if best is None or r.fun<best.fun: best=r
    return best
