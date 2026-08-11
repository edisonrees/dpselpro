"""Fit the post-turn cruise leg to the 6 BTO arcs + 5 BFO + the 18:40/23:14 calls."""
import numpy as np
from scipy.optimize import minimize
from fit2 import SS,pterm,pbto,pbfo_nb
from model import *
T19=ARCS[0]['t']; RFX=(6.5777,96.3409); T22=18*3600+22*60+12.0
BTOO=[(a['t'],a['bto']) for a in ARCS]+[(ARC7['t'],ARC7['bto'])]
BFOO=[(a['t'],a['bfo']) for a in ARCS]
BFOC=[(18*3600+40*60+0.0,88.0),(23*3600+14*60+30.0,218.0)]

def resid(p,mode,alt,lat0):
    trk,gs_kt,B,BC=p; gs=gs_kt*0.514444
    lon0=arc_longitude(T19,ARCS[0]['bto'],lat0,alt)
    if lon0 is None: return np.full(13,1e3)
    out=[]
    pts=propagate(lat0,lon0,trk,gs,[t for t,_ in BTOO],T19,mode,alt)
    for (t,o),(la,lo,tk) in zip(BTOO,pts):
        out.append((pbto(t,geodetic_to_ecef(la,lo,alt))-o)/SIG_BTO)
    pts=propagate(lat0,lon0,trk,gs,[t for t,_ in BFOO],T19,mode,alt)
    for (t,o),(la,lo,tk) in zip(BFOO,pts):
        r,v=ac_state_from_track(la,lo,alt,gs,tk); out.append((pbfo_nb(t,r,v)+B-o)/SIG_BFO)
    pts=propagate(lat0,lon0,trk,gs,[t for t,_ in BFOC],T19,mode,alt)
    for (t,o),(la,lo,tk) in zip(BFOC,pts):
        r,v=ac_state_from_track(la,lo,alt,gs,tk); out.append((pbfo_nb(t,r,v)+BC-o)/SIG_BFO)
    return np.array(out)

def solve(lat0,mode="GC",alt=10668.):
    best=None
    for tk in (170,180,190,200,210):
        for gs in (455,485,515):
            r=minimize(lambda p: float(np.sum(resid(p,mode,alt,lat0)**2)),[tk,gs,155.,152.],
                       method='Nelder-Mead',options=dict(maxiter=6000,maxfev=6000,fatol=1e-9))
            if best is None or r.fun<best.fun: best=r
    return best

def turn_feasibility(lat0,lon0,trk,gs,mode,alt):
    """Back-propagate the cruise leg; find where it is at 18:40 and the speed needed
    to get there from the 18:22 radar fix."""
    t40=18*3600+40*60
    la,lo,tk=propagate(lat0,lon0,trk,gs,[t40],T19,mode,alt)[0]
    d,brg=gc_dist_bear(*RFX,la,lo)
    return la,lo,d/1852.0,brg,d/(t40-T22)/0.514444
