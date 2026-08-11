"""Unified BTO+BFO forward model and flight-path reconstruction for MH370."""
import numpy as np
from geo import *
from bfo import sat_state, GES, SAT_NOM, F_UP, rdot, ac_state_from_track, bfo_terms

BURUM  = geodetic_to_ecef(53.3506, 6.2764, 5.0)
F_PILOT= 1.6e9
BTO_BIAS = -495699.0e-6      # s, self-calibrated on 44 gate samples (KLIA, stationary)
BFO_BIAS = 134.1             # Hz, self-calibrated on gate + cruise (sd 1.8 Hz)
SIG_BTO  = 30.0              # us  (measured scatter at the gate)
SIG_BFO  = 3.0               # Hz  (measured 1.8, inflated for model error)

# ---- measurements (from the raw Inmarsat signalling logs) -------------------
# t = seconds since 2014-03-07T00:00:00Z ; BTO corrected for R600 channel bias
ARCS = [
    dict(name="19:41", t=19*3600+41*60+ 2.906, bto=11500, bfo=111),
    dict(name="20:41", t=20*3600+41*60+ 4.904, bto=11740, bfo=141),
    dict(name="21:41", t=21*3600+41*60+26.905, bto=12780, bfo=168),
    dict(name="22:41", t=22*3600+41*60+21.906, bto=14540, bfo=204),
    dict(name="00:11", t=24*3600+10*60+59.928, bto=18040, bfo=252),
]
ARC7 = dict(name="00:19", t=24*3600+19*60+29.416, bto=18400, bfo=182)   # 23000-4600
ARC7b= dict(name="00:19:37", t=24*3600+19*60+37.443, bto=18410, bfo=-2) # 49660-4*7812.5

def pilot_term(t):
    sr,sv = sat_state(t)
    return (F_PILOT/C)*rdot(sr,sv,BURUM,np.zeros(3))

def predict_bto(t, ac_r):
    sr,_ = sat_state(t)
    return (2.0*(np.linalg.norm(sr-ac_r)+np.linalg.norm(sr-GES))/C + BTO_BIAS)*1e6

def predict_bfo(t, ac_r, ac_v):
    ua,uc,_ = bfo_terms(t, ac_r, ac_v)
    return ua + uc + pilot_term(t) + BFO_BIAS

def slant_range_for_bto(t, bto_us):
    sr,_ = sat_state(t)
    return C*(bto_us*1e-6 - BTO_BIAS)/2.0 - np.linalg.norm(sr-GES)

def arc_longitude(t, bto_us, lat, alt=10668.0, east=True):
    """Longitude where the ping arc for this BTO crosses a given latitude."""
    target = slant_range_for_bto(t, bto_us)
    sr,_ = sat_state(t); _,slon,_ = ecef_to_geodetic(sr)
    f = lambda dl: np.linalg.norm(sr-geodetic_to_ecef(lat, slon+dl, alt))-target
    lo,hi = 0.0, 85.0
    if f(lo)*f(hi) > 0: return None
    for _ in range(90):
        m=(lo+hi)/2
        if f(lo)*f(m)<=0: hi=m
        else: lo=m
    dl=(lo+hi)/2
    return slon+dl if east else slon-dl

# ---- path propagation -------------------------------------------------------
R_E = 6371008.8

def propagate(lat0, lon0, brg0, gs, times, t0, mode="GC", alt=10668.0):
    """Return list of (lat, lon, track) at each time. mode: GC (great circle) or
    CTT (constant true track / rhumb line)."""
    out=[]
    for t in times:
        d = gs*(t-t0)
        if mode=="GC":
            lat,lon = great_circle(lat0, lon0, brg0, d)
            # instantaneous track at that point along the same great circle
            la2,lo2 = great_circle(lat0, lon0, brg0, d+1000.0)
            _,trk = gc_dist_bear(lat,lon,la2,lo2)
        else:  # rhumb line, constant true track
            trk = brg0
            b = np.deg2rad(brg0); dr = d/R_E
            p1 = np.deg2rad(lat0)
            p2 = p1 + dr*np.cos(b)
            dpsi = np.log(np.tan(np.pi/4+p2/2)/np.tan(np.pi/4+p1/2))
            q = dr*np.cos(b)/dpsi if abs(dpsi)>1e-12 else np.cos(p1)
            l2 = np.deg2rad(lon0) + dr*np.sin(b)/q
            lat,lon = np.rad2deg(p2), (np.rad2deg(l2)+540)%360-180
        out.append((lat,lon,trk))
    return out

def chi2_path(lat0, lon0, brg0, gs, mode="GC", alt=10668.0, arcs=ARCS, t0=None,
              use_bfo=True, ret=False):
    t0 = t0 if t0 is not None else arcs[0]['t']
    times=[a['t'] for a in arcs]
    pts = propagate(lat0, lon0, brg0, gs, times, t0, mode, alt)
    chi=0.0; rows=[]
    for a,(la,lo,trk) in zip(arcs,pts):
        r,v = ac_state_from_track(la,lo,alt,gs,trk)
        pb  = predict_bto(a['t'], r)
        chi += ((pb-a['bto'])/SIG_BTO)**2
        pf=None
        if use_bfo:
            pf = predict_bfo(a['t'], r, v)
            chi += ((pf-a['bfo'])/SIG_BFO)**2
        rows.append((a['name'],la,lo,trk,pb,a['bto'],pf,a['bfo']))
    return (chi,rows) if ret else chi
