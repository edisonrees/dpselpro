"""End-of-flight analysis: vertical rates from the 00:19 BFO pair."""
import numpy as np
from model import *
from fit2 import SS
import bfo as _b
BUR=geodetic_to_ecef(53.3506,6.2764,5.0)

def bfo_full(t, lat, lon, alt, gs, trk, vs):
    """Correct model: AES pre-compensation uses HORIZONTAL velocity only."""
    r,v_h = ac_state_from_track(lat,lon,alt,gs,trk,0.0)      # horizontal only
    la,lo = np.deg2rad(lat), np.deg2rad(lon)
    up = np.array([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)])
    v_full = v_h + vs*up
    sr,sv = SS(t)
    ua = -(F_UP/C)*rdot(sr,sv,r,v_full)                      # actual: full velocity
    uc = +(F_UP/C)*rdot(_b.SAT_NOM,np.zeros(3),r,v_h)        # compensation: horizontal
    pil= (1.6e9/C)*rdot(sr,sv,BUR,np.zeros(3))
    return ua+uc+pil

def dbfo_dvs(t, lat, lon, alt=10668., gs=240., trk=190.):
    a=bfo_full(t,lat,lon,alt,gs,trk,0.0); b=bfo_full(t,lat,lon,alt,gs,trk,1.0)
    return b-a
