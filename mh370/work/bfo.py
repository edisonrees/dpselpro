"""BFO forward model: uplink/downlink Doppler + AES pre-compensation + AFC."""
import numpy as np
from geo import *

TLE1='1 23839U 96020A   14051.60789082  .00000000  00000-0  10000-3 0  2439'
TLE2='2 23839   1.6051  73.2647 0005692 249.1870 111.3398  1.00270961 65511'
_base = Sat(TLE1,TLE2)
DLAT,DLON,DH = np.load('ephem_corr.npy')

def sat_state(t):
    """Ephemeris corrected to the ATSB/Inmarsat published anchor."""
    r,v=_base.state(t)
    n=np.linalg.norm(r); s=(n+DH)/n
    r=r*s; v=v*s
    a=np.deg2rad(DLON); c,si=np.cos(a),np.sin(a)
    Rz=np.array([[c,-si,0],[si,c,0],[0,0,1]])
    return Rz@r, Rz@v

GES = geodetic_to_ecef(-31.8047,115.8869,50.0)
# Nominal satellite position assumed by the AES Doppler pre-compensation:
# geostationary, zero inclination, at the satellite's nominal orbital slot.
NOM_LON = 64.5
R_GEO   = 42164200.0
SAT_NOM = np.array([R_GEO*np.cos(np.deg2rad(NOM_LON)), R_GEO*np.sin(np.deg2rad(NOM_LON)), 0.0])

F_UP   = 1646.6525e6   # L-band aircraft->satellite (R-channel)
F_DOWN = 3615.15e6     # C-band satellite->Perth GES feeder downlink

def rdot(r1, v1, r2, v2):
    """Range rate between two objects given ECEF pos/vel."""
    d = r1-r2; n=np.linalg.norm(d)
    return float(d@(v1-v2)/n)

def bfo_terms(t, ac_r, ac_v, f_up=F_UP, f_down=F_DOWN):
    """Return the physical BFO contributions (Hz) excluding constant bias."""
    sr, sv = sat_state(t)
    # actual uplink Doppler (aircraft transmit -> satellite)
    up_actual = -(f_up/C)*rdot(sr, sv, ac_r, ac_v)
    # AES pre-compensation: computed assuming a FIXED nominal geostationary satellite
    up_comp   = +(f_up/C)*rdot(SAT_NOM, np.zeros(3), ac_r, ac_v)
    # downlink Doppler satellite -> Perth GES
    down      = -(f_down/C)*rdot(sr, sv, GES, np.zeros(3))
    return up_actual, up_comp, down

def bfo_model(t, ac_r, ac_v, bias, k_afc=0.0, f_up=F_UP, f_down=F_DOWN):
    """k_afc = fraction of downlink Doppler left UNcompensated by the GES AFC."""
    ua, uc, dn = bfo_terms(t, ac_r, ac_v, f_up, f_down)
    return ua + uc + k_afc*dn + bias

def ac_state_from_track(lat, lon, alt, gs_mps, trk_deg, vs_mps=0.0):
    """Aircraft ECEF position & velocity from geodetic position + ground track."""
    r = geodetic_to_ecef(lat, lon, alt)
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    # local ENU basis
    e = np.array([-np.sin(lo), np.cos(lo), 0.0])
    n = np.array([-np.sin(la)*np.cos(lo), -np.sin(la)*np.sin(lo), np.cos(la)])
    u = np.array([ np.cos(la)*np.cos(lo),  np.cos(la)*np.sin(lo), np.sin(la)])
    trk = np.deg2rad(trk_deg)
    v = gs_mps*(np.sin(trk)*e + np.cos(trk)*n) + vs_mps*u
    return r, v
