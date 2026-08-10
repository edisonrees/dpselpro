"""Core geodesy / ephemeris / SATCOM geometry for MH370 reconstruction."""
import numpy as np
from sgp4.api import Satrec, WGS84 as SGP4_WGS84
from datetime import datetime, timezone, timedelta

C = 299792458.0            # m/s
A_WGS84 = 6378137.0
F_WGS84 = 1/298.257223563
B_WGS84 = A_WGS84*(1-F_WGS84)
E2 = F_WGS84*(2-F_WGS84)
OMEGA_E = 7.2921150e-5     # rad/s earth rotation

EPOCH = datetime(2014,3,7,0,0,0,tzinfo=timezone.utc)

def t2dt(t):   # seconds since 2014-03-07T00:00Z -> datetime
    return EPOCH + timedelta(seconds=float(t))

def jd_from_dt(dt):
    y,m = dt.year, dt.month
    d = dt.day
    if m<=2: y-=1; m+=12
    A = y//100; B = 2-A+A//4
    jd0 = int(365.25*(y+4716))+int(30.6001*(m+1))+d+B-1524.5
    frac = (dt.hour*3600+dt.minute*60+dt.second+dt.microsecond*1e-6)/86400.0
    return jd0, frac

def gmst_rad(jd, fr):
    """Greenwich Mean Sidereal Time (IAU 1982), radians."""
    tut1 = ((jd - 2451545.0) + fr) / 36525.0
    g = 67310.54841 + (876600.0*3600 + 8640184.812866)*tut1 \
        + 0.093104*tut1**2 - 6.2e-6*tut1**3          # seconds
    g = (g % 86400.0)/240.0                           # -> degrees
    return np.deg2rad(g % 360.0)

def teme_to_ecef(r_teme, v_teme, jd, fr):
    """Rotate TEME -> ECEF (ignoring polar motion, <1m for our purposes)."""
    th = gmst_rad(jd, fr)
    c,s = np.cos(th), np.sin(th)
    R = np.array([[ c, s, 0],[-s, c, 0],[0,0,1]])
    r = R @ r_teme
    v = R @ v_teme - np.cross([0,0,OMEGA_E], r)
    return r, v

def geodetic_to_ecef(lat_deg, lon_deg, h_m=0.0):
    lat = np.deg2rad(lat_deg); lon = np.deg2rad(lon_deg)
    N = A_WGS84/np.sqrt(1-E2*np.sin(lat)**2)
    x = (N+h_m)*np.cos(lat)*np.cos(lon)
    y = (N+h_m)*np.cos(lat)*np.sin(lon)
    z = (N*(1-E2)+h_m)*np.sin(lat)
    return np.array([x,y,z])

def ecef_to_geodetic(r):
    x,y,z = r
    lon = np.arctan2(y,x)
    p = np.hypot(x,y)
    lat = np.arctan2(z, p*(1-E2))
    for _ in range(8):
        N = A_WGS84/np.sqrt(1-E2*np.sin(lat)**2)
        h = p/np.cos(lat) - N
        lat = np.arctan2(z, p*(1-E2*N/(N+h)))
    N = A_WGS84/np.sqrt(1-E2*np.sin(lat)**2)
    h = p/np.cos(lat) - N
    return np.rad2deg(lat), np.rad2deg(lon), h

class Sat:
    """Inmarsat-3F1 ephemeris via SGP4, in ECEF metres."""
    def __init__(self, l1, l2, dlon_deg=0.0, dt_shift_s=0.0):
        self.s = Satrec.twoline2rv(l1, l2, SGP4_WGS84)
        self.dlon = np.deg2rad(dlon_deg)   # empirical longitude correction
        self.dt = dt_shift_s
    def state(self, t):
        """t = seconds since 2014-03-07T00:00Z. Returns (r_ecef, v_ecef) in m, m/s."""
        dt = t2dt(t + self.dt)
        jd, fr = jd_from_dt(dt)
        e, r, v = self.s.sgp4(jd, fr)
        if e != 0: raise RuntimeError(f"sgp4 error {e}")
        r = np.array(r)*1000.0; v = np.array(v)*1000.0
        r, v = teme_to_ecef(r, v, jd, fr)
        if self.dlon:
            c,s_ = np.cos(self.dlon), np.sin(self.dlon)
            R = np.array([[c,-s_,0],[s_,c,0],[0,0,1]])
            r = R@r; v = R@v
        return r, v

def great_circle(lat1, lon1, brg_deg, dist_m, R=6371008.8):
    """Direct geodesic (spherical) — returns lat2, lon2 in degrees."""
    p1 = np.deg2rad(lat1); l1 = np.deg2rad(lon1); b = np.deg2rad(brg_deg)
    d = dist_m/R
    p2 = np.arcsin(np.sin(p1)*np.cos(d)+np.cos(p1)*np.sin(d)*np.cos(b))
    l2 = l1 + np.arctan2(np.sin(b)*np.sin(d)*np.cos(p1), np.cos(d)-np.sin(p1)*np.sin(p2))
    return np.rad2deg(p2), (np.rad2deg(l2)+540)%360-180

def gc_dist_bear(lat1, lon1, lat2, lon2, R=6371008.8):
    p1,p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon2-lon1)
    dp = p2-p1
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    d = 2*R*np.arcsin(np.sqrt(a))
    b = np.degrees(np.arctan2(np.sin(dl)*np.cos(p2),
                              np.cos(p1)*np.sin(p2)-np.sin(p1)*np.cos(p2)*np.cos(dl)))
    return d, b%360
