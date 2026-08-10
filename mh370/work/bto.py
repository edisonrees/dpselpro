"""BTO -> ping-arc geometry, with empirical bias calibration."""
import numpy as np, json
from geo import *

TLE1='1 23839U 96020A   14051.60789082  .00000000  00000-0  10000-3 0  2439'
TLE2='2 23839   1.6051  73.2647 0005692 249.1870 111.3398  1.00270961 65511'
SAT = Sat(TLE1, TLE2)

# Inmarsat Perth Land Earth Station (IOR feeder link), Western Australia
GES_LAT, GES_LON, GES_H = -31.8047, 115.8869, 50.0
GES = geodetic_to_ecef(GES_LAT, GES_LON, GES_H)

# Kuala Lumpur International Airport, gate C1 area
KLIA_LAT, KLIA_LON, KLIA_H = 2.7456, 101.7072, 21.0

def hms(s):
    h=int(s//3600)%24; m=int(s%3600//60); sec=s%60
    return f"{h:02d}:{m:02d}:{sec:05.2f}"

def d_sat_ges(t):
    r,_ = SAT.state(t)
    return np.linalg.norm(r - GES)

def bto_model(t, ac_ecef, bias_s):
    """Predicted BTO (microseconds) for aircraft at ac_ecef at time t."""
    r,_ = SAT.state(t)
    d1 = np.linalg.norm(r - ac_ecef)
    d2 = np.linalg.norm(r - GES)
    return (2.0*(d1+d2)/C + bias_s)*1e6

def range_from_bto(t, bto_us, bias_s):
    """Satellite->aircraft slant range (m) implied by a BTO measurement."""
    return C*(bto_us*1e-6 - bias_s)/2.0 - d_sat_ges(t)

def arc_latlon(t, bto_us, bias_s, alt_m=10668.0, lats=None):
    """Ping arc: for each latitude, the longitude where slant range matches."""
    if lats is None: lats = np.arange(-60., 40., 0.25)
    target = range_from_bto(t, bto_us, bias_s)
    r,_ = SAT.state(t)
    sat_lat, sat_lon, _ = ecef_to_geodetic(r)
    out=[]
    for la in lats:
        # solve for lon offset from sub-satellite longitude (symmetric; take both)
        f = lambda dlon: np.linalg.norm(r - geodetic_to_ecef(la, sat_lon+dlon, alt_m)) - target
        lo, hi = 0.0, 80.0
        if f(lo)*f(hi) > 0:   # no crossing at this latitude
            continue
        for _ in range(80):
            mid=(lo+hi)/2
            if f(lo)*f(mid)<=0: hi=mid
            else: lo=mid
        dlon=(lo+hi)/2
        out.append((la, sat_lon+dlon, sat_lon-dlon))
    return np.array(out), target

if __name__ == "__main__":
    recs = json.load(open('rchannel.json'))
    # ---- calibrate bias on the 16:00-16:07 gate data (aircraft stationary at KLIA)
    gate = [r for r in recs if r['bto'] and r['t'] < 16*3600+8*60]
    ac = geodetic_to_ecef(KLIA_LAT, KLIA_LON, KLIA_H)
    resid = []
    for r in gate:
        rr,_ = SAT.state(r['t'])
        d1 = np.linalg.norm(rr-ac); d2 = np.linalg.norm(rr-GES)
        resid.append(r['bto']*1e-6 - 2*(d1+d2)/C)
    bias = float(np.mean(resid))
    print(f"n_gate={len(gate)}  calibrated BTO bias = {bias*1e6:,.1f} us   "
          f"(scatter {np.std(resid)*1e6:.1f} us)")
    print(f"Ashton et al. published bias           = -495,679.0 us")
    print(f"difference                             = {bias*1e6+495679:,.1f} us "
          f"= {C*abs(bias*1e6+495679)*1e-6/2/1000:.2f} km of range\n")
    # residuals of gate fit
    pred=[bto_model(r['t'],ac,bias) for r in gate]
    err=[p-r['bto'] for p,r in zip(pred,gate)]
    print(f"gate fit residuals: mean {np.mean(err):+.1f} us  sd {np.std(err):.1f} us  "
          f"max|e| {max(abs(e) for e in err):.1f} us")
    np.save('bias.npy', bias)
