"""Physically-constrained AFC model: loop gain G removes G x (pilot error),
leaving (1-G) of the downlink Doppler.  BFO = up + G*pil + (1-G)*dwn + B."""
import numpy as np, json
from scipy.optimize import minimize
from model import *
from fit2 import SS,pbto
import bfo as _b
BUR=geodetic_to_ecef(53.3506,6.2764,5.0)
recs=json.load(open('rchannel.json'))
KLr,KLv=ac_state_from_track(2.7456,101.7072,21.,0.,0.)

def terms(t,r,v,vh=None):
    sr,sv=SS(t)
    vh = v if vh is None else vh
    ua=-(F_UP/C)*rdot(sr,sv,r,v); uc=+(F_UP/C)*rdot(_b.SAT_NOM,np.zeros(3),r,vh)
    pil=(1.6e9/C)*rdot(sr,sv,BUR,np.zeros(3))
    dwn=-(3615.15e6/C)*rdot(sr,sv,GES,np.zeros(3))
    return ua+uc,pil,dwn

GATE=[(x['t'],x['bfo'],*terms(x['t'],KLr,KLv)) for x in recs
      if x['bfo'] is not None and 16*3600+30<x['t']<16*3600+720]
CRU=[]
for x in recs:
    if x['bfo'] is None or not (17*3600+360<x['t']<17*3600+480): continue
    dt=(17*3600+1231)-x['t']; gs=471*0.514444
    la,lo=great_circle(6.93,103.59,205,gs*dt); r,v=ac_state_from_track(la,lo,10668.,gs,25)
    CRU.append((x['t'],x['bfo'],*terms(x['t'],r,v)))
T19=ARCS[0]['t']
SG=3.0

def chi2(lat19,mode="GC",alt=10668.,ret=False):
    lon19=arc_longitude(T19,ARCS[0]['bto'],lat19,alt)
    if lon19 is None: return (1e9,None) if ret else 1e9
    def obj(p):
        trk,gs_kt,B,G=p; gs=gs_kt*0.514444; s=0.0
        for t,o,uu,pil,dwn in GATE+CRU: s+=((uu+G*pil+(1-G)*dwn+B-o)/SG)**2
        pts=propagate(lat19,lon19,trk,gs,[a['t'] for a in ARCS]+[ARC7['t']],T19,mode,alt)
        for a,(la,lo,tk) in zip(ARCS+[ARC7],pts):
            s+=((pbto(a['t'],geodetic_to_ecef(la,lo,alt))-a['bto'])/SIG_BTO)**2
        for a,(la,lo,tk) in zip(ARCS,pts[:5]):
            r,v=ac_state_from_track(la,lo,alt,gs,tk); uu,pil,dwn=terms(a['t'],r,v)
            s+=((uu+G*pil+(1-G)*dwn+B-a['bfo'])/SG)**2
        return s
    best=None
    for tk in (175,185,195):
        for G0 in (0.5,0.8,1.0):
            r=minimize(obj,[tk,480,140.,G0],method='Nelder-Mead',
                       options=dict(maxiter=20000,maxfev=20000,fatol=1e-9))
            if best is None or r.fun<best.fun: best=r
    if ret: return best.fun,(lon19,*best.x)
    return best.fun
