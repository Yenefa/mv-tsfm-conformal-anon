import os
HARNESS = r'''
import math, random, bisect, statistics
from collections import deque

def q_sorted(srt, p):
    n = len(srt)
    if n == 0: return 0.0
    if n == 1: return srt[0]
    x = p*(n-1); i = int(x); f = x - i
    if i >= n-1: return srt[-1]
    return srt[i]*(1-f) + srt[i+1]*f

def t3(rng):
    """Student-t, df=3, scaled to unit variance."""
    while True:
        g = rng.gauss(0,1)
        c = rng.gauss(0,1)**2 + rng.gauss(0,1)**2 + rng.gauss(0,1)**2
        if c > 1e-9: return g/math.sqrt(c)

class World:
    """SMD-inspired generator: D=38, 10 constant (zero-IQR) channels,
    28 active channels in 4 correlated blocks (rho), one block heavy-tailed (t3),
    heterogeneous per-channel scales."""
    def __init__(self, D=38, n_const=10, rho=0.7, seed=0, heavy_blocks=(2,), const_glitch=None):
        self.D=D; self.nc=n_const; self.rho=rho
        self.nb=4; self.bsz=(D-n_const)//4
        self.rng=random.Random(seed)
        self.heavy=set(heavy_blocks)
        self.sig=[0.3,1.0,3.0]
        self.cs=[0.0]*D
        for d in range(n_const, D):
            self.cs[d]=self.sig[(d-n_const)%3]
        self.const_glitch = const_glitch  # (prob, size) rare benign glitches on constant channels
    def step(self):
        rng=self.rng; D=self.D; nc=self.nc
        z=[rng.gauss(0,1) for _ in range(self.nb)]
        r=[0.0]*D
        sr=math.sqrt(self.rho); s1=math.sqrt(1-self.rho)
        for d in range(nc,D):
            b=(d-nc)//self.bsz
            e=t3(rng) if b in self.heavy else rng.gauss(0,1)
            r[d]=self.cs[d]*(sr*z[b]+s1*e)
        if self.const_glitch:
            p,size = self.const_glitch
            for d in range(nc):
                if rng.random() < p: r[d] = size
        return r

class Win:
    __slots__=('N','vals','srt','tot')
    def __init__(self,N):
        self.N=N; self.vals=deque(); self.srt=[]; self.tot=0.0
    def push(self,v):
        if len(self.vals)==self.N:
            old=self.vals.popleft(); self.tot-=old
            i=bisect.bisect_left(self.srt,old); del self.srt[i]
        self.vals.append(v); self.tot+=v
        bisect.insort(self.srt,v)
    def stats(self,s):
        srt=self.srt; n=len(srt)
        if n==0:
            return dict(n=0,u=1.0,n_gt=0,n_eq=0,q90=0.0,iqr=0.0,mean=0.0,mx=0.0,med=0.0)
        ge=n-bisect.bisect_left(srt,s)
        gt=n-bisect.bisect_right(srt,s)
        return dict(n=n,u=(ge+1)/(n+1),n_gt=gt,n_eq=ge-gt,
                    q90=q_sorted(srt,0.90), iqr=q_sorted(srt,0.75)-q_sorted(srt,0.25),
                    mean=self.tot/n, mx=srt[-1], med=q_sorted(srt,0.5))

class OC:
    """Sliding-window online conformal: threshold = conformal (1-alpha) order statistic."""
    def __init__(self,N,alpha):
        self.N=N; self.a=alpha; self.buf=[]; self.dq=deque()
    def thr(self,alpha=None):
        a=self.a if alpha is None else alpha
        n=len(self.buf)
        if n<60: return float('inf')
        k=min(n, math.ceil((n+1)*(1-a)))
        return self.buf[k-1]
    def push(self,A):
        if len(self.dq)==self.N:
            old=self.dq.popleft(); i=bisect.bisect_left(self.buf,old); del self.buf[i]
        self.dq.append(A); bisect.insort(self.buf,A)

AGGS=['bonf_det','bonf_rand','fisher_chi','fisher','cct','maxraw','l2raw','maxz',
      'maxrank','topk3','rex_lit','rex_iqr','rex_mean','rex_max','rex_log']

def chi2_95(nu):
    # Wilson-Hilferty approximation to the 0.95 chi-square quantile
    z=1.6448536269514722
    return nu*(1-2/(9*nu)+z*math.sqrt(2/(9*nu)))**3

def compute_aggs(st, s, D, floor, tau, rng, alpha, ktop=3):
    minU=1e9; minUr=1e9; fisher=0.0; cct=0.0; maxraw=0.0; l2=0.0; maxz=-1e18
    maxrank=0.0; ranks=[]; r_lit=0.0; r_iqr=0.0; r_mean=0.0; r_max=0.0; r_log=0.0
    for d in range(D):
        x=st[d]; sd=s[d]; u=x['u']; n=x['n']
        if u<minU: minU=u
        V=rng.random()
        ur=(x['n_gt']+V*(x['n_eq']+1))/(n+1) if n>0 else 1.0
        if ur<minUr: minUr=ur
        fisher += -2.0*math.log(u)
        uc=min(max(u,1e-6),1-1e-6)
        cct += (1.0/D)*math.tan((0.5-uc)*math.pi)
        if sd>maxraw: maxraw=sd
        l2 += sd*sd
        zz=(sd-x['med'])/(x['iqr']+floor)
        if zz>maxz: maxz=zz
        base=-math.log(u)
        if base>maxrank: maxrank=base
        ranks.append(base)
        e=max(0.0,(sd-x['q90'])/(x['iqr']+1e-8))
        if base+e>r_lit: r_lit=base+e
        e=min(tau, max(0.0,(sd-x['q90'])/(x['iqr']+floor)))
        if base+e>r_iqr: r_iqr=base+e
        e=min(tau, max(0.0,(sd-x['q90'])/(x['mean']+floor)))
        if base+e>r_mean: r_mean=base+e
        e=min(tau, max(0.0,(sd-x['mx'])/(x['mean']+floor)))
        if base+e>r_max: r_max=base+e
        e=math.log1p(max(0.0,(sd-x['mx'])/(x['mean']+floor)))
        if base+e>r_log: r_log=base+e
    ranks.sort(reverse=True)
    topk=sum(ranks[:ktop])/ktop
    return dict(maxrank=maxrank, topk3=topk, fisher=fisher, cct=cct, maxraw=maxraw,
                l2raw=math.sqrt(l2), maxz=maxz, rex_lit=r_lit, rex_iqr=r_iqr,
                rex_mean=r_mean, rex_max=r_max, rex_log=r_log,
                _minU=minU, _minUr=minUr)

def run(world, anom, T=4000, Nch=64, Nsys=256, alpha=0.05, kappa=0.1, tau=1e9,
        mode='oc', gate=False, gate_max=10**9, freeze_on=None, gamma=0.02,
        warm=None, seed=7, aggs=None, capture=None):
    D=world.D
    aggs = aggs or AGGS
    wins=[Win(Nch) for _ in range(D)]
    ocs={a:OC(Nsys,alpha) for a in aggs if a not in ('bonf_det','bonf_rand','fisher_chi')}
    rng=random.Random(seed)
    if warm is None: warm=Nch+Nsys+20
    far={a:0 for a in aggs}; rec={a:0 for a in aggs}; nnull=0; nanom=0
    alpha_t={a:alpha for a in ocs}; since={a:0 for a in ocs}
    ser={a:[] for a in (capture or [])}
    chi=chi2_95(2*D)
    for t in range(T):
        r=world.step()
        a=anom.get(t)
        if a is not None:
            for (d,m) in a: r[d]+=m
        s=[abs(x) for x in r]
        st=[wins[d].stats(s[d]) for d in range(D)]
        means=[x['mean'] for x in st]
        nz=[m for m in means if m>1e-12]
        pool=statistics.median(nz) if nz else 1e-12
        floor=max(1e-8, kappa*pool)
        A=compute_aggs(st,s,D,floor,tau,rng,alpha)
        al={}
        for name in aggs:
            if name=='bonf_det': al[name]= A['_minU'] <= alpha/D
            elif name=='bonf_rand': al[name]= A['_minUr'] <= alpha/D
            elif name=='fisher_chi': al[name]= A['fisher'] > chi
            else:
                oc=ocs[name]
                th=oc.thr(alpha_t[name] if mode=='aci' else None)
                al[name]= A[name] > th
        if t>=warm:
            if a is None:
                nnull+=1
                for name in aggs:
                    if al[name]: far[name]+=1
            else:
                nanom+=1
                for name in aggs:
                    if al[name]: rec[name]+=1
        for name in (capture or []):
            ser[name].append((t, a is not None, al[name], A[name],
                              ocs[name].thr(alpha_t[name] if mode=='aci' else None) if name in ocs else None))
        # ---- updates ----
        if mode=='aci':
            for name in ocs:
                err=1.0 if al[name] else 0.0
                alpha_t[name]=min(1.0,max(0.0,alpha_t[name]+gamma*(alpha-err)))
        for name in ocs:
            upd=True
            if gate:
                if al[name] and since[name]<gate_max:
                    upd=False; since[name]+=1
                else:
                    since[name]=0
            if upd: ocs[name].push(A[name])
        frozen = (freeze_on is not None and al.get(freeze_on, False))
        if not frozen:
            for d in range(D): wins[d].push(s[d])
    out=dict(far={k:far[k]/max(1,nnull) for k in aggs},
             rec={k:rec[k]/max(1,nanom) for k in aggs},
             nnull=nnull, nanom=nanom, alpha_t=alpha_t)
    if capture: out['ser']=ser
    return out
'''
open('/tmp/harness.py','w').write(HARNESS)
print('written', os.path.getsize('/tmp/harness.py'))
