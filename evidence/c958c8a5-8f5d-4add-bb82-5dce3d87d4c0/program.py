import os
HARNESS = r'''
import math, random, bisect, statistics
from collections import deque

def q_sorted(srt,p):
    n=len(srt)
    if n==0: return 0.0
    if n==1: return srt[0]
    x=p*(n-1); i=int(x); f=x-i
    if i>=n-1: return srt[-1]
    return srt[i]*(1-f)+srt[i+1]*f

def t3(rng):
    while True:
        g=rng.gauss(0,1)
        c=rng.gauss(0,1)**2+rng.gauss(0,1)**2+rng.gauss(0,1)**2
        if c>1e-9: return g/math.sqrt(c)

class World:
    """SMD-inspired: D=38, n_const zero-IQR channels, 4 correlated blocks (rho),
    block 2 heavy-tailed (Student-t3, unit var), heterogeneous per-channel scales."""
    def __init__(self,D=38,n_const=10,rho=0.7,seed=0,heavy_blocks=(2,),const_glitch=None,const_jitter=0.0):
        self.D=D; self.nc=n_const; self.rho=rho
        self.nb=4; self.bsz=max(1,(D-n_const)//4)
        self.rng=random.Random(seed); self.heavy=set(heavy_blocks)
        self.sig=[0.3,1.0,3.0]; self.cs=[0.0]*D
        for d in range(n_const,D): self.cs[d]=self.sig[(d-n_const)%3]
        self.const_glitch=const_glitch; self.jitter=const_jitter
    def step(self):
        rng=self.rng; D=self.D; nc=self.nc
        z=[rng.gauss(0,1) for _ in range(self.nb)]
        r=[0.0]*D; sr=math.sqrt(self.rho); s1=math.sqrt(1-self.rho)
        for d in range(nc,D):
            b=min(self.nb-1,(d-nc)//self.bsz)
            e=t3(rng) if b in self.heavy else rng.gauss(0,1)
            r[d]=self.cs[d]*(sr*z[b]+s1*e)
        for d in range(nc):
            if self.jitter>0: r[d]=rng.uniform(-self.jitter,self.jitter)
            if self.const_glitch:
                p,size=self.const_glitch
                if rng.random()<p: r[d]=size
        return r

class Win:
    __slots__=('N','vals','srt','tot')
    def __init__(self,N): self.N=N; self.vals=deque(); self.srt=[]; self.tot=0.0
    def push(self,v):
        if len(self.vals)==self.N:
            old=self.vals.popleft(); self.tot-=old
            i=bisect.bisect_left(self.srt,old); del self.srt[i]
        self.vals.append(v); self.tot+=v; bisect.insort(self.srt,v)
    def med(self): return q_sorted(self.srt,0.5)
    def stats(self,s):
        srt=self.srt; n=len(srt)
        if n==0: return dict(n=0,u=1.0,n_gt=0,n_eq=0,q90=0.0,iqr=0.0,mean=0.0,mx=0.0,med=0.0)
        ge=n-bisect.bisect_left(srt,s); gt=n-bisect.bisect_right(srt,s)
        return dict(n=n,u=(ge+1)/(n+1),n_gt=gt,n_eq=ge-gt,q90=q_sorted(srt,0.90),
                    iqr=q_sorted(srt,0.75)-q_sorted(srt,0.25),mean=self.tot/n,mx=srt[-1],
                    med=q_sorted(srt,0.5))

class Chan:
    def __init__(self,Nch,L):
        self.rw=Win(Nch); self.sw=Win(Nch); self.lw=Win(L)
    def score(self,x):
        m=self.rw.med() if len(self.rw.srt)>0 else 0.0
        return abs(x-m)
    def push(self,x,s):
        self.rw.push(x); self.sw.push(s); self.lw.push(s)

class OC:
    def __init__(self,N,alpha): self.N=N; self.a=alpha; self.buf=[]; self.dq=deque()
    def thr(self,alpha=None):
        a=self.a if alpha is None else alpha; n=len(self.buf)
        if n<60: return float('inf')
        k=min(n,math.ceil((n+1)*(1-a)))
        return self.buf[k-1]
    def push(self,A):
        if len(self.dq)==self.N:
            old=self.dq.popleft(); i=bisect.bisect_left(self.buf,old); del self.buf[i]
        self.dq.append(A); bisect.insort(self.buf,A)

def chi2_95(nu):
    z=1.6448536269514722
    return nu*(1-2/(9*nu)+z*math.sqrt(2/(9*nu)))**3

AGGS=['bonf_det','bonf_rand','fisher_chi','fisher','cct','maxraw','l2raw','maxz',
      'maxrank','topk3','rex_lit','rex_pool','rex_long','rex_pool_cap','rex_long_cap','rex_log']

def compute_aggs(st,sc,LONG,D,floor_mode,kappa,tau,rng,eps=1e-8):
    minU=1e9; minUr=1e9; fisher=0.0; cct=0.0; maxraw=0.0; l2=0.0; maxz=-1e18
    maxrank=0.0; ranks=[]; r_lit=0.0; r_pool=0.0; r_long=0.0; r_pc=0.0; r_lc=0.0; r_log=0.0
    means=[x['mean'] for x in st]
    nz=[m for m in means if m>1e-12]
    pool=statistics.median(nz) if nz else 1e-12
    fpool=max(eps,kappa*pool)
    for d in range(D):
        x=st[d]; sd=sc[d]; u=x['u']; n=x['n']
        if u<minU: minU=u
        ur=(x['n_gt']+rng.random()*(x['n_eq']+1))/(n+1) if n>0 else 1.0
        if ur<minUr: minUr=ur
        fisher+=-2.0*math.log(u)
        uc=min(max(u,1e-6),1-1e-6)
        cct+=(1.0/D)*math.tan((0.5-uc)*math.pi)
        if sd>maxraw: maxraw=sd
        l2+=sd*sd
        zz=(sd-x['med'])/(x['iqr']+fpool)
        if zz>maxz: maxz=zz
        base=-math.log(u); ranks.append(base)
        if base>maxrank: maxrank=base
        num=max(0.0,sd-x['q90'])
        e_lit=num/(x['iqr']+eps)
        e_pool=num/(x['iqr']+fpool)
        ls=LONG[d]['q90']
        fl=max(eps,kappa*ls) if ls>0 else fpool
        e_long=num/(x['iqr']+fl)
        if base+e_lit>r_lit: r_lit=base+e_lit
        if base+e_pool>r_pool: r_pool=base+e_pool
        if base+e_long>r_long: r_long=base+e_long
        if base+min(tau,e_pool)>r_pc: r_pc=base+min(tau,e_pool)
        if base+min(tau,e_long)>r_lc: r_lc=base+min(tau,e_long)
        e_log=math.log1p(num/(x['mx']+fpool))
        if base+e_log>r_log: r_log=base+e_log
    ranks.sort(reverse=True)
    return dict(maxrank=maxrank,topk3=sum(ranks[:3])/3.0,fisher=fisher,cct=cct,maxraw=maxraw,
                l2raw=math.sqrt(l2),maxz=maxz,rex_lit=r_lit,rex_pool=r_pool,rex_long=r_long,
                rex_pool_cap=r_pc,rex_long_cap=r_lc,rex_log=r_log,_minU=minU,_minUr=minUr)

def make_anom(T,starts,L,k,mag,world,rng,const_chans=False):
    anom={}
    pool=list(range(world.D)) if const_chans else list(range(world.nc,world.D))
    for st in starts:
        ch=rng.sample(pool,min(k,len(pool)))
        for t in range(st,min(T,st+L)):
            anom[t]=[(d,mag*(world.cs[d] if world.cs[d]>0 else 1.0)) for d in ch]
    return anom

def run(world,anom,T=4000,Nch=64,Nsys=256,alpha=0.05,kappa=0.1,tau=10.0,L=512,
        mode='oc',gate=False,gate_max=10**9,freeze_aggs=None,gamma=0.02,warm=None,
        seed=7,aggs=None,capture=None):
    D=world.D; aggs=aggs or AGGS
    ch=[Chan(Nch,L) for _ in range(D)]
    ocs={a:OC(Nsys,alpha) for a in aggs if a not in ('bonf_det','bonf_rand','fisher_chi')}
    rng=random.Random(seed)
    if warm is None: warm=Nch+Nsys+40
    far={a:0 for a in aggs}; rec={a:0 for a in aggs}; nnull=0; nanom=0
    at={a:alpha for a in ocs}; since={a:0 for a in ocs}
    ser={a:[] for a in (capture or [])}; thrser={a:[] for a in ocs}
    chi=chi2_95(2*D); freeze_aggs=freeze_aggs or []
    for t in range(T):
        r=world.step(); a=anom.get(t)
        if a is not None:
            for (d,m) in a: r[d]+=m
        sc=[ch[d].score(r[d]) for d in range(D)]
        st=[ch[d].sw.stats(sc[d]) for d in range(D)]
        LONG=[ch[d].lw.stats(sc[d]) for d in range(D)]
        A=compute_aggs(st,sc,LONG,D,None,kappa,tau,rng)
        al={}
        for name in aggs:
            if name=='bonf_det': al[name]=A['_minU']<=alpha/D
            elif name=='bonf_rand': al[name]=A['_minUr']<=alpha/D
            elif name=='fisher_chi': al[name]=A['fisher']>chi
            else:
                th=ocs[name].thr(at[name] if mode=='aci' else None)
                al[name]=A[name]>th; thrser[name].append(th)
        if t>=warm:
            if a is None:
                nnull+=1
                for n_ in aggs:
                    if al[n_]: far[n_]+=1
            else:
                nanom+=1
                for n_ in aggs:
                    if al[n_]: rec[n_]+=1
        for n_ in (capture or []):
            ser[n_].append((t,a is not None,al[n_],A[n_]))
        if mode=='aci':
            for n_ in ocs:
                at[n_]=min(1.0,max(0.0,at[n_]+gamma*(alpha-(1.0 if al[n_] else 0.0))))
        for n_ in ocs:
            upd=True
            if gate:
                if al[n_] and since[n_]<gate_max: upd=False; since[n_]+=1
                else: since[n_]=0
            if upd: ocs[n_].push(A[n_])
        if not any(al.get(f,False) for f in freeze_aggs):
            for d in range(D): ch[d].push(r[d],sc[d])
    out=dict(far={k:far[k]/max(1,nnull) for k in aggs},rec={k:rec[k]/max(1,nanom) for k in aggs},
             nnull=nnull,nanom=nanom,alpha_t=dict(at))
    if capture: out['ser']=ser
    out['thr']={k:thrser[k][-1] for k in ocs}
    return out

def table(res,order=None,keys=('far','rec')):
    ks=order or list(res['far'].keys())
    lines=[f"{'method':14s}"+''.join(f"{k:>9s}" for k in keys)]
    for m in ks:
        lines.append(f"{m:14s}"+''.join(f"{res[k][m]:9.4f}" for k in keys))
    return '\n'.join(lines)
'''
open('harness.py','w').write(HARNESS)
exec(HARNESS)

print('### EXP1: baseline, SMD-like world (D=38, 10 zero-IQR, rho=0.7, t3 block)')
print('### OC two-stage calibration, Nch=64, Nsys=256, alpha=0.05, T=4000\n')
for (k,mag,tag) in [(1,4.0,'SPARSE k=1, 4 sigma'),(1,8.0,'SPARSE k=1, 8 sigma'),(5,4.0,'DENSE  k=5, 4 sigma')]:
    w=World(seed=11)
    rng=random.Random(3)
    an=make_anom(4000,list(range(500,3900,280)),20,k,mag,w,rng)
    res=run(w,an,T=4000)
    print('---',tag,' nanom=',res['nanom'],'nnull=',res['nnull'])
    print(table(res,order=['bonf_det','bonf_rand','fisher_chi','fisher','cct','maxraw','l2raw','maxz',
                           'maxrank','topk3','rex_lit','rex_pool','rex_long','rex_pool_cap','rex_long_cap','rex_log']))
    print('  final thresholds:',{kk:round(v,3) for kk,v in res['thr'].items()})
    print()
