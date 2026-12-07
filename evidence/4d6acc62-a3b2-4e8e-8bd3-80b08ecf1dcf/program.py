H=r'''
import math,random,bisect,statistics
from collections import deque
def qs(srt,p):
    n=len(srt)
    if n==0:return 0.0
    if n==1:return srt[0]
    x=p*(n-1);i=int(x);f=x-i
    return srt[-1] if i>=n-1 else srt[i]*(1-f)+srt[i+1]*f
def t3(r):
    while True:
        g=r.gauss(0,1);c=r.gauss(0,1)**2+r.gauss(0,1)**2+r.gauss(0,1)**2
        if c>1e-9:return g/math.sqrt(c)
class World:
    def __init__(s,D=38,nc=10,rho=0.7,seed=0,heavy=(2,),glitch=None,jit=0.0,scales=(0.3,1.0,3.0)):
        s.D=D;s.nc=nc;s.rho=rho;s.nb=4;s.bsz=max(1,(D-nc)//4);s.r=random.Random(seed)
        s.heavy=set(heavy);s.scales=scales;s.cs=[0.0]*D
        for d in range(nc,D):s.cs[d]=scales[(d-nc)%len(scales)]
        s.glitch=glitch;s.jit=jit
    def step(s):
        r=s.r;D=s.D;nc=s.nc;z=[r.gauss(0,1) for _ in range(s.nb)]
        sr=math.sqrt(s.rho);s1=math.sqrt(1-s.rho);o=[0.0]*D
        for d in range(nc,D):
            b=min(s.nb-1,(d-nc)//s.bsz)
            e=t3(r) if b in s.heavy else r.gauss(0,1)
            o[d]=s.cs[d]*(sr*z[b]+s1*e)
        for d in range(nc):
            if s.jit>0:o[d]=r.uniform(-s.jit,s.jit)
            if s.glitch and r.random()<s.glitch[0]:o[d]=s.glitch[1]
        return o
class Win:
    def __init__(s,N):s.N=N;s.v=deque();s.srt=[];s.tot=0.0
    def push(s,v):
        if len(s.v)==s.N:
            o=s.v.popleft();s.tot-=o;i=bisect.bisect_left(s.srt,o);del s.srt[i]
        s.v.append(v);s.tot+=v;bisect.insort(s.srt,v)
    def st(s,x):
        a=s.srt;n=len(a)
        if n==0:return dict(n=0,u=1.0,ng=0,ne=0,q90=0.,iqr=0.,mean=0.,mx=0.,med=0.)
        ge=n-bisect.bisect_left(a,x);gt=n-bisect.bisect_right(a,x)
        return dict(n=n,u=(ge+1)/(n+1),ng=gt,ne=ge-gt,q90=qs(a,.9),iqr=qs(a,.75)-qs(a,.25),
                    mean=s.tot/n,mx=a[-1],med=qs(a,.5))
class OC:
    def __init__(s,N,a):s.N=N;s.a=a;s.b=[];s.dq=deque()
    def thr(s,al=None):
        a=s.a if al is None else al;n=len(s.b)
        if n<60:return float('inf')
        return s.b[min(n,math.ceil((n+1)*(1-a)))-1]
    def push(s,A):
        if len(s.dq)==s.N:
            o=s.dq.popleft();i=bisect.bisect_left(s.b,o);del s.b[i]
        s.dq.append(A);bisect.insort(s.b,A)
def chi95(nu):
    z=1.6448536269514722;return nu*(1-2/(9*nu)+z*math.sqrt(2/(9*nu)))**3
AGGS=['bonf_det','bonf_rand','fisher','cct','maxraw','l2raw','maxz','maxrank','topk3',
      'rex_lit','rex_q90','rex_degen','rex_q90long','rex_medlong','rex_log']
def aggs_at(S,L,sc,D,kap,tau,rng):
    ms=[x['mean'] for x in S];nz=[m for m in ms if m>1e-12]
    pool=statistics.median(nz) if nz else 1e-12
    fp=max(1e-12,kap*pool)
    msl=[x['mean'] for x in L];nzl=[m for m in msl if m>1e-12]
    poolL=statistics.median(nzl) if nzl else 1e-12
    fL=max(1e-12,kap*poolL)
    minU=1e9;minUr=1e9;fi=0.;cct=0.;mr=0.;l2=0.;mz=-1e18;mrk=0.;rk=[]
    rlit=0.;rq=0.;rd=0.;rql=0.;rml=0.;rlog=0.
    for d in range(D):
        x=S[d];lx=L[d];s=sc[d];u=x['u'];n=x['n']
        if u<minU:minU=u
        ur=(x['ng']+rng.random()*(x['ne']+1))/(n+1) if n>0 else 1.0
        if ur<minUr:minUr=ur
        fi+=-2.0*math.log(u)
        uc=min(max(u,1e-6),1-1e-6);cct+=(1.0/D)*math.tan((0.5-uc)*math.pi)
        if s>mr:mr=s
        l2+=s*s
        zz=(s-x['med'])/(x['iqr']+fp)
        if zz>mz:mz=zz
        b=-math.log(u);rk.append(b)
        if b>mrk:mrk=b
        num=max(0.,s-x['q90'])
        v=b+num/(x['iqr']+1e-8)
        if v>rlit:rlit=v
        v=b+min(tau,num/(x['iqr']+fp))
        if v>rq:rq=v
        den=x['iqr']+max(x['iqr'],fp)
        v=b+min(tau,num/den)
        if v>rd:rd=v
        nl=max(0.,s-lx['q90'])
        v=b+min(tau,nl/(lx['iqr']+max(lx['iqr'],fL)))
        if v>rql:rql=v
        v=b+min(tau,max(0.,s-lx['med'])/(lx['iqr']+max(lx['iqr'],fL)))
        if v>rml:rml=v
        v=b+math.log1p(max(0.,s-lx['mx'])/(lx['mx']+fL))
        if v>rlog:rlog=v
    rk.sort(reverse=True)
    return dict(maxrank=mrk,topk3=sum(rk[:3])/3.,fisher=fi,cct=cct,maxraw=mr,l2raw=math.sqrt(l2),
                maxz=mz,rex_lit=rlit,rex_q90=rq,rex_degen=rd,rex_q90long=rql,rex_medlong=rml,
                rex_log=rlog,_minU=minU,_minUr=minUr)
def run(world,bursts,Lb,mag,k,T=6000,Nch=64,L=512,Nsys=256,alpha=0.05,kap=0.1,tau=10.,
        mode='oc',gate=False,gate_max=10**9,freeze=None,gamma=0.02,warm=None,seed=5,
        aggs=None,pos=False):
    D=world.D;aggs=aggs or AGGS;rr=random.Random(seed);rng=random.Random(seed+1)
    sw=[Win(Nch) for _ in range(D)];lw=[Win(L) for _ in range(D)]
    ocs={a:OC(Nsys,alpha) for a in aggs if a not in('bonf_det','bonf_rand')}
    if warm is None:warm=Nch+Nsys+60
    an={};pool=list(range(world.nc,D))
    for st0 in bursts:
        ch=rr.sample(pool,k)
        for t in range(st0,st0+Lb):an[t]=[(d,mag*world.cs[d]) for d in ch]
    P={a:[0]*Lb for a in aggs};Pn=[0]*Lb
    far={a:0 for a in aggs};rec={a:0 for a in aggs};nn=0;na=0
    at={a:alpha for a in ocs};since={a:0 for a in ocs};al_t={a:[] for a in at}
    for t in range(T):
        r=world.step();a=an.get(t)
        if a:
            for(d,m) in a:r[d]+=m
        sc=[abs(r[d]-(qs(sw[d].srt,.5) if sw[d].srt else 0.)) for d in range(D)]
        S=[sw[d].st(sc[d]) for d in range(D)];Lg=[lw[d].st(sc[d]) for d in range(D)]
        A=aggs_at(S,Lg,sc,D,kap,tau,rng);al={}
        for nm in aggs:
            if nm=='bonf_det':al[nm]=A['_minU']<=alpha/D
            elif nm=='bonf_rand':al[nm]=A['_minUr']<=alpha/D
            else:al[nm]=A[nm]>ocs[nm].thr(at[nm] if mode=='aci' else None)
        if t>=warm:
            if a is None:
                nn+=1
                for nm in aggs:
                    if al[nm]:far[nm]+=1
            else:
                na+=1
                for nm in aggs:
                    if al[nm]:rec[nm]+=1
                if pos:
                    for st0 in bursts:
                        if st0<=t<st0+Lb:
                            p=t-st0;Pn[p]+=1
                            for nm in aggs:
                                if al[nm]:P[nm][p]+=1
                            break
        if mode=='aci':
            for nm in ocs:
                at[nm]=min(1.,max(1e-4,at[nm]+gamma*(alpha-(1. if al[nm] else 0.))))
                if t%100==0:al_t[nm].append(at[nm])
        for nm in ocs:
            u=True
            if gate:
                if al[nm] and since[nm]<gate_max:u=False;since[nm]+=1
                else:since[nm]=0
            if u:ocs[nm].push(A[nm])
        if not(freeze and al.get(freeze,False)):
            for d in range(D):sw[d].push(sc[d]);lw[d].push(sc[d])
    out=dict(far={k:far[k]/max(1,nn) for k in aggs},rec={k:rec[k]/max(1,na) for k in aggs},
             nn=nn,na=na,thr={k:ocs[k].thr() for k in ocs},at={k:at[k] for k in ocs},at_traj=al_t)
    if pos:out['P']=P;out['Pn']=Pn
    return out
'''
exec(H)
print('### EXP2: DETECTION HORIZON — recall vs position inside a prolonged burst')
print('### world: D=38, 10 zero-IQR chans, rho=0.7, one t3 block; Nch=64, alpha=0.05')
print('### k=1 anomaly, magnitude 8 sigma, burst length Lb=100, 3 bursts\n')
print('theory: excess-over-q90 term self-blinds after H=ceil((1-0.90)*Nch)=%d steps'%math.ceil(.1*64))
print('        rank term (-log u) self-blinds after ~Nch/2=%d steps\n'%(64//2))
w=World(seed=21)
r=run(w,[1500,3200,4900],100,8.0,1,pos=True)
print('null FAR:',' '.join(f'{k}={v:.3f}' for k,v in r['far'].items()))
print('\npos  '+''.join(f'{a[:11]:>12s}' for a in AGGS))
for p in [0,1,2,3,5,6,7,8,10,15,20,30,40,60,80,99]:
    if r['Pn'][p]:print(f'{p:<5d}'+''.join(f'{r["P"][a][p]/r["Pn"][p]:12.2f}' for a in AGGS))
print('\nthr:',{k:round(v,2) for k,v in r['thr'].items()})
print('\noverall burst recall (Lb=100):',{k:round(v,3) for k,v in r['rec'].items()})
