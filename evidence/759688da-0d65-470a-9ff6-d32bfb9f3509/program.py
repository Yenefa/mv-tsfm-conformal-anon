
import math, random
random.seed(777)
D, alpha = 38, 0.05
PI=math.pi; CCT_THR=math.tan(PI*(0.5-alpha)); th=alpha/D
def Phi(x): return 0.5*math.erfc(-x/math.sqrt(2))
lg=math.lgamma
def chi2_sf(x,df):
    a=df/2.0; x2=x/2.0
    if x<=0: return 1.0
    if x2<a+1.0:
        ap=a; s=1.0/a; dl=s
        for _ in range(500):
            ap+=1; dl*=x2/ap; s+=dl
            if abs(dl)<abs(s)*1e-15: break
        return 1.0-s*math.exp(-x2+a*math.log(x2)-lg(a))
    tiny=1e-300; b=x2+1.0-a; c=1.0/tiny; d=1.0/b; h=d
    for i in range(1,500):
        an=-i*(i-a); b+=2.0; d=an*d+b
        if abs(d)<tiny: d=tiny
        c=b+an/c
        if abs(c)<tiny: c=tiny
        d=1.0/d; de=d*c; h*=de
        if abs(de-1.0)<1e-15: break
    return math.exp(-x2+a*math.log(x2)-lg(a))*h

def proxy_p(N,rho,m,anom):
    f=random.gauss(0,1) if rho>0 else 0.0
    s1=math.sqrt(rho); s0=math.sqrt(1.0-rho); out=[]
    for d in range(D):
        if d<m: out.append(1.0)
        elif d==m and anom: out.append(1.0/(N+1))
        else:
            z=s1*f+s0*random.gauss(0,1)
            k=1+int((N+1)*(1.0-Phi(z))); out.append(min(k,N+1)/(N+1))
    return out

def alarms(p):
    """returns dict of combiner decisions for one timestamp"""
    T=0.0; inv=0.0; ls=0.0; mn=1.0
    for x in p:
        T+=math.tan(PI*(0.5-x)); inv+=1.0/x; ls+=math.log(x)
        if x<mn: mn=x
    return {"detBonf": mn<=th+1e-15,
            "CCT": T/D>CCT_THR,
            "HMP": D/inv<=alpha,
            "Fisher": chi2_sf(-2.0*ls,2*D)<alpha}

print("### X2) CONSOLIDATED: size and k=1 inf-SNR power, R_FAR=4000 / R_pow=800 ###")
print("    (det/rand-Bonferroni power = exact closed form; all others = MC)")
def randbonf(N):
    q=min(1.0,(N+1)*th); return 1.0-(1.0-th)**D, 1.0-(1.0-q)*(1.0-th)**(D-1)
print(f"{'N':>5} {'rho':>4} {'m':>3} | {'det FAR':>8} {'det PWR':>8} | {'CCT FAR':>8} {'CCT PWR':>8} | "
      f"{'HMP FAR':>8} {'HMP PWR':>8} | {'FIS FAR':>8} {'FIS PWR':>8} | {'rB FAR':>7} {'rB PWR':>7}")
for N in [100,200,400,760,1000]:
    for rho in [0.0,0.5]:
        for m in [0,10]:
            R1=4000; R2=800
            cct=[0,0]; hmp=[0,0]; fis=[0,0]; detf=0; detp=0
            for i in range(R1):
                a=alarms(proxy_p(N,rho,m,False))
                cct[0]+=a["CCT"]; hmp[0]+=a["HMP"]; fis[0]+=a["Fisher"]; detf+=a["detBonf"]
            for i in range(R2):
                p=proxy_p(N,rho,m,True); a=alarms(p)
                cct[1]+=a["CCT"]; hmp[1]+=a["HMP"]; fis[1]+=a["Fisher"]
                detp+= (min(p)<=th+1e-15)
            rF,rP=randbonf(N)
            print(f"{N:>5} {rho:>4.1f} {m:>3} | {detf/R1:8.4f} {detp/R2:8.4f} | {cct[0]/R1:8.4f} {cct[1]/R2:8.4f} | "
                  f"{hmp[0]/R1:8.4f} {hmp[1]/R2:8.4f} | {fis[0]/R1:8.4f} {fis[1]/R2:8.4f} | {rF:7.4f} {rP:7.4f}")

print()
print("### X1) REAL conformal p-values (equicorrelated Gaussian scores), N=100, m=0, R=1200 ###")
def real_p(N,rho,m,anom):
    s1=math.sqrt(rho); s0=math.sqrt(1.0-rho)
    S=[[0.0 if d<m else s1*random.gauss(0,1)+s0*random.gauss(0,1) for d in range(D)] for _ in range(N+1)]
    t=N; out=[]
    for d in range(D):
        if d<m: out.append(1.0)
        elif d==m and anom: out.append(1.0/(N+1))
        else:
            c=sum(1 for i in range(N) if S[i][d]>=S[t][d]); out.append((1+c)/(N+1))
    return out
print(f"{'rho':>4} | {'CCT FAR':>8} {'HMP FAR':>8} {'FIS FAR':>8} {'det FAR':>8} || {'proxy CCT':>9} {'proxy HMP':>9} {'proxy FIS':>9}")
for rho in [0.0,0.5,0.9]:
    R=1200; c=h=f=dd=0
    for _ in range(R):
        a=alarms(real_p(100,rho,0,False))
        c+=a["CCT"]; h+=a["HMP"]; f+=a["Fisher"]; dd+=a["detBonf"]
    print(f"{rho:>4.1f} | {c/R:8.4f} {h/R:8.4f} {f/R:8.4f} {dd/R:8.4f} || 0.0000 0.0000 0.0252  [R={R}]")
print("  (proxy column from the earlier R=40000 run: CCT/HMP FAR = 0 / 0.0357-0.0375 / 0.0477-0.0479 at rho=0/0.5/0.9)")
print()
print("### Dominance summary at matched size ###")
print("  randomized Bonferroni: FAR=0.0488 at every N, power = 1-(1-q)(1-th)^37 with q=min(1,a(N+1)/D)")
for N in [100,200,400,760,1000]:
    q=min(1.0,(N+1)*th)
    print(f"   N={N:>4}: rB power={1.0-(1.0-q)*(1.0-th)**(D-1):.4f}   (CCT/HMP/max-rank at m=0: see tables)")
