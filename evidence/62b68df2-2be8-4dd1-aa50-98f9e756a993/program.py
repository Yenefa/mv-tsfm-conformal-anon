
import math, random
from collections import Counter
random.seed(99)
D, alpha = 38, 0.05
def Phi(x): return 0.5*math.erfc(-x/math.sqrt(2))

# ---------- exact theory ----------
def p_ceil_th(Nch, Dl):          # P(min_d p_d == 1/(Nch+1)) under indep
    return 1.0-(Nch/(Nch+1))**Dl
def Nbar(Dl):                    # boundary of Prop-2 collapse: p_ceil <= alpha
    return 1.0/(1.0-(1-alpha)**(1.0/Dl))-1.0

lg=math.lgamma
def binom_pmf(i,n,p):
    return math.exp(lg(n+1)-lg(i+1)-lg(n-i+1)+i*math.log(p)+(n-i)*math.log1p(-p))
def binom_sf(k,n,p):             # P(X>=k)
    if k<=0: return 1.0
    if k>n: return 0.0
    if k < n*p:                  # sum the near side
        s=0.0
        for i in range(k,n+1):
            s+=binom_pmf(i,n,p)
            if s>1.0: return 1.0
        return s
    s=0.0
    for i in range(k,n+1):
        s+=binom_pmf(i,n,p)
    return min(1.0,s)

def q_index(Nsys): return min(Nsys, max(1, math.ceil((1-alpha)*(Nsys+1))))
def sat_prob(Nsys, pc):
    m=q_index(Nsys)
    return binom_sf(Nsys-m+1, Nsys, pc)

print("=== EXACT Prop-2 boundary: p_ceil = 1-(N/(N+1))^D_live <= alpha ===")
for Dl in [38,28,20]:
    print(f"  D_live={Dl:>2}: collapse (p_ceil>alpha) for N_ch <= {math.floor(Nbar(Dl)):>4} ; "
          f"p_ceil at N=100/200/400/800: {p_ceil_th(100,Dl):.4f}/{p_ceil_th(200,Dl):.4f}/"
          f"{p_ceil_th(400,Dl):.4f}/{p_ceil_th(800,Dl):.4f}")
print("  (Proposition-2 text says the barrier is 'N_ch <~ D/alpha = 760'; exact boundary is")
print(f"   D/|ln(1-alpha)| - 1 = {D/(-math.log(0.95))-1:.1f} for D_live=38, i.e. 740 not 760.)")
print()
print("=== prop-2 collapse is exactly reproduced by ceiling-saturation of the empirical (1-a) quantile ===")
print(f"{'N_ch':>5} {'D_live':>6} {'p_ceil':>8} | {'Nsys':>5} {'#need':>6} {'P_sat':>8} {'power(=1-P_sat)':>15} | {'FAR_ge(->p_ceil)':>16}")
for Nch, Dl in [(50,38),(100,38),(200,38),(400,38),(740,38),(800,38),(1000,38),(200,38),(200,28),(600,28),(800,28)]:
    pc=p_ceil_th(Nch,Dl)
    for Nsys in [19,99,999]:
        m=q_index(Nsys); need=Nsys-m+1
        print(f"{Nch:>5} {Dl:>6} {pc:8.4f} | {Nsys:>5} {need:>6} {sat_prob(Nsys,pc):8.4f} {1-sat_prob(Nsys,pc):15.4f} | {pc if Nsys>=19 else float('nan'):16.4f}")
print()
print("=== the USABLE threshold: N_ch needed for power>=0.9 (not merely p_ceil<alpha) ===")
for Nsys in [99,999,4999]:
    row=[]
    for Dl in [38,28]:
        N=1
        while N<5000 and (1-sat_prob(Nsys, p_ceil_th(N,Dl)))<0.9: N+=1
        row.append((Dl,N))
    print(f"  N_sys={Nsys:>4}: power>=0.9 needs N_ch>={row[0][1]} (D_live=38), N_ch>={row[1][1]} (D_live=28)"
          f"   [vs validity boundary {math.floor(Nbar(38))}/{math.floor(Nbar(28))}]")

# ---------- Monte-Carlo confirmation ----------
def A_sample(Nch, Dl, rho):
    f = random.gauss(0,1) if rho>0 else 0.0
    mp = 1.0; s1=math.sqrt(rho); s0=math.sqrt(1.0-rho)
    for _ in range(Dl):
        z = s1*f+s0*random.gauss(0,1)
        w = 1.0-Phi(z)
        k = 1+int((Nch+1)*w)
        if k>Nch+1: k=Nch+1
        p = k/(Nch+1)
        if p<mp: mp=p
    return -math.log(mp)

print()
print("=== MC: net P_0(ceiling) check (proxy vs exact), 20000 draws ===")
for Nch in [50,100,200,400,800]:
    for Dl,rho in [(38,0.0),(38,0.5),(38,0.9),(28,0.0)]:
        R=20000
        cc=math.log(Nch+1)
        cnt=sum(1 for _ in range(R) if A_sample(Nch,Dl,rho)>cc-1e-9)
        print(f"  N_ch={Nch:>4} D_live={Dl} rho={rho:>3}: MC={cnt/R:.4f}  exact_indep={p_ceil_th(Nch,Dl):.4f}")

print()
print("=== MC: full two-stage detector (strict '>' vs non-strict '>=' alarm) ===")
print("    buffer=Nsys clean null A's; test point: null (FAR) and inf-SNR anomaly (A=ceiling)")
for Nch in [100,200,800]:
    for Nsys in [99,999]:
        Dl=38; rho=0.0; T=1200
        stream=[A_sample(Nch,Dl,rho) for _ in range(Nsys+T)]
        buf=Counter(stream[:Nsys]); cc=math.log(Nch+1)
        keys=sorted(buf); m=q_index(Nsys)
        def qth():
            acc=0
            for k in keys_valid:
                acc+=buf[k]
                if acc>=m: return k
            return keys_valid[-1]
        far_s=far_g=0; sat=0
        keys_valid=sorted(buf)
        for t in range(Nsys, Nsys+T):
            keys_valid=sorted(buf)
            Q=qth()
            if Q>cc-1e-9: sat+=1
            if stream[t]>Q: far_s+=1
            if stream[t]>=Q: far_g+=1
            old=stream[t-Nsys]; buf[old]-=1
            if buf[old]==0: del buf[old]
            buf[stream[t]]+=1
        print(f"  N_ch={Nch:>4} N_sys={Nsys:>4}: P(Q=ceiling)={sat/T:.4f} | strict FAR={far_s/T:.4f} "
              f"power={1-sat/T:.4f} | non-strict FAR={far_g/T:.4f} (x{far_g/T/alpha:.2f} nominal)")
