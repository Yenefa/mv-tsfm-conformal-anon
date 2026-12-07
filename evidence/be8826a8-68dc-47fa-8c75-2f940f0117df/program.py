
import math, random
random.seed(2468)
D, alpha = 38, 0.05
PI=math.pi
def Phi(x): return 0.5*math.erfc(-x/math.sqrt(2))
lg=math.lgamma
def binom_pmf(i,n,p): return math.exp(lg(n+1)-lg(i+1)-lg(n-i+1)+i*math.log(p)+(n-i)*math.log1p(-p))
def binom_sf(k,n,p):
    if k<=0: return 1.0
    if k>n: return 0.0
    s=0.0
    for i in range(k,n+1):
        s+=binom_pmf(i,n,p)
        if s>1.0: return 1.0
    return s
def q_index(Nsys): return min(Nsys, max(1, math.ceil((1-alpha)*(Nsys+1))))
def p_ceil_th(Nch,Dl): return 1.0-(Nch/(Nch+1))**Dl

def A_sample(Nch,Dl,rho=0.0):
    f = random.gauss(0,1) if rho>0 else 0.0
    s1=math.sqrt(rho); s0=math.sqrt(1.0-rho); mp=1.0
    for _ in range(Dl):
        z = s1*f+s0*random.gauss(0,1)
        k = 1+int((Nch+1)*(1.0-Phi(z)))
        if k>Nch+1: k=Nch+1
        p = k/(Nch+1)
        if p<mp: mp=p
    return -math.log(mp)

print("### 1) Saturation prob P(Q=ceiling) with INDEPENDENT buffers: theory vs MC ###")
print("    (my earlier stream-scan had ESS ~ T/N_sys ~ 1; redesigned here)")
print(f"{'N_ch':>5} {'Nsys':>5} {'p_ceil':>7} {'P_sat_th':>9} {'P_sat_MC':>9} {'FAR_th':>8} {'FAR_MC':>8} {'se':>6}")
for Nch, Nsys, R in [(100,99,1500),(200,99,1500),(400,99,1500),(740,99,1500),
                     (800,99,1500),(1000,99,1500),(800,999,300),(1000,999,300)]:
    pc=p_ceil_th(Nch,38); m=q_index(Nsys); need=Nsys-m+1
    sat_t=binom_sf(need,Nsys,pc)
    far_t=(1.0-sat_t)*(Nsys-m)/(Nsys+1)
    sat=0; far=0.0; cc=math.log(Nch+1)
    for _ in range(R):
        buf=sorted(A_sample(Nch,38) for _ in range(Nsys))
        Q=buf[m-1]
        if Q>cc-1e-9: sat+=1
        above=sum(1 for v in buf if v>Q)
        far+=above/(Nsys+1)
    se=math.sqrt(max(sat_t*(1-sat_t),1e-9)/R)
    print(f"{Nch:>5} {Nsys:>5} {pc:7.4f} {sat_t:9.4f} {sat/R:9.4f} {far_t:8.4f} {far/R:8.4f} {se:6.4f}")
print("  identity used: under exchangeability FAR = E[#{calib > Q}]/(N_sys+1) = (1-P_sat)(N_sys-m)/(N_sys+1)")
print()
print("### 2) saturation => POWER IS ZERO FOR EVERY ALTERNATIVE (any SNR), not just inf-SNR ###")
print("    A_t = max_d -log p_d is grid-capped at C=log(N_ch+1); if Q=C then A_t>Q is impossible.")
for Nch in [100,200]:
    print(f"    N_ch={Nch}: max reachable A_t = log({Nch+1}) = {math.log(Nch+1):.4f} ; "
          f"saturated Q = same value ; P(detect) = 0 for all sigma>0")
print()
print("### 3) usable power vs N_ch (P_sat theory, N_sys=999, D_live=38 and 28) ###")
print(f"{'N_ch':>5} {'p_ceil_38':>9} {'pow_38':>7} {'FAR_38':>7} | {'p_ceil_28':>9} {'pow_28':>7} {'FAR_28':>7}")
for Nch in [100,400,600,700,740,775,800,850,900,1000,1200]:
    out=[]
    for Dl in (38,28):
        pc=p_ceil_th(Nch,Dl); Nsys=999; m=q_index(Nsys)
        s=binom_sf(Nsys-m+1,Nsys,pc)
        out.append((pc,1-s,(1-s)*(Nsys-m)/(Nsys+1)))
    print(f"{Nch:>5} {out[0][0]:9.4f} {out[0][1]:7.4f} {out[0][2]:7.4f} | "
          f"{out[1][0]:9.4f} {out[1][1]:7.4f} {out[1][2]:7.4f}")

# ---------- 4/5: combiners ----------
CCT_THR=math.tan(PI*(0.5-alpha))
def proxy_p(N,rho,m_flat,anom):
    f=random.gauss(0,1) if rho>0 else 0.0
    s1=math.sqrt(rho); s0=math.sqrt(1.0-rho); out=[]
    for d in range(D):
        if d<m_flat: out.append(1.0)
        elif d==m_flat and anom: out.append(1.0/(N+1))
        else:
            z=s1*f+s0*random.gauss(0,1)
            k=1+int((N+1)*(1.0-Phi(z)))
            out.append(min(k,N+1)/(N+1))
    return out
def real_p(N,rho,m_flat,anom):
    s1=math.sqrt(rho); s0=math.sqrt(1.0-rho)
    S=[[0.0 if d<m_flat else s1*random.gauss(0,1)+s0*random.gauss(0,1) for d in range(D)]
       for _ in range(N+1)]
    t=N; out=[]
    for d in range(D):
        if d<m_flat: out.append(1.0)
        elif d==m_flat and anom: out.append(1.0/(N+1))
        else:
            c=sum(1 for i in range(N) if S[i][d]>=S[t][d]); out.append((1+c)/(N+1))
    return out

print()
print("### 4) empirical barriers of CCT / HMP, m_flat=0, k=1 inf-SNR anomaly ###")
print(f"{'N':>5} {'rho':>4} | {'CCT_FAR':>8} {'CCT_pow':>8} | {'HMP_FAR':>8} {'HMP_pow':>8}")
for N in [100,200,400,600,750,800,1000,1250,1500]:
    for rho in [0.0,0.5]:
        R1=8000; R2=2000
        cf=cp=hf=hp=0
        for _ in range(R1):
            p=proxy_p(N,rho,0,False)
            if sum(math.tan(PI*(0.5-x)) for x in p)/D>CCT_THR: cf+=1
            if D/sum(1.0/x for x in p)<=alpha: hf+=1
        for _ in range(R2):
            p=proxy_p(N,rho,0,True)
            if sum(math.tan(PI*(0.5-x)) for x in p)/D>CCT_THR: cp+=1
            if D/sum(1.0/x for x in p)<=alpha: hp+=1
        print(f"{N:>5} {rho:>4.1f} | {cf/R1:8.4f} {cp/R2:8.4f} | {hf/R1:8.4f} {hp/R2:8.4f}")

print()
print("### 5) REAL conformal p-values validate the CCT/HMP dependence inflation (N=100, m=0) ###")
for rho in [0.0,0.5,0.9]:
    R=1200
    cf=hf=0
    for _ in range(R):
        p=real_p(100,rho,0,False)
        if sum(math.tan(PI*(0.5-x)) for x in p)/D>CCT_THR: cf+=1
        if D/sum(1.0/x for x in p)<=alpha: hf+=1
    print(f"  rho={rho:>3}: REAL CCT_FAR={cf/R:.4f}  HMP_FAR={hf/R:.4f}  (proxy at N=100: see table 4) [R={R}]")
