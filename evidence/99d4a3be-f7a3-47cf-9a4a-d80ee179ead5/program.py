
import math, random
random.seed(20240607)
D, alpha = 38, 0.05
th = alpha / D

def n_grid_ok(N): return math.floor((N+1)*th + 1e-12)

def det_theory(N, n_anom):
    if n_anom >= 1 and 1.0/(N+1) <= th + 1e-15:
        return 1.0                      # anomalous channel alone crosses threshold
    p0 = n_grid_ok(N)/(N+1)
    return 1.0 - (1.0-p0)**(D - n_anom)

def rand_theory(N, n_anom):
    q = min(1.0, (N+1)*th)              # = min(1, alpha*(N+1)/D)  <-- Prop-1 claim
    return 1.0 - (1.0-q)**n_anom * (1.0-th)**(D-n_anom)

def mc(N, n_anom, R=100000):
    hd = hr = 0
    for _ in range(R):
        pdm = prm = 2.0
        for d in range(D):
            if d < n_anom:
                pd = 1.0/(N+1); pr = random.random()/(N+1)
            else:
                pd = (1+random.randrange(N+1))/(N+1)   # uniform on grid
                pr = random.random()                    # continuous uniform
            if pd < pdm: pdm = pd
            if pr < prm: prm = pr
        if pdm <= th + 1e-15: hd += 1
        if prm <= th:         hr += 1
    return hd/R, hr/R

print("=== CLEAN TABLE (fixed labels/return order) ===")
print("R=100000 per cell.  det = deterministic Bonferroni, rnd = randomized Bonferroni")
print(f"{'N':>5} | {'det FAR':>8} {'det pow':>8} | {'rnd FAR':>8} {'rnd pow':>8} "
      f"{'rnd attrib':>10} {'excess':>8} | {'th det pow':>10} {'th rnd pow':>10}")
for N in [50, 100, 200, 400, 800]:
    dF, dP = mc(N, 0, R=40000); rF, rP = mc(N, 1, R=40000)
    print(f"{N:>5} | {dF:8.4f} {dP:8.4f} | {rF:8.4f} {rP:8.4f} "
          f"{min(1.0,alpha*(N+1)/D):10.4f} {rP-rF:+8.4f} | {det_theory(N,1):10.4f} {rand_theory(N,1):10.4f}")

print()
print("=== exact theory: null FAR and k=1 power ===")
for N in [50, 100, 200, 400, 800, 900]:
    print(f"N={N:>4}: detFAR={det_theory(N,0):.5f} detPow={det_theory(N,1):.5f} | "
          f"rndFAR={rand_theory(N,0):.5f} rndPow={rand_theory(N,1):.5f} "
          f"[attrib={min(1.0,alpha*(N+1)/D):.5f}]")

print()
print("=== KNIFE-EDGE: exact N at which each method first detects (k=1, inf-SNR) ===")
n_det = next(N for N in range(1, 2000) if det_theory(N,1) > 0.5)
n_rnd_full = next(N for N in range(1, 2000) if rand_theory(N,1) >= 0.999999)
n_rnd_any = next(N for N in range(1, 2000) if rand_theory(N,1) - rand_theory(N,0) > 1e-12)
print(f"  det Bonferroni power jumps 0 -> 1 at N = {n_det}   (D/alpha - 1 = {D/alpha-1})")
print(f"  rnd Bonferroni reaches power = 1 at N = {n_rnd_full}  (same N: attributable cap hits 1)")
print(f"  rnd Bonferroni first yields ANY excess over FAR at N = {n_rnd_any}")
print(f"  -> deterministic is a STEP function, randomized is a RAMP of slope alpha/D={th:.6g}/window step")
print()
print("=== decomposition check at N=50: rnd pow = attrib + FAR - overlap ? ===")
q = min(1.0, (N+1)*th) if False else None
for N in [50, 100]:
    q = min(1.0, alpha*(N+1)/D); F = 1-(1-th)**D
    print(f"  N={N}: attrib={q:.6f} + FAR={F:.6f} - overlap={q*F:.6f} = {q+F-q*F:.6f} "
          f"(= {(1-(1-q)*(1-th)**(D-1)):.6f})")
