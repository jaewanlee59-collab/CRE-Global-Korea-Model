"""Phase 2 - age-structured next-generation matrix for South Korea."""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy import optimize
HERE = Path(__file__).resolve().parent; D = HERE/"data"; O = HERE/"output"
kr = pd.read_csv(D/"kdca_cre_age_year.csv", index_col=0); kr.columns=kr.columns.astype(int)
pop = pd.read_csv(D/"korea_population_age.csv", index_col=0); pop.columns=pop.columns.astype(int)
p5 = pd.read_csv(D/"korea_population_age5.csv", index_col=0)["2026"].values.astype(float)
A = list(kr.index); G = np.repeat(np.arange(8),2)
def collapse(M):                                   # 16 five-year bands -> 8 KDCA bands, population weighted, reciprocity enforced
    N = np.bincount(G, p5); C = np.zeros((8,8))
    for i in range(16):
        for j in range(16): C[G[i],G[j]] += p5[i]*M[i,j]/N[G[i]]
    T = N[:,None]*C; T = (T+T.T)/2; return T/N[:,None], T, N
C, T, N = collapse(np.loadtxt(D/"prem2021_kor_all.csv", delimiter=","))
pd.DataFrame(C, index=A, columns=A).round(3).to_csv(O/"contact_matrix_8x8.csv")
S = json.load(open(O/"reproduction_summary.json")); R = float(np.mean([S["Rt_year"]["182"][y] if "182" in S["Rt_year"] else S["Rt_year"][y]["182"] for y in ("2024","2025","2026")]))
v = kr[[2024,2025,2026]].sum(axis=1).values.astype(float); v /= v.sum()      # new detections by age ~ right eigenvector
# --- K_ij = R-scaled sigma_i T_ij / N_j ; sigma from K v = R v ---
def K_contact(T, N):
    B = T/N[None,:]; sig = R*v/(B@v); return sig[:,None]*B, sig
K1, sig = K_contact(T, N)
K2 = R*np.outer(v, np.ones(8)); sig2 = v/(N/N.sum())
eps = 0.5; K3 = R*((1-eps)*np.outer(v,np.ones(8)) + eps*np.eye(8))
Ks = {"Community contacts (Prem 2021)":K1, "Random ward mixing":K2, "Age-assortative wards (50%)":K3}
rho = lambda K: np.max(np.real(np.linalg.eigvals(K)))
def lr(K):
    w,V = np.linalg.eig(K); i=np.argmax(w.real); r=np.abs(V[:,i].real); wl,U=np.linalg.eig(K.T); l=np.abs(U[:,np.argmax(wl.real)].real); return w[i].real, r/r.sum(), l
rel = sig/sig[4]; out = {"R_anchor":R, "v":dict(zip(A,v)), "sigma_rel_40_49_contact":dict(zip(A,rel)), "sigma_rel_40_49_percap":dict(zip(A,sig2/sig2[4])),"by_structure":{}}
rows=[]
for nm,K in Ks.items():
    R0,r,l = lr(K); assert abs(R0-R)<1e-8 and np.allclose(r,v)
    el = l[:,None]*K*r[None,:]/(R0*(l@r)); infectee, infector = el.sum(1), el.sum(0)
    age = {}
    for y in (2017,2031):
        f = (pop[y]/pop[y].sum()).values/(pop[2026]/pop[2026].sum()).values; age[y]=rho(f[:,None]*K)/R0
    f30 = np.ones(8); f30[7]=.8; red = rho(f30[:,None]*K)/R0-1
    def need(idx):
        g = lambda c: rho(np.where(np.isin(np.arange(8),idx),1-c,1)[:,None]*K)-1
        return optimize.brentq(g,0,1) if g(1)<0 else np.nan
    out["by_structure"][nm] = dict(elasticity_infectee=dict(zip(A,infectee)), elasticity_infector=dict(zip(A,infector)), column_R=dict(zip(A,K.sum(0))),
        R_ratio_2017_vs_2026=age[2017], R_ratio_2031_vs_2026=age[2031], change_R_20pct_70plus=red, needed_70plus=need([7]), needed_60plus=need([6,7]), needed_all=1-1/R)
    for i,a in enumerate(A): rows.append((nm,a,v[i],infectee[i],infector[i],K[:,i].sum()))
    pd.DataFrame(K,index=A,columns=A).to_csv(O/("ngm_"+nm.split()[0].lower()+".csv"))
pd.DataFrame(rows,columns="structure age share_new elasticity_infectee elasticity_infector secondary_per_case".split()).to_csv(O/"ngm_age.csv",index=False)
print("R anchor", round(R,4)); print("v", dict(zip(A,v.round(3)))); print("relative susceptibility/exposure (40-49=1), contact-adjusted", dict(zip(A,rel.round(2)))); print("per capita", dict(zip(A,(sig2/sig2[4]).round(2))))
for k,x in out["by_structure"].items(): print("\n"+k); [print("  ",a, {q:round(z,3) for q,z in b.items()} if isinstance(b,dict) else round(b,4)) for a,b in x.items()]
json.dump(out, open(O/"ngm_summary.json","w"), indent=1); print(pd.DataFrame(C,index=A,columns=A).round(2))
