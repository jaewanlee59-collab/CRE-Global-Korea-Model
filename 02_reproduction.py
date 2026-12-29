"""Phase 1.2 - growth-based net reproduction numbers: 28 EU/EEA countries + Korea; Korean R_t; decomposition."""
from pathlib import Path
import json, urllib.request
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats, optimize
HERE = Path(__file__).resolve().parent; D = HERE/"data"; O = HERE/"output"; O.mkdir(exist_ok=True)
rng = np.random.default_rng(20261229); NS = 20000

# generation interval: carriage duration D ~ lognormal with 95% range 86-387 days
# (86 d: mean carriage, Singapore cohort; 387 d: mean carriage after discharge, Jerusalem cohort)
lo, hi = 86/365.25, 387/365.25
mu, sd = (np.log(lo)+np.log(hi))/2, (np.log(hi)-np.log(lo))/(2*1.96)
Dur = rng.lognormal(mu, sd, NS)
print("carriage duration median %.0f d (95%% %.0f-%.0f)" % tuple(365.25*np.quantile(Dur,[.5,.025,.975])))
R_exp = lambda r, d: np.maximum(1 + r*d, 0)      # exponential generation interval (Wallinga & Lipsitch)
R_del = lambda r, d: np.exp(r*d)                 # fixed generation interval (upper bound for r>0)

# ---- populations and shapes from Natural Earth ----
geo = D/"ne_50m_admin_0_countries.geojson"
if not geo.exists():
    geo.write_bytes(urllib.request.urlopen("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson", timeout=120).read())
ne = json.loads(geo.read_text(encoding="utf-8")); popn = {f["properties"]["ADM0_A3"]: f["properties"]["POP_EST"] for f in ne["features"]}

# ---- country growth rates: quasi-Poisson log-linear trend 2019-2025 ----
ears = pd.read_csv(D/"earsnet_crkp_bsi_incidence.csv"); yrs = np.arange(2019, 2026)
def growth(y, N, t):
    ok = ~np.isnan(y); y, t = y[ok], t[ok]
    f = sm.GLM(y, sm.add_constant(t-2022.), family=sm.families.Poisson(), offset=np.full(len(y), np.log(N))).fit()
    phi = max(1.0, f.pearson_chi2/f.df_resid); se = f.bse[1]*np.sqrt(phi); q = stats.t.ppf(.975, f.df_resid)
    return f.params[1], se, f.params[1]-q*se, f.params[1]+q*se, phi, int(ok.sum())
rows = []
for _, c in ears.iterrows():
    inc = c[[str(y) for y in yrs]].astype(float).values; N = popn[c.iso3]
    if np.nansum(inc) == 0: continue                       # Iceland, Liechtenstein: no events
    y = np.round(inc*N/1e5); rows.append((c.iso3, c.country, N, *growth(y, N, yrs.astype(float)), np.nansum(y), inc[-1]))
kr = pd.read_csv(D/"kdca_cre_age_year.csv", index_col=0); kr.columns = kr.columns.astype(int)
pop = pd.read_csv(D/"korea_population_age.csv", index_col=0); pop.columns = pop.columns.astype(int)
g = growth(kr[list(yrs)].sum().values.astype(float), pop[2022].sum(), yrs.astype(float))
C = pd.DataFrame(rows, columns="iso3 country pop r se r_lo r_hi phi n_years events inc2025".split())
kor = pd.DataFrame([("KOR","Korea (notifications)",pop[2022].sum(),*g,kr[list(yrs)].sum().sum(),kr[2025].sum()/pop[2025].sum()*1e5)], columns=C.columns)

def Rsum(r, se, df):
    rd = r + se*stats.t.rvs(df, size=NS, random_state=rng); x = R_exp(rd, Dur)
    return (*np.quantile(x, [.5,.025,.975]), (x>1).mean())
for T in (C, kor):
    T[["R","R_lo","R_hi","P_R_gt1"]] = [Rsum(a,b,k-2) for a,b,k in zip(T.r,T.se,T.n_years)]
    T["R_fixedGI"] = R_del(T.r, np.median(Dur))
C = C.sort_values("r", ascending=False)

# ---- random-effects meta-analysis of r (REML, Hartung-Knapp) ----
def reml(y, v):
    def nll(lt):
        w = 1/(v+np.exp(lt)); m = (w*y).sum()/w.sum()
        return .5*(np.log(v+np.exp(lt)).sum()+np.log(w.sum())+(w*(y-m)**2).sum())
    t2 = np.exp(optimize.minimize_scalar(nll, bounds=(-18,2), method="bounded").x); w = 1/(v+t2); m=(w*y).sum()/w.sum(); k=len(y)
    se = np.sqrt((w*(y-m)**2).sum()/((k-1)*w.sum())); q = stats.t.ppf(.975,k-1); qp = stats.t.ppf(.975,k-2)
    w0 = 1/v; m0=(w0*y).sum()/w0.sum(); Q=(w0*(y-m0)**2).sum(); I2=max(0,(Q-(k-1))/Q)
    return dict(k=k, r=m, se=se, lo=m-q*se, hi=m+q*se, tau=np.sqrt(t2), I2=I2, Q=Q, p_Q=stats.chi2.sf(Q,k-1), pi_lo=m-qp*np.sqrt(t2+se**2), pi_hi=m+qp*np.sqrt(t2+se**2))
ma = reml(C.r.values, C.se.values**2)
def draw(m, s, df): return R_exp(m+s*stats.t.rvs(df,size=NS,random_state=rng), Dur)
qs = lambda x: [float(v) for v in np.quantile(x,[.5,.025,.975])]
w = C["pop"].values/C["pop"].sum()
sims = C.r.values + C.se.values*stats.t.rvs(5, size=(NS,len(C)), random_state=rng)
sm_ = {"random_effects": qs(draw(ma["r"],ma["se"],ma["k"]-1)), "prediction_interval": qs(draw(ma["r"],np.hypot(ma["tau"],ma["se"]),ma["k"]-2)),
       "unweighted": qs(R_exp(sims.mean(1),Dur)), "population_weighted": qs(R_exp(sims@w,Dur)),
       "r_unweighted": float(C.r.mean()), "r_popweighted": float(C.r.values@w)}
big = C[C.events>=100]; ma_big = reml(big.r.values, big.se.values**2)   # sensitivity: countries with >=100 events
sm_["random_effects_events_ge_100"] = qs(draw(ma_big["r"],ma_big["se"],ma_big["k"]-1)); sm_["meta_big"]=ma_big
sm_["meta"] = ma; sm_["n_R_gt1_95"]=int((C.r_lo>0).sum()); sm_["n_decl_95"]=int((C.r_hi<0).sum()); sm_["n_pos"]=int((C.r>0).sum())
pd.concat([C,kor]).to_csv(O/"country_R.csv", index=False)
print(pd.concat([C,kor]).drop(columns=["pop","n_years"]).round(3).to_string(index=False)); print(json.dumps(sm_, indent=1))

# ---- Korea: time-varying R from monthly notifications ----
mon = pd.read_csv(D/"kdca_cre_monthly.csv", parse_dates=["month"]); m = mon[mon.complete].copy()
t = np.arange(len(m)); mm = m.month.dt.month.values
X = np.column_stack([np.ones(len(m)), *[np.clip(t-k,0,None) for k in (0,24,48,72,96)], *[(mm==j).astype(float) for j in range(2,13)]])
b = np.linalg.lstsq(X, np.log(m.cases.values), rcond=None)[0]; s = np.r_[0,b[-11:]]; s -= s.mean()
m["seas"] = np.exp(s[mm-1]); m["sa"] = m.cases/m.seas
PHI = float(np.sum((m.cases-np.exp(X@b))**2/np.exp(X@b))/(len(m)-X.shape[1])); sm_["overdispersion_monthly"]=PHI; print("monthly over-dispersion", round(PHI,1))
sm_["seasonal_factor"] = {int(j+1): float(np.exp(s[j])) for j in range(12)}
def gi(d_days, L=60):
    a = np.arange(0, L+1)*30.44; c = 1-np.exp(-a/d_days); w = np.diff(c); return w/w.sum()       # w[0] = lag 1 month
def cori(I, d, win=6, a=1, sc=5):
    r0 = np.polyfit(np.arange(18), np.log(I[:18]), 1)[0]                                          # back-cast before June 2017
    pre = I[:3].mean()*np.exp(r0*np.arange(-60,0)); J = np.r_[pre, I]; w = gi(d)
    Lam = np.array([(w*J[i-1::-1][:60]).sum() for i in range(60,len(J))])
    phi = PHI                                                                                      # over-dispersion -> tempered likelihood
    out = []
    for k in range(win-1, len(I)):
        sI, sL = I[k-win+1:k+1].sum()/phi, Lam[k-win+1:k+1].sum()/phi
        out.append((k, *stats.gamma.ppf([.5,.025,.975], a+sI, scale=1/(1/sc+sL))))
    return pd.DataFrame(out, columns=["k","R","lo","hi"])
def wt(I, d):                                                                                      # Wallinga-Teunis cohort R, right-truncation corrected
    w = gi(d); n = len(I); R = np.zeros(n)
    for j in range(1,n):
        i = np.arange(max(0,j-60), j); p = I[i]*w[j-i-1]; R[i] += I[j]*w[j-i-1]*1.0/p.sum()
    F = np.array([w[:n-1-i].sum() for i in range(n)]); return np.where(F>.5, R/np.where(F>0,F,1), np.nan)
Rt = []
for d in (86,182,387):
    c = cori(m.sa.values, d); c["month"]=m.month.values[c.k]; c["D_days"]=d; c["method"]="Cori"; Rt.append(c)
Rt = pd.concat(Rt); W = pd.DataFrame({"month":m.month.values,"R":wt(m.sa.values,182)}); W.to_csv(O/"korea_wallinga_teunis.csv",index=False)
Rt = Rt[Rt.month>="2018-06-01"]; Rt.to_csv(O/"korea_Rt.csv", index=False)
yy = Rt.assign(y=pd.to_datetime(Rt.month).dt.year).groupby(["D_days","y"]).R.mean().unstack(0).round(3); print(yy)
sm_["Rt_year"] = {int(k):v for k,v in yy.to_dict("index").items()}
W["y"]=W.month.dt.year; print("Wallinga-Teunis, D=182:\n", W.groupby("y").R.mean().round(3).to_dict()); sm_["WT_year"]={int(k):float(v) for k,v in W.groupby("y").R.mean().items() if v==v}

# annual growth rates
tot = kr.sum(); ag = {y: float(np.log(tot[y]/tot[y-1])) for y in range(2019,2026)}; sm_["annual_log_growth"]=ag; print("annual log growth", {k:round(v,3) for k,v in ag.items()})
jn = lambda y: int(m[(m.month.dt.year==y)].cases[:11].sum()); sm_["JanNov_2025_2026"]=[jn(2025),jn(2026)]; print("Jan-Nov 2025, 2026:", jn(2025), jn(2026), "ratio", round(jn(2026)/jn(2025),4))

# ---- decomposition of the Korean rise ----
def kitagawa(y0,y1):
    n0,n1,c0,c1 = pop[y0],pop[y1],kr[y0],kr[y1]; m0,m1=c0/n0,c1/n1; s0,s1=n0/n0.sum(),n1/n1.sum(); r0,r1=(s0*m0).sum(),(s1*m1).sum()
    comp=((s1-s0)*(m0+m1)/2).sum(); rate=((m1-m0)*(s0+s1)/2).sum()
    return dict(crude0=r0*1e5, crude1=r1*1e5, composition=comp*1e5, rate=rate*1e5, share_composition=comp/(r1-r0))
sm_["kitagawa_2018_2025"]=kitagawa(2018,2025); print("Kitagawa 2018-2025", sm_["kitagawa_2018_2025"])
fac = pd.read_csv(D/"kdca_reporting_facilities.csv").set_index("year").facilities
a,bv = np.log(fac[2024]/fac[2018]), np.log(tot[2024]/tot[2018]); sm_["facility"]=dict(total_log=float(bv), facilities_log=float(a), share_facilities=float(a/bv),
   per_fac_2018=float(tot[2018]/fac[2018]), per_fac_2024=float(tot[2024]/fac[2024]), r_total=float(bv/6), r_intensity=float((bv-a)/6)); print(sm_["facility"])
for nm, r in (("all",bv/6),("intensity only",(bv-a)/6)): print("Korea 2018-24 R", nm, np.quantile(R_exp(r,Dur),[.5,.025,.975]).round(3))
sm_["R_kor_1824_all"]=qs(R_exp(bv/6,Dur)); sm_["R_kor_1824_intensity"]=qs(R_exp((bv-a)/6,Dur))
rate = (kr[range(2018,2026)]/pop[range(2018,2026)]*1e5).round(2); rate.to_csv(O/"korea_age_rates.csv"); print(rate)
std = (kr[2025]/pop[2025]*pop[2018]).sum()/pop[2018].sum()*1e5; sm_["agestd_2025_to_2018"]=float(std); print("2025 rate standardised to 2018 population:", round(std,1))
dth = pd.read_csv(D/"kdca_cre_deaths.csv", index_col=0).deaths; print("deaths / notifications %", (dth/tot[range(2017,2026)]*100).round(2).to_dict())
json.dump(sm_, open(O/"reproduction_summary.json","w"), indent=1)
