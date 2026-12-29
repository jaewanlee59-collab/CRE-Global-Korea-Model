"""Phase 3 - three model families + baselines, rolling-origin evaluation, tests, projection to December 2031."""
from pathlib import Path
import json, warnings
import numpy as np, pandas as pd, xgboost as xgb
from scipy import optimize, stats
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; D = HERE/"data"; O = HERE/"output"
NS = 1000; HMAX = 61
mon = pd.read_csv(D/"kdca_cre_monthly.csv", parse_dates=["month"]); full = mon[mon.complete]
y = np.log(full.cases.values.astype(float)); n = len(y); idx = pd.date_range("2017-06-01", periods=n+HMAX, freq="MS"); MO = idx.month.values
t2 = pd.read_csv(D/"seoul_t2m_monthly.csv", parse_dates=["month"]).set_index("month").t2m
sx = pd.read_csv(D/"oxcgrt_kor_stringency_monthly.csv", parse_dates=["month"]).set_index("month").stringency
strg = sx.reindex(idx).values; strg = np.where(idx<"2020-01-01", 0, strg); strg = np.where(np.isnan(strg), 0, strg)      # index discontinued Dec 2022
temp = t2.reindex(idx).values
kr = pd.read_csv(D/"kdca_cre_age_year.csv", index_col=0); kr.columns=kr.columns.astype(int)
pop = pd.read_csv(D/"korea_population_age.csv", index_col=0); pop.columns=pop.columns.astype(int)
POPM = np.array([[np.interp(d.year+(d.month-.5)/12, pop.columns+.5, pop.loc[a]) for a in pop.index] for d in idx])

def exog(T, H):
    """covariates known at origin T: future temperature = training climatology, future stringency = last value (0 after 2022)"""
    clim = np.array([np.nanmean(temp[:T][MO[:T]==m]) for m in range(1,13)])
    te = temp[:T+H].copy(); miss = np.isnan(te) | (np.arange(T+H)>=T); te[miss] = clim[MO[:T+H]-1][miss]; an = te-clim[MO[:T+H]-1]
    s = strg[:T+H].copy(); s[T:] = s[T-1]; return np.column_stack([an/2, s/50])

# ---------- 1. mechanistic: age-structured susceptible-colonised-susceptible model ----------
DM = 182/30.44; SUB = 3
def mech_run(p, T, v, dem):
    lb, lP, lC, a1, b1, a2, b2 = p; w = 2*np.pi*MO[:T]/12
    beta = np.exp(lb + a1*np.cos(w)+b1*np.sin(w)+a2*np.cos(2*w)+b2*np.sin(2*w)); P0 = np.exp(lP); C = np.exp(lC)*v; out = np.empty(T)
    Pt = P0*v[None,:]*dem[:T]; Ptot = Pt.sum(1); dt = 1/SUB
    for t in range(T):
        inc = 0.
        for _ in range(SUB):
            new = beta[t]*C.sum()*np.maximum(Pt[t]-C,0)/Ptot[t]*dt; C = C+new-C*dt/DM; inc += new.sum()
        out[t] = inc
    return np.log(np.maximum(out,1e-6))
last = {}
def mech_fit(T, H, rng, warm=True):
    yr = min(max(idx[T-1].year-1, 2018), 2025); v = kr[yr].values/kr[yr].sum(); dem = POPM/POPM[0]
    pr_m = np.array([np.log(1.12/DM), np.log(6e5), np.log(np.exp(y[:12]).mean()*DM*.8),0,0,0,0]); pr_s = np.array([.5,1.,.5,.3,.3,.3,.3]); s0 = .07
    f = lambda p: np.r_[(mech_run(p,T,v,dem)-y[:T])/s0, (p-pr_m)/pr_s]
    s = optimize.least_squares(f, last.get("p", pr_m) if warm else pr_m, method="trf", x_scale=pr_s, max_nfev=25); last["p"]=s.x
    res = y[:T]-mech_run(s.x,T,v,dem); rho = np.clip(np.corrcoef(res[1:],res[:-1])[0,1],0,.95); sig = np.std(res)*np.sqrt(1-rho**2)
    cov = np.linalg.pinv(s.jac.T@s.jac)*max(1,np.var(res)/s0**2)*(1+rho)/(1-rho)
    if H is None: return s.x, cov, res, rho
    nP = 150; ps = rng.multivariate_normal(s.x, cov, nP); base = np.array([mech_run(p,T+H,v,dem)[T:] for p in ps])
    e = np.zeros((NS,H)); c = np.full(NS,res[-1])
    for h in range(H): c = rho*c+sig*rng.standard_normal(NS); e[:,h]=c
    return base[rng.integers(0,nP,NS)]+e, res
# ---------- 2. statistical: SARIMAX ----------
ORDER = {}
def sarimax(T, H, rng):
    X = exog(T,H); keep = [0]+([1] if X[:T,1].std()>0 else [])
    m = SARIMAX(y[:T], exog=X[:T,keep], order=ORDER["o"], seasonal_order=(*ORDER["s"],12)).fit(disp=0, maxiter=60)
    s = m.simulate(H, repetitions=NS, anchor="end", exog=X[T:,keep], rng=rng)
    return np.asarray(s).reshape(H,NS).T, m.resid[13:]
def pick():                                                       # order chosen on the first training window only
    best=(1e9,)
    X=exog(48,1)[:48]
    for o in [(0,1,1),(1,1,0),(1,1,1),(2,1,0)]:
        for s in [(0,1,1),(1,0,0),(1,1,0)]:
            m=SARIMAX(y[:48],exog=X,order=o,seasonal_order=(*s,12)).fit(disp=0,maxiter=60); k=len(m.params); nn=m.nobs_effective
            a=(m.aic+2*k*(k+1)/(nn-k-1))/nn                       # per-observation AICc: differencing orders have different samples
            best=min(best,(a,o,s))
    ORDER.update(o=best[1],s=best[2]); print("SARIMAX order", best)
# ---------- 3. machine learning: gradient-boosted trees, recursive ----------
def feats(z, t, X): b=z[t-12:t].mean(); return [z[t-1]-b,z[t-2]-b,z[t-3]-b,z[t-6]-b,z[t-12]-b, z[t-3:t].mean()-z[t-12:t-9].mean(), np.sin(2*np.pi*MO[t]/12), np.cos(2*np.pi*MO[t]/12), X[t,0], X[t,1]], b
def xgbm(T, H, rng):
    X=exog(T,H); F,B=zip(*[feats(y,t,X) for t in range(12,T)]); F=np.array(F); tg=y[12:T]-np.array(B)
    mk=lambda: xgb.XGBRegressor(n_estimators=150,max_depth=2,learning_rate=.06,subsample=.8,colsample_bytree=.8,min_child_weight=3,reg_lambda=2,n_jobs=1,random_state=0)
    c=int(len(tg)*.7); r=tg[c:]-mk().fit(F[:c],tg[:c]).predict(F[c:]); r=r-r.mean()       # out-of-sample residuals drive the noise
    m=mk().fit(F,tg); K=200; Z=np.repeat(np.r_[y[:T],np.zeros(H)][None],K,0)
    for h in range(H):
        t=T+h; q=[feats(z,t,X) for z in Z]; Z[:,t]=m.predict(np.array([a for a,_ in q]))+np.array([b for _,b in q])+rng.choice(r,K)
    return Z[rng.integers(0,K,NS),T:], tg-m.predict(F)
# ---------- baselines ----------
def ets(T, H, rng):
    m=ETSModel(y[:T],error="add",trend="add",damped_trend=True,seasonal="add",seasonal_periods=12).fit(disp=0)
    return np.asarray(m.simulate(H,anchor="end",repetitions=NS,rng=rng)).reshape(H,NS).T, m.resid
def snaive(T, H, rng):
    g=(y[T-12:T]-y[T-24:T-12]).mean(); r=(y[12:T]-y[:T-12]); r=r-r.mean(); o=np.empty((NS,H))
    for h in range(H): k=h//12+1; o[:,h]=y[T-12+h%12]+k*g+rng.choice(r,(NS,k)).sum(1)
    return o, r
MODELS={"Mechanistic (age-structured SCS)":mech_fit,"SARIMAX":sarimax,"XGBoost":xgbm,"ETS (damped)":ets,"Seasonal naive + drift":snaive}
EN="Ensemble"; CORE=["Mechanistic (age-structured SCS)","SARIMAX","XGBoost","ETS (damped)"]
def allsamples(T,H,seed):
    S={k:f(T,H,np.random.default_rng([seed,i]))[0] for i,(k,f) in enumerate(MODELS.items())}
    S[EN]=np.concatenate([S[k][:NS//4] for k in CORE]); return S
def crps(s, o): s=np.sort(s); k=len(s); return np.abs(s-o).mean()-((2*np.arange(1,k+1)-k-1)*s).sum()/k**2

def main():
    # stationarity
    st=[]
    for nm,z in {"log cases":y,"first difference":np.diff(y),"seasonal difference":y[12:]-y[:-12],"first + seasonal difference":np.diff(y[12:]-y[:-12])}.items():
        a=adfuller(z,regression="ct" if nm=="log cases" else "c",autolag="AIC"); k=kpss(z,regression="ct" if nm=="log cases" else "c",nlags="auto"); st.append((nm,a[0],a[1],k[0],k[1]))
    st=pd.DataFrame(st,columns="series ADF ADF_p KPSS KPSS_p".split()); st.to_csv(O/"stationarity.csv",index=False); print(st.round(3).to_string(index=False))
    pick(); rec=[]
    for T in range(48,n):                                          # origins: May 2021 ... Oct 2026
        H=min(36,n-T); S=allsamples(T,H,T)
        for k,s in S.items():
            e=np.exp(s)
            for h in range(H):
                o=np.exp(y[T+h]); q=np.quantile(e[:,h],[.025,.25,.5,.75,.975]); rec.append((k,T,h+1,o,q[2],crps(e[:,h],o),q[0]<=o<=q[4],q[1]<=o<=q[3],np.log(q[2])-y[T+h],s[:,h].std()))
    R=pd.DataFrame(rec,columns="model origin h obs med crps in95 in50 lerr lsd".split()); R.to_csv(O/"cv_records.csv",index=False)
    R["ae"]=(R.med-R.obs).abs(); R["se"]=(R.med-R.obs)**2; R["sm"]=200*R.ae/(R.med+R.obs)
    bands={"1-3":(1,3),"4-6":(4,6),"7-12":(7,12),"13-24":(13,24),"25-36":(25,36)}; tb=[]
    for b,(a,c) in bands.items():
        g=R[R.h.between(a,c)].groupby("model"); x=pd.DataFrame({"RMSE":np.sqrt(g.se.mean()),"MAE":g.ae.mean(),"sMAPE":g.sm.mean(),"CRPS":g.crps.mean(),"cov95":g.in95.mean(),"cov50":g.in50.mean(),"bias_log":g.lerr.mean(),"n_origins":g.origin.nunique()})
        x["relCRPS"]=x.CRPS/x.CRPS["Seasonal naive + drift"]; x.insert(0,"horizon",b); tb.append(x.reset_index())
    tb=pd.concat(tb); tb.to_csv(O/"cv_metrics.csv",index=False); print(tb.round(3).to_string(index=False))
    # Diebold-Mariano (HLN) on CRPS and absolute error, mean loss over h=1..H per origin
    def dm(d,h):
        d=np.asarray(d); N=len(d); dc=d-d.mean(); L=h-1; v=(dc@dc)/N+2*sum((1-l/(L+1))*(dc[l:]@dc[:-l])/N for l in range(1,L+1)); v=max(v,1e-12)
        s=d.mean()/np.sqrt(v/N)*np.sqrt((N+1-2*h+h*(h-1)/N)/N); return s,2*stats.t.sf(abs(s),N-1)
    names=[*MODELS,EN]; dr=[]
    for h in (1,6,12):
        for loss in ("crps","ae"):
            P=R[R.h==h].pivot(index="origin",columns="model",values=loss)
            for i,a in enumerate(names):
                for b in names[i+1:]:
                    s,p=dm(P[a]-P[b],h); dr.append((h,loss,a,b,s,p,len(P)))
    dr=pd.DataFrame(dr,columns="h loss a b DM p n".split())
    dr["p_holm"]=np.nan
    for _,g in dr.groupby(["h","loss"]):
        o=g.p.sort_values(); k=len(o); dr.loc[o.index,"p_holm"]=np.minimum(1,np.maximum.accumulate(o.values*(k-np.arange(k))))
    dr.to_csv(O/"dm_tests.csv",index=False); print(dr[(dr.loss=="crps")].round(4).to_string(index=False))
    # final fits: residual tests + projection
    last.clear(); lb=[]; fin={}
    for i,(k,f) in enumerate(MODELS.items()):
        s,r=f(n,HMAX,np.random.default_rng([999,i])); fin[k]=s; q=acorr_ljungbox(r,lags=[12,24]); lb.append((k,*q.lb_stat,*q.lb_pvalue))
    lb=pd.DataFrame(lb,columns="model Q12 Q24 p12 p24".split()); lb.to_csv(O/"ljung_box.csv",index=False); print(lb.round(4).to_string(index=False))
    fin[EN]=np.concatenate([fin[k][:NS//4] for k in CORE])
    # horizon-specific recalibration of spread from rolling-origin errors
    out=[]; ann=[]; ks={}
    for k,s in fin.items():
        g=R[R.model==k].groupby("h"); f=(np.sqrt((g.lerr.apply(lambda e:(e**2).mean())))/g.lsd.mean()).rolling(6,min_periods=1).mean().clip(lower=1)
        fac=np.r_[f.values,np.full(HMAX-len(f),f.values[-6:].mean())]; ks[k]=float(fac[-1]); m=np.median(s,0); z=m+(s-m)*fac
        # rank-preserving; monthly errors inside a year stay correlated through the sampled paths
        for h in range(HMAX): q=np.exp(np.quantile(z[:,h],[.025,.1,.25,.5,.75,.9,.975])); out.append((k,idx[n+h],*q))
        for yv in range(2027,2032): c=[h for h in range(HMAX) if idx[n+h].year==yv]; a=np.exp(z[:,c]).sum(1); ann.append((k,yv,*np.quantile(a,[.5,.025,.1,.25,.75,.9,.975])))
        d=np.exp(z[:,0])+full.cases[full.month.dt.year==2026].sum(); ann.append((k,2026,*np.quantile(d,[.5,.025,.1,.25,.75,.9,.975])))
    pd.DataFrame(out,columns="model month q025 q10 q25 q50 q75 q90 q975".split()).to_csv(O/"projection_monthly.csv",index=False)
    ann=pd.DataFrame(ann,columns="model year q50 q025 q10 q25 q75 q90 q975".split()).sort_values(["model","year"]); ann.to_csv(O/"projection_annual.csv",index=False); print(ann.round(0).to_string(index=False)); print("spread multipliers",ks)
    p,cov,res,rho=mech_fit(n,None,None,False); sd=np.sqrt(np.diag(cov)); mp=dict(beta_per_month=float(np.exp(p[0])),R_mech=float(np.exp(p[0])*DM),R_lo=float(np.exp(p[0]-1.96*sd[0])*DM),R_hi=float(np.exp(p[0]+1.96*sd[0])*DM),pool=float(np.exp(p[1])),pool_lo=float(np.exp(p[1]-1.96*sd[1])),pool_hi=float(np.exp(p[1]+1.96*sd[1])),rho=float(rho),resid_sd=float(res.std()),order=str(ORDER),spread=ks)
    json.dump(mp,open(O/"forecast_summary.json","w"),indent=1); print(mp)
if __name__=="__main__": main()
