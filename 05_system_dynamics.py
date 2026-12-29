"""Phase 4 - stock-and-flow model of CRE in acute hospitals (A), long-term care hospitals (L) and the community (M).

Stocks: UA, QA, UL, QL (undetected / detected-and-isolated carriers), MU, MD (discharged carriers, unknown / known),
P (perceived risk), F (response fatigue). Time unit: day. All arrays are vectorised over parameter draws.
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parent; D = HERE/"data"; O = HERE/"output"
T0 = 2017.5; DT = 2.0                                                  # start mid-2017, 2-day steps

# name: (low, high) = central 95% of the prior (log-normal, or logit-normal for shares); basis
PRIOR = {
 "bA":  (.01,.15,"log","acute transmission rate /day - free"),
 "bL":  (.002,.03,"log","LTCH transmission rate /day - free"),
 "losA":(6,11,"log","acute stay, days - assumption"),
 "losL":(90,240,"log","LTCH stay, days - assumption"),
 "NA":  (3.0e5,4.0e5,"log","occupied acute beds - World Bank 12.81 beds/1000, split assumed"),
 "NL":  (1.8e5,2.6e5,"log","occupied LTCH beds - as above"),
 "D":   (86,387,"log","carriage duration, days - Singapore and Jerusalem cohorts"),
 "tAL": (.05,.30,"logit","share of carriers leaving acute care for an LTCH - assumption"),
 "tLA": (.30,.70,"logit","share of LTCH leavers going to acute care - assumption"),
 "kap": (1/240,1/60,"log","readmission rate of discharged carriers /day - assumption"),
 "zA":  (.30,.80,"logit","relative reduction in transmission by isolation, acute - assumption"),
 "zL":  (.10,.50,"logit","same, LTCH (multi-bed rooms) - assumption"),
 "dA":  (.002,.05,"log","detection by clinical culture, acute /day - free"),
 "dL":  (.00002,.002,"log","detection by clinical culture, LTCH /day - free"),
 "sA0": (.002,.10,"logit","acute admission screening detecting carriers, 2017 - free"),
 "sA1": (.02,.50,"logit","same, 2026 - free"),
 "sL0": (.002,.05,"logit","LTCH screening, 2017 - free"),
 "sL1": (.02,.60,"logit","same, 2026 - free"),
 "tmA": (2019.,2026.,"norm","midpoint of acute screening ramp - free"),
 "tm":  (2021.,2024.5,"norm","midpoint of LTCH screening ramp - LTCH infection-control fee began July 2023"),
 "iota":(.10,.60,"logit","known carriers isolated on readmission or transfer - assumption"),
 "xL0": (.02,.20,"logit","LTCH prevalence mid-2017 - free"),
 "xA0": (.003,.04,"logit","acute prevalence mid-2017 - free"),
 "h1":  (.02,.30,"logit","maximum extra IPC effect from perceived risk - assumption"),
 "sig": (.0005,.003,"log","clinical infection rate among inpatient carriers /day - 16.5% cumulative risk"),
 "cfr": (.01,.06,"logit","reported deaths per detected carrier - KDCA 1.2-2.0% of notifications"),
}
K = list(PRIOR); NPAR = len(K)
lg = lambda p: np.log(p/(1-p)); il = lambda x: 1/(1+np.exp(-x)); TR = {"log":(np.log,np.exp),"logit":(lg,il),"norm":(lambda x:x,lambda x:x)}
MU = np.array([(TR[v[2]][0](v[0])+TR[v[2]][0](v[1]))/2 for v in PRIOR.values()]); SD = np.array([(TR[v[2]][0](v[1])-TR[v[2]][0](v[0]))/3.92 for v in PRIOR.values()])
def nat(z): return {k:TR[PRIOR[k][2]][1](z[...,i]) for i,k in enumerate(K)}

def run(p, t0, t1, state=None, pol=None, record=False):
    """integrate; pol(t, p, S) returns multipliers/levels for policy scenarios; returns annual flows"""
    n = len(p["bA"]); z = np.zeros(n)
    if state is None:
        UA,UL = p["xA0"]*p["NA"], p["xL0"]*p["NL"]; S = dict(UA=UA,QA=z+.05*UA,UL=UL,QL=z+.01*UL,MU=UA/p["losA"]*p["D"]*.3,MD=z.copy(),P=z+.1,F=z.copy(),nr=z+30.,mem=z.copy())
    else: S = {k:v.copy() for k,v in state.items()}
    N = int(round((t1-t0)*365.25/DT)); ys = {}; rec=[]
    muA,muL,cl = 1/p["losA"],1/p["losL"],1/p["D"]; KISO = .02*p["NA"]
    for i in range(N):
        t = t0+i*DT/365.25; q = pol(t,p,S) if pol else {}
        rampA = il((min(t,2026.99)-p["tmA"])/1.2); rampL = il((np.minimum(t,2026.99)-p["tm"])/.6)
        sA = np.maximum(p["sA0"]+(p["sA1"]-p["sA0"])*rampA, q.get("sA",0)); sL = np.maximum(p["sL0"]+(p["sL1"]-p["sL0"])*rampL, q.get("sL",0)); io = np.maximum(p["iota"], q.get("iota",0))
        ipc = 1-p["h1"]*S["P"]*(1-S["F"]); fA = ipc*q.get("mA",1); fL = ipc*q.get("mL",1)
        zA = p["zA"]/(1+S["QA"]/KISO/4); zL = p["zL"]                                                     # isolation dilutes as rooms fill (R3)
        SA,SL = np.maximum(p["NA"]-S["UA"]-S["QA"],0)/p["NA"], np.maximum(p["NL"]-S["UL"]-S["QL"],0)/p["NL"]
        aA = p["bA"]*fA*SA*(S["UA"]+(1-zA)*S["QA"]); aL = p["bL"]*fL*SL*(S["UL"]+(1-zL)*S["QL"])
        eU,eQ,gU,gQ = muA*S["UA"],muA*S["QA"],muL*S["UL"],muL*S["QL"]; tAL,tLA = p["tAL"],p["tLA"]; clr = cl*q.get("clr",1)
        inA_U = tLA*gU+p["kap"]*.9*S["MU"]; inA_K = tLA*gQ+p["kap"]*.9*S["MD"]; inL_U = tAL*eU+p["kap"]*.1*S["MU"]; inL_K = tAL*eQ+p["kap"]*.1*S["MD"]
        nA = sA*inA_U+p["dA"]*S["UA"]; nL = sL*inL_U+p["dL"]*S["UL"]                                      # first detections = notifications
        dUA = aA+(1-sA)*inA_U+(1-io)*(1-sA)*inA_K-eU-p["dA"]*S["UA"]-clr*S["UA"]; dQA = nA+(io+(1-io)*sA)*inA_K-eQ-clr*S["QA"]
        dUL = aL+(1-sL)*inL_U+(1-io)*(1-sL)*inL_K-gU-p["dL"]*S["UL"]-clr*S["UL"]; dQL = nL+(io+(1-io)*sL)*inL_K-gQ-clr*S["QL"]
        dMU = (1-tAL)*eU+(1-tLA)*gU-(p["kap"]+clr)*S["MU"]; dMD = (1-tAL)*eQ+(1-tLA)*gQ-(p["kap"]+clr)*S["MD"]
        nr = nA+nL; dnr = (nr-S["nr"])/90; Ps = S["nr"]/(S["nr"]+100); dP = (Ps-S["P"])/180; dF = S["P"]*(1-S["F"])/1500-S["F"]/1000
        inf = p["sig"]*(S["UA"]+S["QA"]+.4*(S["UL"]+S["QL"]))
        for k,d in (("UA",dUA),("QA",dQA),("UL",dUL),("QL",dQL),("MU",dMU),("MD",dMD),("nr",dnr),("P",dP),("F",dF)): S[k] = S[k]+DT*d
        y = int(np.floor(t+1e-9)); a = ys.setdefault(y,[z.copy() for _ in range(6)]); xL=(S["UL"]+S["QL"])/p["NL"]; xA=(S["UA"]+S["QA"])/p["NA"]
        for j,v in enumerate((nA,nL,aA+aL,inf)): a[j] += v*DT
        a[4] += xA*DT/365.25; a[5] += xL*DT/365.25
        if record and i%15==0: rec.append((t,nr*30.44,xA,xL,S["P"],S["F"],(aA+aL)*30.44,inf*30.44))
    return ({y:np.array(a) for y,a in ys.items()}, S, rec) if record else ({y:np.array(a) for y,a in ys.items()}, S)

kr = pd.read_csv(D/"kdca_cre_age_year.csv", index_col=0).sum(); OBS = {int(k):float(v) for k,v in kr.items()}; OBS[2026] = 54879+450.   # Dec 2026: 3 days + late reports, small allowance
LT = pd.read_csv(D/"kdca_ltch_share.csv").set_index("year").ltch_share.to_dict(); DEA = pd.read_csv(D/"kdca_cre_deaths.csv",index_col=0).deaths.to_dict()
def loglik(z):
    p = nat(z); Y,_ = run(p,T0,2027.); L = -.5*(((z-MU)/SD)**2).sum(1)
    for y in range(2018,2027): n=Y[y][0]+Y[y][1]; L += stats.norm.logpdf(np.log(n/OBS[y]),0,.06)
    for y,s in LT.items(): L += stats.norm.logpdf(lg(np.clip(Y[y][1]/(Y[y][0]+Y[y][1]),1e-6,1-1e-6))-lg(s),0,.12)
    L += stats.binom.logpmf(34,140,np.clip(Y[2024][5],1e-6,1-1e-6))                                       # LTCH colonisation prevalence 24.3%
    L += stats.norm.logpdf(np.log(Y[2024][4]/.033),0,.5)                                                   # acute prevalence ~3.3%, weak
    for y in range(2019,2026): L += stats.norm.logpdf(np.log(p["cfr"]*(Y[y][0]+Y[y][1])/DEA[y]),0,.25)
    return np.where(np.isfinite(L),L,-1e9)

def smc(N=1500, seed=1, target=.6, moves=25, final=120):
    """adaptive-tempering sequential Monte Carlo (prior -> posterior) with population-covariance random-walk moves"""
    g = np.random.default_rng(seed); z = MU+SD*g.standard_normal((N,NPAR)); lp = lambda z: -.5*(((z-MU)/SD)**2).sum(1)
    P = lp(z); L = np.maximum(loglik(z)-P,-1e6); t = 0.; stage = 0; sc = 1.0
    while True:
        lo,hi = t,1.                                                                    # next temperature: relative ESS = target
        ess = lambda u: (lambda w:(w.sum()**2/(w**2).sum())/N)(np.exp((u-t)*(L-L.max())))
        if ess(1.)>=target: u=1.
        else:
            for _ in range(50): m=(lo+hi)/2; lo,hi=(m,hi) if ess(m)>target else (lo,m)
            u=lo
        w=np.exp((u-t)*(L-L.max())); ix=np.searchsorted(np.cumsum(w/w.sum()),(np.arange(N)+g.random())/N).clip(0,N-1); z,L,P=z[ix],L[ix],P[ix]; t=u; stage+=1
        acc=0; nm = final if t>=1 else moves
        for k in range(nm):
            C=np.linalg.cholesky(np.cov(z.T)+1e-8*np.eye(NPAR)); q=z+sc*2.38/np.sqrt(NPAR)*g.choice([.2,.6,1.],(N,1))*(g.standard_normal(z.shape)@C.T)
            Pq=lp(q); Lq=np.maximum(loglik(q)-Pq,-1e6); ok=np.log(g.random(N))<t*(Lq-L)+Pq-P; z=np.where(ok[:,None],q,z); L=np.where(ok,Lq,L); P=np.where(ok,Pq,P); acc+=ok.mean()/nm
        sc=float(np.clip(sc*np.exp(acc-.25),.2,2)); print(f"stage {stage} temperature {t:.4g} acceptance {acc:.2f} mean loglik {L.mean():.2f}",flush=True)
        if t>=1: return z, acc, len(np.unique(z[:,0]))

def sysR(p, sA, sL, xA, xL):
    """rho(F V^-1) over (UA,QA,UL,QL,MU,MD); isolation and screening as given; xA,xL = prevalence depleting susceptibles"""
    n=len(p["bA"]); out=np.empty(n)
    for i in range(n):
        g=lambda k: p[k][i]; muA,muL,c,k=1/g("losA"),1/g("losL"),1/g("D"),g("kap"); io=g("iota"); a,b=g("tAL"),g("tLA"); s,l=sA[i],sL[i]
        T=np.zeros((6,6)); T[0,0]=g("bA")*(1-xA[i]); T[0,1]=T[0,0]*(1-g("zA")); T[2,2]=g("bL")*(1-xL[i]); T[2,3]=T[2,2]*(1-g("zL"))
        J=np.zeros((6,6))                                                                                  # J[to,from]
        J[0,0]-=muA+g("dA")+c; J[1,0]+=g("dA"); J[1,1]-=muA+c; J[2,2]-=muL+g("dL")+c; J[3,2]+=g("dL"); J[3,3]-=muL+c; J[4,4]-=k+c; J[5,5]-=k+c
        U=lambda fr,r,scr,to: (J.__setitem__((to,fr),J[to,fr]+r*(1-scr)), J.__setitem__((to+1,fr),J[to+1,fr]+r*scr))
        U(2,muL*b,s,0); U(4,k*.9,s,0); U(3,muL*b,io+(1-io)*s,0); U(5,k*.9,io+(1-io)*s,0); U(0,muA*a,l,2); U(4,k*.1,l,2); U(1,muA*a,io+(1-io)*l,2); U(5,k*.1,io+(1-io)*l,2)
        J[4,0]+=muA*(1-a); J[4,2]+=muL*(1-b); J[5,1]+=muA*(1-a); J[5,3]+=muL*(1-b)
        out[i]=np.max(np.abs(np.linalg.eigvals(T@np.linalg.inv(-J))))
    return out

# ----- policy scenarios from January 2027, phased in over 12 months -----
ph = lambda t: float(np.clip(t-2027,0,1))
def lev(t,p,k1,target):
    b = p[k1]; return b+(np.maximum(target,b)-b)*ph(t)
def adaptive(t,p,S):
    on = S["mem"]; th = S.setdefault("ref",S["nr"].copy()); on = np.where(S["nr"]>1.0*th,1.,np.where(S["nr"]<.85*th,0.,on)); S["mem"]=on; return dict(mA=1-.2*on*(1-S["F"]),mL=1-.2*on*(1-S["F"]))
SCEN = {
 "Status quo": lambda t,p,S:{},
 "Acute admission screening 80%": lambda t,p,S:dict(sA=lev(t,p,"sA1",.8)),
 "LTCH admission screening 80%": lambda t,p,S:dict(sL=lev(t,p,"sL1",.8)),
 "Carrier status shared at transfer 90%": lambda t,p,S:dict(iota=lev(t,p,"iota",.9)),
 "Acute IPC bundle (-20% transmission)": lambda t,p,S:dict(mA=1-.2*ph(t)),
 "LTCH IPC bundle (-20% transmission)": lambda t,p,S:dict(mL=1-.2*ph(t)),
 "Adaptive IPC surge (trigger, fatigue)": adaptive,
 "Stewardship (carriage 20% shorter)": lambda t,p,S:dict(clr=1+.25*ph(t)),
 "Coordinated package": lambda t,p,S:dict(sA=lev(t,p,"sA1",.8),sL=lev(t,p,"sL1",.8),iota=lev(t,p,"iota",.9),mA=1-.2*ph(t),mL=1-.2*ph(t)),
}
if __name__=="__main__":
    np.seterr(all="ignore"); runs=[smc(seed=k) for k in (1,2)]                          # two independent populations = convergence check
    X=np.vstack([r[0] for r in runs]); acc=float(np.mean([r[1] for r in runs])); m=np.array([r[0].mean(0) for r in runs]); W=np.mean([r[0].var(0,ddof=1) for r in runs],0)
    n_=len(runs[0][0]); Rh=np.sqrt((n_-1)/n_+m.var(0,ddof=1)/W); print("max R-hat between runs",Rh.max().round(3),"unique",[r[2] for r in runs]); np.save(O/"sd_posterior_z.npy",X)
    g=np.random.default_rng(3); Z=X[g.choice(len(X),1500,replace=False)]; p=nat(Z)
    post=pd.DataFrame({"parameter":K,"prior_lo":[v[0] for v in PRIOR.values()],"prior_hi":[v[1] for v in PRIOR.values()],"basis":[v[3] for v in PRIOR.values()],
        "post_median":[np.median(p[k]) for k in K],"post_lo":[np.quantile(p[k],.025) for k in K],"post_hi":[np.quantile(p[k],.975) for k in K],"contraction":1-X.std(0)**2/SD**2,"Rhat":Rh})
    post.to_csv(O/"sd_posterior.csv",index=False); print(post.drop(columns="basis").round(4).to_string(index=False))
    Y,S,rec=run(p,T0,2027.,record=True); q=lambda x:[float(v) for v in np.quantile(x,[.5,.025,.975])]
    fit=pd.DataFrame([(y,OBS.get(y),*q(Y[y][0]+Y[y][1]),LT.get(y),*q(Y[y][1]/(Y[y][0]+Y[y][1])),*q(Y[y][4]),*q(Y[y][5]),*q(Y[y][2]),*q((Y[y][0]+Y[y][1])/Y[y][2])) for y in range(2018,2027)],
        columns=["year","obs","fit","fit_lo","fit_hi","ltch_obs","ltch","ltch_lo","ltch_hi","prevA","prevA_lo","prevA_hi","prevL","prevL_lo","prevL_hi","acq","acq_lo","acq_hi","det","det_lo","det_hi"]); fit.to_csv(O/"sd_fit.csv",index=False); print(fit.round(3).to_string(index=False))
    tt=np.array([r[0] for r in rec]); sR={}
    zero=np.zeros(1500); sA1=p["sA0"]+(p["sA1"]-p["sA0"])*il((2026.99-p["tmA"])/1.2); sL1=p["sL0"]+(p["sL1"]-p["sL0"])*il((2026.99-p["tm"])/.6)
    noiso={**p,"zA":zero,"zL":zero}; ipc=1-p["h1"]*S["P"]*(1-S["F"]); eff={**p,"bA":p["bA"]*ipc,"bL":p["bL"]*ipc}
    xA,xL=(S["UA"]+S["QA"])/p["NA"],(S["UL"]+S["QL"])/p["NL"]
    sR["R0_no_control"]=q(sysR(noiso,zero,zero,zero,zero)); sR["Rc_2026_controls_no_depletion"]=q(sysR(eff,sA1,sL1,zero,zero)); sR["Re_2026"]=q(sysR(eff,sA1,sL1,xA,xL))
    onlyA={**eff,"bL":zero}; onlyL={**eff,"bA":zero}; sR["R_acute_only"]=q(sysR(onlyA,sA1,sL1,zero,zero)); sR["R_ltch_only"]=q(sysR(onlyL,sA1,sL1,zero,zero)); print(sR)
    ac=Y[2026][2]; bL=eff["bL"]*(1-xL)*(S["UL"]+(1-p["zL"])*S["QL"]); bA=eff["bA"]*(1-xA)*(S["UA"]+(1-p["zA"])*S["QA"]); sR["share_acq_LTCH"]=q(bL/(bL+bA))
    # reported vs true growth
    tr=np.log(Y[2025][2]/Y[2018][2])/7; rp=np.log((Y[2025][0]+Y[2025][1])/(Y[2018][0]+Y[2018][1]))/7; sR["growth_true"]=q(tr); sR["growth_reported"]=q(rp); sR["share_growth_ascertainment"]=q(1-tr/rp); print({k:sR[k] for k in ("share_acq_LTCH","growth_true","growth_reported","share_growth_ascertainment")})
    # scenarios
    res=[]; ser=[]; base=None
    for nm,f in SCEN.items():
        Ys,_,rc=run(p,2027.,2032.,state=S,pol=f,record=True); cum=lambda j:sum(Ys[y][j] for y in range(2027,2032)); v=dict(notif=cum(0)+cum(1),acq=cum(2),inf=cum(3),deaths=p["cfr"]*(cum(0)+cum(1)),prevL=Ys[2031][5],prevA=Ys[2031][4],notif27=Ys[2027][0]+Ys[2027][1],notif31=Ys[2031][0]+Ys[2031][1])
        if base is None: base=v
        res.append((nm,*sum([q(v[k]) for k in ("notif","acq","inf","prevL","prevA","notif27","notif31")],[]),*q(100*(v["notif"]/base["notif"]-1)),*q(100*(v["acq"]/base["acq"]-1)),*q(100*(v["inf"]/base["inf"]-1)),*q(100*(v["notif27"]/base["notif27"]-1))))
        for r in rc: ser.append((nm,r[0],*q(r[1]),*q(r[3]),*q(r[7])))
    cols=["scenario"]+[f"{k}{s}" for k in ("notif","acq","inf","prevL","prevA","notif27","notif31","d_notif","d_acq","d_inf","d_notif27") for s in ("","_lo","_hi")]
    res=pd.DataFrame(res,columns=cols); res.to_csv(O/"sd_scenarios.csv",index=False); pd.DataFrame(ser,columns="scenario t notif notif_lo notif_hi prevL prevL_lo prevL_hi inf inf_lo inf_hi".split()).to_csv(O/"sd_series.csv",index=False)
    pd.DataFrame([(r[0],*q(r[1]),*q(r[2]),*q(r[3]),*q(r[4]),*q(r[5]),*q(r[6])) for r in rec],columns=["t"]+[k+s for k in ("notif","prevA","prevL","P","F","acq") for s in ("","_lo","_hi")]).to_csv(O/"sd_history.csv",index=False)
    print(res[["scenario","notif","acq","inf","prevL","d_notif","d_notif_lo","d_notif_hi","d_acq","d_acq_lo","d_acq_hi","d_inf","d_inf_lo","d_inf_hi","d_notif27"]].round(3).to_string(index=False))
    json.dump({**sR,"acceptance":acc,"max_Rhat":float(Rh.max())},open(O/"sd_summary.json","w"),indent=1)
