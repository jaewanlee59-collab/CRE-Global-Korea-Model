"""Phase 4.3 - local (OAT) and global (LHS-PRCC, Sobol) sensitivity of 2027-2031 outcomes.

Each parameter is multiplied by a factor from January 2027, starting from the calibrated end-2026 state, so the
question answered is "which lever moves the next five years", not "which parameter explains the past".
"""
from pathlib import Path
import importlib.util, json
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import qmc
from SALib.sample import sobol as ssob
from SALib.analyze import sobol as asob
HERE = Path(__file__).resolve().parent; O = HERE/"output"
s = importlib.util.spec_from_file_location("sd", HERE/"05_system_dynamics.py"); sd = importlib.util.module_from_spec(s); s.loader.exec_module(sd)
X = np.load(O/"sd_posterior_z.npy"); L = sd.loglik(X); z0 = X[np.argmax(L)][None]                    # maximum a posteriori draw
p0 = sd.nat(z0); _, S0 = sd.run(p0, sd.T0, 2027.)
FAC = {"bA":"Transmission, acute","bL":"Transmission, LTCH","losA":"Length of stay, acute","losL":"Length of stay, LTCH","NL":"LTCH beds occupied","D":"Carriage duration","tAL":"Carrier transfer acute→LTCH",
       "tLA":"Carrier transfer LTCH→acute","kap":"Readmission of carriers","zA":"Isolation effect, acute","zL":"Isolation effect, LTCH","sA1":"Screening, acute","sL1":"Screening, LTCH","iota":"Carrier status shared","sig":"Colonisation→infection rate"}
KS = list(FAC); LO, HI = .7, 1.3
def out(M):
    n = len(M); p = {k:np.repeat(v,n) for k,v in p0.items()}; S = {k:np.repeat(v,n) for k,v in S0.items()}
    for j,k in enumerate(KS):
        v = p[k]*M[:,j]; p[k] = np.minimum(v,.98) if sd.PRIOR[k][2]=="logit" else v
    Y,_ = sd.run(p, 2027., 2032., state=S); c = lambda j: sum(Y[y][j] for y in range(2027,2032)); return np.column_stack([c(3), c(0)+c(1), c(2)])      # infections, notifications, acquisitions
names = ["infections","notifications","acquisitions"]
b = out(np.ones((1,len(KS))))[0]; oat=[]
for j,k in enumerate(KS):
    M=np.ones((2,len(KS))); M[:,j]=[.9,1.1]; y=out(M); el=(np.log(y[1])-np.log(y[0]))/np.log(1.1/.9); M[:,j]=[LO,HI]; w=out(M)/b-1
    oat.append((k,FAC[k],*el,*(100*w[0]),*(100*w[1])))
oat=pd.DataFrame(oat,columns=["par","label"]+["el_"+n for n in names]+["lo_"+n for n in names]+["hi_"+n for n in names]); oat.to_csv(O/"sens_oat.csv",index=False)
U=qmc.scale(qmc.LatinHypercube(len(KS),seed=11).random(4000),LO,HI); y=out(U); pr=[]
def prcc(U,y):
    R=np.column_stack([stats.rankdata(U[:,j]) for j in range(U.shape[1])]); r=stats.rankdata(y); o=[]
    for j in range(U.shape[1]):
        A=np.column_stack([np.ones(len(r)),np.delete(R,j,1)]); e=lambda v:v-A@np.linalg.lstsq(A,v,rcond=None)[0]; o.append(np.corrcoef(e(R[:,j]),e(r))[0,1])
    return np.array(o)
g=np.random.default_rng(5); P={n:prcc(U,y[:,i]) for i,n in enumerate(names)}
B=np.array([prcc(U[ix],y[ix,0]) for ix in (g.integers(0,len(U),len(U)) for _ in range(200))])
pr=pd.DataFrame({"par":KS,"label":[FAC[k] for k in KS],**{"prcc_"+n:P[n] for n in names},"lo":np.quantile(B,.025,0),"hi":np.quantile(B,.975,0)}); pr.to_csv(O/"sens_prcc.csv",index=False)
prob={"num_vars":len(KS),"names":KS,"bounds":[[LO,HI]]*len(KS)}; Q=ssob.sample(prob,2048,calc_second_order=False,seed=7); yq=np.vstack([out(q) for q in np.array_split(Q,8)]); so=pd.DataFrame({"par":KS,"label":[FAC[k] for k in KS]})
for i,n in enumerate(names):
    a=asob.analyze(prob,yq[:,i],calc_second_order=False,seed=7); so["S1_"+n],so["S1c_"+n],so["ST_"+n],so["STc_"+n]=a["S1"],a["S1_conf"],a["ST"],a["ST_conf"]
so.to_csv(O/"sens_sobol.csv",index=False)
print("runs",len(Q)); print(oat[["label","el_infections","el_notifications"]].round(3).to_string(index=False)); print(pr.round(3).to_string(index=False)); print(so[["label","S1_infections","ST_infections","STc_infections","ST_notifications"]].round(3).to_string(index=False))
print("sum S1", so.S1_infections.sum().round(3))
