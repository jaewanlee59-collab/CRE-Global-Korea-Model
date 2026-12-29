"""Figures 1, 3 and 4: Korean epidemic, next-generation matrix, forecasts."""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, matplotlib.dates as mdt
from shapely.geometry import box
warnings.filterwarnings("ignore")
from figstyle import apply_figure_style, set_frame, panel_letter, lower_is_better
H = Path(__file__).resolve().parent; D=H/"data"; O=H/"output"; F=H/"figures"; F.mkdir(exist_ok=True)
apply_figure_style(sizes=(9,8,7))
B,OR,G,GY,P,R="#1F5FA8","#C8641B","#2F7D5B","#6B6B6B","#7A4E9E","#B3282D"
J=json.load(open(O/"reproduction_summary.json"))
def lab(ax,l,dx=-.16): panel_letter(ax,l,dx=dx)
def save(fig,n): fig.savefig(F/n); print(n); plt.close(fig)

# ---------------- Fig 1 ----------------
m=pd.read_csv(D/"kdca_cre_monthly.csv",parse_dates=["month"]); dth=pd.read_csv(D/"kdca_cre_deaths.csv"); rt=pd.read_csv(O/"korea_Rt.csv",parse_dates=["month"])
fig,ax=plt.subplots(2,2,figsize=(7.2,5.4),layout="constrained")
a=ax[0,0]; k=m[m.complete]; a.bar(k.month,k.cases/1e3,width=27,color="#A9C3E2"); a.plot(k.month,k.cases.rolling(12,center=True).mean()/1e3,color=B,lw=1.8,label="12-month mean"); q=m[~m.complete]; a.bar(q.month,q.cases/1e3,width=27,facecolor="none",edgecolor=GY,hatch="////",lw=.6,label="December 2026, incomplete")
a.set_ylabel("Notifications per month (thousands)"); a.legend(loc="upper left"); a.set_ylim(0,6.6)
a=ax[0,1]; h={}
for d,c,ls in ((86,G,"--"),(182,B,"-"),(387,OR,":")):
    x=rt[rt.D_days==d]; a.plot(x.month,x.R,color=c,ls=ls,lw=1.6,label=f"{d} days")
    if d==182: a.fill_between(x.month,x.lo,x.hi,color=c,alpha=.18,lw=0)
a.axhline(1,color="k",lw=.8); a.set_ylabel("Net reproduction number, $R_t$"); a.legend(title="Assumed mean carriage",loc="upper right"); a.set_ylim(.9,1.62)
a=ax[1,0]; ar=pd.read_csv(O/"korea_age_rates.csv",index_col=0); ys=[int(c) for c in ar.columns]
for g,c,mk in (("70+",R,"o"),("60-69",OR,"s"),("50-59",P,"^"),("40-49",B,"D"),("20-29",G,"v")):
    a.semilogy(ys,ar.loc[g],color=c,marker=mk,ms=4,lw=1.4); a.text(ys[-1]+.2,ar.loc[g].iloc[-1],g,color=c,va="center",fontsize=8)
a.set_xlim(2017.7,2026.6); a.set_yticks([2,5,10,20,50,100,200,500]); a.set_yticklabels(["2","5","10","20","50","100","200","500"]); a.minorticks_off(); a.grid(axis="y",color="#E6E6E6",lw=.6); a.set_axisbelow(True); a.set_ylabel("Notifications per 100,000 per year"); a.set_xticks(range(2018,2026,2))
a=ax[1,1]; K=J["kitagawa_2018_2025"]; f=J["facility"]
bars=[("Age structure",K["share_composition"]*100,OR),("Age-specific rates",100-K["share_composition"]*100,"#EBC3A5"),("More reporting\nfacilities",f["share_facilities"]*100,B),("More per\nfacility",100-f["share_facilities"]*100,"#A9C3E2")]
for i,(n,v,c) in zip((0,1,2.6,3.6),bars): a.bar(i,v,color=c,width=.8,edgecolor="k",lw=.4); a.text(i,v+2,f"{v:.0f}%",ha="center",fontsize=8)
a.set_xticks([0,1,2.6,3.6]); a.set_xticklabels([b[0].replace("Age-specific rates","Age-specific\nrates").replace("Age structure","Age\nstructure") for b in bars],fontsize=7); a.set_ylim(0,112); a.set_ylabel("Share of increase (%)")
a.text(.5,105,"Rate, 2018–2025",ha="center",fontsize=8); a.text(3.1,105,"Count, 2018–2024 (log scale)",ha="center",fontsize=8)
for x,l in zip(ax.flat,"abcd"): lab(x,l)
# Shows: Korean CRE epidemic 2017-2026: four panels, monthly notifications, Rt, rates by age, and two decompositions. More reporting facilities account for 63% of log growth 2018-2024.
# Methods:
# 1. Monthly CRE notifications from the KDCA portal, June 2017 to 28 December 2026
# 2. R(t) from seasonally adjusted counts by the renewal method, six-month windows, three assumed carriage durations; band is the 95% interval for 182 days
# 3. Rates use World Bank mid-year populations by age
# 4. Rise split by Kitagawa decomposition (age) and by log decomposition (reporting facilities)
save(fig,"fig1_korea.png")

# ---------------- Fig 3 ----------------
A=["0–9","10–19","20–29","30–39","40–49","50–59","60–69","70+"]; cm=pd.read_csv(O/"contact_matrix_8x8.csv",index_col=0).values; Kc=pd.read_csv(O/"ngm_community.csv",index_col=0).values; N=json.load(open(O/"ngm_summary.json"))
fig,ax=plt.subplots(2,2,figsize=(7.2,6.6),layout="constrained")
def heat(a,Z,cmp,fmt,cl,logn=False):
    n=mc.LogNorm(max(Z.min(),1e-3),Z.max()) if logn else mc.Normalize(0,Z.max()); im=a.imshow(Z,cmap=cmp,norm=n,origin="lower",aspect="auto")
    for i in range(8):
        for j in range(8):
            r,g_,b_,_=plt.get_cmap(cmp)(n(Z[i,j])); a.text(j,i,fmt(Z[i,j]),ha="center",va="center",fontsize=7,color="w" if .3*r+.59*g_+.11*b_<.55 else "k")
    a.set_xticks(range(8)); a.set_yticks(range(8)); a.set_xticklabels(A,rotation=45); a.set_yticklabels(A); cb=fig.colorbar(im,ax=a,shrink=.85); cb.set_label(cl); cb.ax.tick_params(labelsize=7); set_frame(a,"none"); a.tick_params(length=0)
heat(ax[0,0],cm,"Blues",lambda v:f"{v:.1f}","Contacts per person per day"); ax[0,0].set_xlabel("Age of contact (years)"); ax[0,0].set_ylabel("Age of person (years)")
heat(ax[0,1],Kc,"Purples",lambda v:f"{v:.2f}" if v>=.005 else "<.01","New carriers per carrier",True); ax[0,1].set_xlabel("Age of source (years)"); ax[0,1].set_ylabel("Age of new carrier (years)")
a=ax[1,0]; s1=list(N["sigma_rel_40_49_contact"].values()); s2=list(N["sigma_rel_40_49_percap"].values()); a.semilogy(range(8),s1,"o-",color=P,ms=5,label="Community contacts"); a.semilogy(range(8),s2,"s--",color=B,ms=4,mfc="w",label="Random ward mixing"); a.set_xticks(range(8)); a.set_xticklabels(A,rotation=45); a.set_yticks([.1,.3,1,3,10,30]); a.set_yticklabels(["0.1","0.3","1","3","10","30"]); a.minorticks_off(); a.grid(axis="y",color="#E6E6E6",lw=.6); a.set_ylabel("Relative risk per exposure (40–49 = 1)"); a.set_xlabel("Age (years)"); a.legend(loc="upper left")
a=ax[1,1]; pop=pd.read_csv(D/"korea_population_age.csv",index_col=0)["2026"].values; pop=100*pop/pop.sum(); el=100*np.array(list(N["by_structure"]["Community contacts (Prem 2021)"]["elasticity_infectee"].values())); v=100*np.array(list(N["v"].values())); x=np.arange(8)
a.bar(x-.27,pop,.27,color="#C9C9C9",label="Population"); a.bar(x,v,.27,color="#A9C3E2",hatch="//",edgecolor="k",lw=.3,label="Notifications"); a.bar(x+.27,el,.27,color=P,label="Contribution to $R$"); a.set_xticks(x); a.set_xticklabels(A,rotation=45); a.set_ylabel("Share (%)"); a.set_xlabel("Age (years)"); a.legend(loc="upper left"); a.set_ylim(0,78)
for x_,l in zip(ax.flat,"abcd"): lab(x_,l,-.2)
# Shows: Age-structured transmission in Korea: contact heatmap, next-generation matrix heatmap, relative risk by age, and shares by age. People aged 70+ are 14% of the population and 67% of the reproduction number under community contacts.
# Methods:
# 1. Synthetic contact matrix (Prem 2021) collapsed to eight KDCA age bands and made reciprocal with 2026 populations
# 2. Age-specific risk solved so that the matrix reproduces the 2024-2026 age distribution of notifications
# 3. Matrix scaled to the 2024-2026 mean net reproduction number of 1.07
# 4. Contribution is the elasticity of the dominant eigenvalue
save(fig,"fig3_ngm.png")

# ---------------- Fig 4 ----------------
cv=pd.read_csv(O/"cv_records.csv"); cv["ae"]=(cv.med-cv.obs).abs(); pj=pd.read_csv(O/"projection_monthly.csv",parse_dates=["month"]); an=pd.read_csv(O/"projection_annual.csv")
ST={"Ensemble":("k","-","Ensemble"),"Mechanistic (age-structured SCS)":(R,"-","Mechanistic"),"SARIMAX":(B,"--","SARIMAX"),"XGBoost":(G,"-.","XGBoost"),"ETS (damped)":(P,(0,(4,1,1,1,1,1)),"ETS (damped)"),"Seasonal naive + drift":(GY,":","Seasonal naive")}
fig,ax=plt.subplots(2,2,figsize=(7.2,5.8),layout="constrained")
a,b,c,d=ax.flat; base=cv[cv.model=="Seasonal naive + drift"].groupby("h").crps.mean().rolling(3,1,True).mean()
for k_,(co,ls,l) in ST.items():
    if k_!="Seasonal naive + drift": a.plot(cv[cv.model==k_].groupby("h").crps.mean().rolling(3,1,True).mean()/base,color=co,ls=ls,lw=1.5,label=l)
    b.plot(100*cv[cv.model==k_].groupby("h").in95.mean().rolling(3,1,True).mean(),color=co,ls=ls,lw=1.5,label=l)
a.axhline(1,color=GY,ls=":",lw=1.5); a.set_xlabel("Forecast horizon (months)"); a.set_ylabel("CRPS relative to seasonal naive"); a.set_xticks([1,6,12,18,24,30,36]); lower_is_better(a)
b.axhline(95,color="k",lw=.8); b.text(36,88.5,"",fontsize=7); b.set_ylim(0,104); b.set_xlabel("Forecast horizon (months)"); b.set_ylabel("95% interval coverage (%)"); b.set_xticks([1,6,12,18,24,30,36])
k=m[m.complete]; c.plot(k.month,k.cases/1e3,color=GY,lw=1); e=pj[pj.model=="Ensemble"]; c.fill_between(e.month,e.q025/1e3,e.q975/1e3,color="k",alpha=.10,lw=0,label="95%"); c.fill_between(e.month,e.q25/1e3,e.q75/1e3,color="k",alpha=.22,lw=0,label="50%"); c.plot(e.month,e.q50/1e3,color="k",lw=1.5,label="Median"); c.set_ylabel("Notifications per month (thousands)"); c.legend(title="Ensemble projection",loc="upper left"); c.xaxis.set_major_locator(mdt.YearLocator(3)); c.xaxis.set_major_formatter(mdt.DateFormatter("%Y"))
obs=pd.read_csv(D/"kdca_cre_age_year.csv",index_col=0).sum(); d.plot([int(i) for i in obs.index[1:]],obs.values[1:]/1e3,"o-",color=GY,ms=3,lw=1)
for i,(k_,(co,ls,l)) in enumerate(ST.items()): z=an[(an.model==k_)&(an.year>=2027)]; d.plot(z.year,z.q50/1e3,color=co,ls=ls,lw=1.5)
for k_,x_ in (("Mechanistic (age-structured SCS)",2031.35),("SARIMAX",2031.65)): pass
z=an[an.year==2031].set_index("model"); xs=dict(zip(ST,np.arange(6)*.42+2031.9))
for k_,(co,ls,l) in ST.items(): d.plot([xs[k_]]*2,[z.q10[k_]/1e3,z.q90[k_]/1e3],color=co,lw=2); d.plot(xs[k_],z.q50[k_]/1e3,"_",color=co,ms=7,mew=1.8)
d.text(2032.9,560,"80% interval, 2031",ha="center",fontsize=7); d.set_yscale("log"); d.set_ylim(10,700); d.set_yticks([10,20,50,100,200,500]); d.set_yticklabels(["10","20","50","100","200","500"]); d.minorticks_off(); d.set_xticks([2018,2021,2024,2027,2030]); d.set_ylabel("Notifications per year (thousands)")
hd,lb=b.get_legend_handles_labels(); fig.legend(hd,lb,loc="outside lower center",ncols=6,fontsize=7)
for x_,l in zip(ax.flat,"abcd"): lab(x_,l)
# Shows: Forecast skill and projection to 2031: line plots of relative CRPS and interval coverage by horizon, and of monthly and yearly notifications. The ensemble median for 2031 is 112 thousand.
# Methods:
# 1. Models refitted at every month from May 2021 to October 2026 and scored up to 36 months ahead (three-month running mean)
# 2. CRPS divided by that of a seasonal naive forecast with drift
# 3. Ensemble pools four models equally; intervals widened where past errors showed them too narrow
# 4. Vertical bars at right are 80% intervals for 2031
save(fig,"fig4_forecast.png")
