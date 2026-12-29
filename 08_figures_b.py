"""Figures 5-7: causal loop diagram, system dynamics fit and scenarios, sensitivity."""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
warnings.filterwarnings("ignore")
from figstyle import apply_figure_style, panel_letter
H=Path(__file__).resolve().parent; D=H/"data"; O=H/"output"; F=H/"figures"; F.mkdir(exist_ok=True)
apply_figure_style(sizes=(9,8,7))
B,OR,G,GY,P,R="#1F5FA8","#C8641B","#2F7D5B","#6B6B6B","#7A4E9E","#B3282D"
def save(fig,n): fig.savefig(F/n); print(n); plt.close(fig)
# ---------------- Fig 5: CLD ----------------
fig,a=plt.subplots(figsize=(7.2,5.0),dpi=300); fig.subplots_adjust(0,0,1,1); a.set_xlim(-.25,10.4); a.set_ylim(0,7.1); a.axis("off")
N={"ACQ":(5.1,4.35,"New carriers\n(acquisition)"),"CA":(3.3,2.55,"Carriers in\nacute hospitals"),"CL":(6.9,2.55,"Carriers\nin LTCHs"),"SUS":(5.1,6.45,"Uncolonised\ninpatients"),
 "AGE":(2.6,6.45,"Population\nageing"),"ABX":(7.7,6.45,"Antibiotic\nexposure"),"DET":(1.35,1.35,"Detection\n(screening, cultures)"),"ISO":(1.35,3.7,"Effective\nisolation"),"ROOM":(1.35,5.6,"Isolation rooms\nin use"),
 "NOT":(5.1,.55,"Notifications,\ninfections, deaths"),"RISK":(9.2,1.35,"Perceived\nrisk"),"IPC":(9.2,3.7,"IPC effort"),"FAT":(9.2,5.6,"Response\nfatigue")}
T={}
for k,(x,y,t) in N.items():
    ex=k in("AGE","ABX"); T[k]=a.text(x,y,t,ha="center",va="center",fontsize=8,style="italic" if ex else "normal",color=GY if ex else "k",bbox=dict(boxstyle="round,pad=.28",fc="white",ec=GY if ex else "#333",lw=.8,ls="--" if ex else "-"))
fig.canvas.draw()
def arr(u,v,sg,rad=0.,col="k",delay=False,off=(0,0)):
    p=FancyArrowPatch(N[u][:2],N[v][:2],connectionstyle=f"arc3,rad={rad}",arrowstyle="-|>",mutation_scale=11,lw=1.2,zorder=5,color=col,patchA=T[u].get_bbox_patch(),patchB=T[v].get_bbox_patch(),shrinkA=2,shrinkB=3); a.add_patch(p)
    x0,y0=N[u][:2]; x1,y1=N[v][:2]; cx,cy=(x0+x1)/2+rad*(y1-y0),(y0+y1)/2-rad*(x1-x0); q=lambda t:((1-t)**2*x0+2*t*(1-t)*cx+t*t*x1,(1-t)**2*y0+2*t*(1-t)*cy+t*t*y1)
    x,y=q(.60); a.text(x+off[0],y+off[1],sg,ha="center",va="center",fontsize=9,fontweight="bold",color=col,zorder=6,bbox=dict(boxstyle="circle,pad=.08",fc="white",ec="none"))
    if delay: x,y=q(.38); a.text(x,y,"||",ha="center",va="center",fontsize=9,fontweight="bold",color=col,rotation=0,zorder=6,bbox=dict(boxstyle="square,pad=.02",fc="white",ec="none"))
arr("ACQ","CA","+",.28,R); arr("CA","ACQ","+",.28,R); arr("ACQ","CL","+",-.28,R); arr("CL","ACQ","+",-.28,R)
arr("CA","CL","+",-.22,OR); arr("CL","CA","+",-.22,OR)
arr("ACQ","SUS","–",.35,G); arr("SUS","ACQ","+",.35,G); arr("AGE","SUS","+",0,GY); arr("ABX","ACQ","+",-.1,GY)
arr("CA","DET","+",0,B); arr("DET","ISO","+",0,B); arr("ISO","ACQ","–",-.12,B); arr("DET","ROOM","+",-.36,P,off=(0,0)); arr("ROOM","ISO","–",0,P)
arr("CA","NOT","+",.1,"#333"); arr("CL","NOT","+",-.1,"#333"); arr("DET","NOT","+",.12,"#333"); arr("NOT","RISK","+",.12,"#333",True); arr("RISK","IPC","+",0,"#333"); arr("IPC","ACQ","–",.12,"#333"); arr("IPC","FAT","+",.35,"#8A6D1D",True); arr("FAT","IPC","–",.35,"#8A6D1D")
for x,y,t,c in ((4.2,3.45,"R1",R),(6.0,3.45,"R1",R),(5.1,2.55,"R3",OR),(5.1,5.42,"B3",G),(2.45,3.55,"B2",B),(.99,4.72,"R2",P),(7.7,1.95,"B1","#333"),(9.2,4.67,"B4","#8A6D1D")): a.text(x,y,t,ha="center",va="center",fontsize=9,fontweight="bold",color="w",zorder=7,bbox=dict(boxstyle="circle,pad=.22",fc=c,ec="none"))
# Shows: Causal loop diagram of CRE spread and response in Korea: three reinforcing loops (transmission R1, room saturation R2, inter-facility transfer R3) and four balancing loops (risk response B1, detection B2, depletion B3, fatigue B4).
# Methods:
# 1. Drawn by hand from the structure of the stock-and-flow model
# 2. Signs give link polarity; double bars mark delays; dashed boxes are outside influences
save(fig,"fig5_cld.png")
# ---------------- Fig 6 ----------------
ft=pd.read_csv(O/"sd_fit.csv"); hi=pd.read_csv(O/"sd_history.csv"); sc=pd.read_csv(O/"sd_scenarios.csv"); se=pd.read_csv(O/"sd_series.csv")
fig=plt.figure(figsize=(7.2,7.6),layout="constrained"); gs=fig.add_gridspec(3,2,height_ratios=[1,1,1.45]); ax=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1]),fig.add_subplot(gs[2,:])]
def bnd(a,x,d,c,col,lab,ls="-",s=1): a.fill_between(x,d[c+"_lo"]*s,d[c+"_hi"]*s,color=col,alpha=.16,lw=0); a.plot(x,d[c]*s,color=col,lw=1.6,ls=ls,label=lab)
a=ax[0]; bnd(a,ft.year,ft,"fit",B,"Model","-",1e-3); a.plot(ft.year,ft.obs/1e3,"ko",ms=4,label="KDCA"); a.set_ylabel("Notifications per year\n(thousands)"); a.legend(loc="upper left"); a.set_ylim(0); a.set_xticks(range(2018,2027,2))
a=ax[1]; bnd(a,ft.year,ft,"ltch",OR,"Model",s=100); a.plot(ft.year,ft.ltch_obs*100,"ks",ms=4,label="KDCA"); a.set_ylabel("Share reported by\nLTCHs (%)"); a.legend(loc="upper left"); a.set_ylim(0); a.set_xticks(range(2018,2027,2))
a=ax[2]; bnd(a,ft.year,ft,"prevL",OR,"LTCHs","-",100); bnd(a,ft.year,ft,"prevA",B,"Acute hospitals","--",100); a.errorbar([2024],[24.3],yerr=[[6.8],[8.0]],fmt="ks",ms=4,capsize=2,label="Four LTCHs, 2023–24"); a.set_ylabel("Colonised inpatients (%)"); a.legend(loc="upper left",fontsize=7); a.set_ylim(0,72); a.set_xticks(range(2018,2027,2))
a=ax[3]
for n,c,ls,l in (("Status quo","k","-","Status quo"),("Acute admission screening 80%",B,"--","Acute screening"),("LTCH IPC bundle (-20% transmission)",OR,"-.","LTCH bundle"),("Coordinated package",R,"-","Coordinated")): d=se[se.scenario==n]; a.plot(d.t,d.notif/1e3,color=c,ls=ls,lw=1.6,label=l)
a.set_ylabel("Notifications per month\n(thousands)"); a.legend(loc="upper right",fontsize=7); a.set_xticks(range(2027,2033)); yl=a.get_ylim(); a.set_ylim(0,yl[1]*1.35)
a=ax[4]; d=sc[sc.scenario!="Status quo"].sort_values("d_inf",ascending=False).reset_index(drop=True); y=np.arange(len(d))
a.hlines(y+.16,d.d_inf_lo,d.d_inf_hi,color=R,lw=1.6); a.plot(d.d_inf,y+.16,"o",color=R,ms=5,label="Infections"); a.hlines(y-.16,d.d_notif_lo,d.d_notif_hi,color=B,lw=1.6); a.plot(d.d_notif,y-.16,"s",color=B,ms=5,mfc="w",label="Notifications"); a.axvline(0,color="k",lw=.8); a.set_yticks(y); a.set_yticklabels(d.scenario.str.replace("(-","(−",regex=False)); a.set_xlabel("Change over 2027–2031 compared with status quo (%)"); a.set_xscale("symlog",linthresh=100); a.set_xticks([-100,-75,-50,-25,0,25,50,100,300]); a.set_xticklabels(["−100","−75","−50","−25","0","25","50","100","300"]); a.minorticks_off(); a.grid(axis="x",color="#E9E9E9",lw=.6); a.set_axisbelow(True); a.legend(loc="upper right")
for x,l in zip(ax,"abcde"): panel_letter(x,l,dx=-.2 if x is not ax[4] else -.36)
# Shows: Stock-and-flow model: fit to notifications, LTCH share and prevalence; notifications under policies; and change in infections and notifications by policy. The coordinated package cuts infections most.
# Methods:
# 1. Model calibrated by sequential Monte Carlo to KDCA counts, LTCH shares, deaths and one LTCH survey
# 2. Policies phased in during 2027 and run to 2031 for 1,500 posterior draws
# 3. Lines are medians; bands and bars are 95% credible intervals
save(fig,"fig6_policy.png")
# ---------------- Fig 7 ----------------
oa=pd.read_csv(O/"sens_oat.csv").set_index("par"); pr=pd.read_csv(O/"sens_prcc.csv").set_index("par"); so=pd.read_csv(O/"sens_sobol.csv").set_index("par"); o=so.ST_infections.sort_values().index; y=np.arange(len(o))
fig,ax=plt.subplots(1,3,figsize=(7.2,4.4),layout="constrained",sharey=True)
a=ax[0]; a.barh(y,oa.hi_infections[o],.7,color=R,label="+30%"); a.barh(y,oa.lo_infections[o],.7,color="#A9C3E2",hatch="//",edgecolor="k",lw=.3,label="−30%"); a.axvline(0,color="k",lw=.7); a.set_yticks(y); a.set_yticklabels(oa.label[o]); a.set_xlabel("Change in infections (%)"); a.legend(loc="lower right")
a=ax[1]; a.hlines(y,pr.lo[o],pr.hi[o],color="k",lw=1); a.scatter(pr.prcc_infections[o],y,c=[R if v>0 else B for v in pr.prcc_infections[o]],s=22,zorder=3); a.axvline(0,color="k",lw=.7); a.set_xlim(-1.05,1.05); a.set_xlabel("Partial rank correlation")
a=ax[2]; a.barh(y+.19,so.ST_infections[o],.38,color=P,label="Total order",xerr=so.STc_infections[o],error_kw=dict(lw=.8)); a.barh(y-.19,so.S1_infections[o],.38,color="#D9CCE6",edgecolor="k",lw=.3,label="First order"); a.set_xlabel("Sobol index"); a.legend(loc="lower right"); a.set_xlim(0)
for x in ax: x.grid(axis="x",color="#E9E9E9",lw=.6); x.set_axisbelow(True)
for x,l,dx in zip(ax,"abc",(-.15,-.06,-.06)): panel_letter(x,l,dx=dx)
# Shows: Sensitivity of infections in 2027-2031: bars of one-at-a-time change, points of partial rank correlation, bars of Sobol indices, for 15 parameters.
# Methods:
# 1. Each parameter multiplied by 0.7 to 1.3 from January 2027, starting from the best-fitting draw
# 2. Partial rank correlation from 4,000 Latin hypercube runs with bootstrap 95% intervals
# 3. Sobol indices from 34,816 runs; error bars are 95% intervals
save(fig,"fig7_sensitivity.png")
