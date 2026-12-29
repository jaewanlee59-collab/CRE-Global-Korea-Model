"""Figure 2: global resistance level and net reproduction numbers."""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc
from shapely.geometry import box
warnings.filterwarnings("ignore")
from figstyle import apply_figure_style, set_frame
H = Path(__file__).resolve().parent; D=H/"data"; O=H/"output"; F=H/"figures"
apply_figure_style(sizes=(9,8,7))
B,GY,R,P="#1F5FA8","#6B6B6B","#B3282D","#7A4E9E"
C=pd.read_csv(O/"country_R.csv"); W=pd.read_csv(O/"national_non_eea_R.csv"); T=pd.read_csv(O/"who_region_R.csv").set_index("region"); G=pd.read_csv(D/"who_glass_crkp_bsi_2023.csv")
J=json.load(open(O/"reproduction_summary.json")); S=json.load(open(O/"global_summary.json"))
A=pd.concat([C[["iso3","R"]],W[["iso3","R"]]])
w=gpd.read_file(D/"ne_50m_admin_0_countries.geojson"); w=w[w.ADM0_A3!="ATA"]
print("not on the map:", set(G.iso3)-set(w.ADM0_A3), set(A.iso3)-set(w.ADM0_A3))
w=w.merge(G[["iso3","pct"]],left_on="ADM0_A3",right_on="iso3",how="left").drop(columns="iso3").merge(A,left_on="ADM0_A3",right_on="iso3",how="left")
cr=plt.get_cmap("RdBu_r"); nr=mc.TwoSlopeNorm(1.0,.85,1.30); cl=plt.get_cmap("OrRd"); nl=mc.Normalize(0,75)
fig=plt.figure(figsize=(7.2,9.0)); gs=fig.add_gridspec(3,2,height_ratios=[1,1,1.12],width_ratios=[1,1.02],hspace=.10,wspace=.62,left=.02,right=.98,top=.985,bottom=.055)
ww=w.to_crs("+proj=robin")
def world(ax,col,cmap,norm,letter,label,ticks,note):
    ww[ww[col].isna()].plot(ax=ax,color="#EFEFEF",edgecolor="#BDBDBD",lw=.25,hatch="//////"); k=ww[ww[col].notna()]; k.plot(ax=ax,column=col,cmap=cmap,norm=norm,edgecolor="#444",lw=.3)
    small=k[k.area<3e10]; pt=small.representative_point(); ax.scatter(pt.x,pt.y,c=small[col],cmap=cmap,norm=norm,s=13,edgecolor="#444",lw=.4,zorder=4)
    ax.set_axis_off(); ax.set_ylim(-6.3e6,8.7e6); ca=ax.inset_axes([.03,.10,.25,.045]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=ca,orientation="horizontal",ticks=ticks); cb.set_label(label,fontsize=8); cb.ax.tick_params(labelsize=7)
    ax.text(.03,.27,note,transform=ax.transAxes,fontsize=8); ax.text(0,.97,letter,transform=ax.transAxes,fontweight="bold",fontsize=10,va="top")
a=fig.add_subplot(gs[0,:]); world(a,"pct",cl,nl,"a","Resistant to imipenem, 2023 (%)",[0,25,50,75],"Hatched: no estimate")
b=fig.add_subplot(gs[1,:]); world(b,"R",cr,nr,"b","Net reproduction number",[.85,1,1.1,1.2,1.3],"Hatched: no usable series")
gpd.GeoSeries([box(-25,34,45,72).segmentize(1)],crs=4326).to_crs("+proj=robin").boundary.plot(ax=b,color="k",lw=.8); b.set_ylim(-6.3e6,8.7e6)
c=fig.add_subplot(gs[2,0]); we=gpd.clip(w,box(-25,33,50,72)).to_crs("EPSG:3035"); we[we.R.isna()].plot(ax=c,color="#EFEFEF",edgecolor="#BDBDBD",lw=.25,hatch="//////"); we[we.R.notna()].plot(ax=c,column="R",cmap=cr,norm=nr,edgecolor="#444",lw=.4); c.set_xlim(2.5e6,6.6e6); c.set_ylim(1.35e6,5.45e6); c.set_xticks([]); c.set_yticks([]); c.set_xlabel(""); c.set_ylabel(""); set_frame(c,"boxed"); c.text(-.02,1.03,"c",transform=c.transAxes,fontweight="bold",fontsize=10)
d=fig.add_subplot(gs[2,1]); k=C[C.iso3=="KOR"].iloc[0]
nat=[(r.country,r.R,r.R_lo,r.R_hi) for r in W.itertuples()]+[("South Korea",k.R,k.R_lo,k.R_hi)]; nat=sorted(nat,key=lambda x:x[1])
reg=[(n,*T.loc[n,["R","R_lo","R_hi"]]) for n in T.drop("Global").sort_values("R").index]+[("Global",*T.loc["Global",["R","R_lo","R_hi"]])]
y=0; yt=[]; yl=[]; heads=[]
def put(rows,col,mk,head):
    global y
    for n,m,l,h in rows:
        d.plot([l,h],[y,y],color=col,lw=1.2); d.scatter(m,y,color=col,marker=mk,s=18,zorder=3); yt.append(y); yl.append(n); y+=1
    heads.append((y-.1,head,col)); y+=1.5
put([("All 35 series",*S["all_national_pool_R"]),("28 EU/EEA countries",*J["random_effects"])],"k","D","Pooled incidence")
put(nat,B,"s","National case series"); put(reg,P,"o","WHO regions, resistant share")
d.axvline(1,color="k",lw=.7,zorder=0); d.set_yticks(yt); d.set_yticklabels(yl,fontsize=7); d.set_ylim(-.8,y-.7); d.set_xlim(.7,1.5); d.set_xticks([.8,1,1.2,1.4]); d.set_xlabel("Net reproduction number (95% interval)"); d.grid(axis="x",color="#EAEAEA",lw=.6); d.set_axisbelow(True)
for yy,h,co in heads: d.text(1.5,yy,h,color=co,fontsize=8,ha="right",va="center")
d.text(-.62,1.03,"d",transform=d.transAxes,fontweight="bold",fontsize=10)
# Shows: Global CRE: world map of imipenem resistance in K. pneumoniae, world and Europe maps of net reproduction number, and a dot plot of R by region and country. The global value from resistant shares is 1.07 and the 35-series pooled value is 1.09.
# Changed: Now global: adds WHO resistance levels, WHO regions and six national series outside the EU/EEA; country growth rates moved to the table.
# Methods:
# 1. Panel a shows WHO GLASS model estimates of the imipenem-resistant share of K. pneumoniae bloodstream infections, 2023
# 2. National net reproduction numbers come from quasi-Poisson growth trends in yearly counts, 2019 to 2025 as available, with a median carriage of 183 days
# 3. Case definitions differ between countries outside the EU/EEA
# 4. Regional values convert WHO's yearly change in the resistant share, 2018-2023, assuming a stable number of K. pneumoniae bloodstream infections
# 5. Pooled values are random-effects means; bars are 95% intervals
fig.savefig(F/"fig2_map.png"); plt.close(fig)
