"""Global comparison: WHO GLASS resistance levels and trends, and national series outside the EU/EEA.
Run after 02_reproduction.py. Values are transcribed from the published sources named below.

WHO Global antibiotic resistance surveillance report 2025: Table A6.1 (national estimates, 2023), Figure 3.12 (trends), Table A7.1 (numbers)
Japan: IASR 46(2), February 2025, Figure 1 (NESID notifications of symptomatic CRE infection)
United States: Rankin et al., Ann Intern Med 2025, Table 1 (carbapenemase-producing CRE, clinical cultures, 24-29 states)
Canada: CNISP, Can Commun Dis Rep 2026;52(5), Table 8 (CPE infections, sentinel hospitals)
England: ESPAUR 2024-25 Table 2.2 and ESPAUR 2025-26 chapter 2 (carbapenemase-producing organisms, all specimens)
Australia: CARAlert annual reports 2020-2025 (CPE, all specimens)
New Zealand: ESR/PHF Science annual CPE reports 2019-2023 (patients, all specimens)
"""
from pathlib import Path
import json, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats, optimize
HERE = Path(__file__).resolve().parent; D = HERE/"data"; O = HERE/"output"
rng = np.random.default_rng(20261230); NS = 20000

# ---- WHO GLASS 2023: K. pneumoniae bloodstream infection, imipenem resistance: %, 95% CrI, n tested 2023, n tested 2018-2023 ----
G = """AFR|DZA|Algeria|18.8|13.6|25.3|282|282
AFR|BEN|Benin|8.3|5.6|12|268|572
AFR|BFA|Burkina Faso|14.2|6.5|26.6|21|124
AFR|CMR|Cameroon|15.8|8.8|25.6|71|116
AFR|CIV|Côte d'Ivoire|10.7|2.9|27.8|16|34
AFR|COD|DR Congo|11.8|6.7|18.7|89|149
AFR|ETH|Ethiopia|25.9|15.9|38.4|120|303
AFR|MDG|Madagascar|1.3|0.1|7.9|15|106
AFR|MUS|Mauritius|33.1|10.3|66.1|298|1343
AFR|MOZ|Mozambique|10.5|3.2|29|17|88
AFR|NAM|Namibia|10.4|4.3|20.2|19|79
AFR|ZAF|South Africa|26.8|25.7|27.9|6920|38955
AFR|TZA|Tanzania|25.5|14.1|40.2|46|100
AFR|ZMB|Zambia|9.9|5.8|15.9|75|254
AMR|ARG|Argentina|35.2|33.4|37.1|2113|10762
AMR|BRA|Brazil|41.1|33.2|49.4|97|584
AMR|COL|Colombia|24.0|23.0|25.1|9066|24434
AMR|PER|Peru|31.5|23.5|40.1|46|775
SEAR|BGD|Bangladesh|51.1|31.5|70.2|19|33
SEAR|IND|India|61.2|60.2|62.3|9065|32301
SEAR|IDN|Indonesia|31.2|28.4|34.4|1037|2275
SEAR|MDV|Maldives|58.2|22.1|86.2|34|34
SEAR|MMR|Myanmar|50.9|36.0|66.4|29|264
SEAR|NPL|Nepal|54.6|49.4|59.8|292|1208
SEAR|LKA|Sri Lanka|57.9|51.3|64.2|99|891
SEAR|THA|Thailand|18.5|16.8|20.4|2371|7475
SEAR|TLS|Timor-Leste|2.3|0.3|8.2|37|101
EUR|AUT|Austria|2.1|1.2|3.6|447|3043
EUR|BEL|Belgium|1.3|0.3|4.1|54|380
EUR|BIH|Bosnia and Herzegovina|45.6|40.8|50.5|378|1569
EUR|HRV|Croatia|26.8|21.5|32.9|194|1480
EUR|CYP|Cyprus|33.8|26.9|41.3|163|709
EUR|EST|Estonia|1.9|0.4|5.6|68|186
EUR|FIN|Finland|3.9|0.9|12.1|11|152
EUR|GEO|Georgia|72.0|65.6|77.6|134|922
EUR|DEU|Germany|2.1|1.6|2.7|3812|27026
EUR|GRC|Greece|71.8|68.7|74.7|1984|7027
EUR|ITA|Italy|28.2|27.0|29.3|6241|28425
EUR|LVA|Latvia|8.1|4.5|13.7|143|1027
EUR|LTU|Lithuania|3.3|1.8|5.6|206|1724
EUR|MLT|Malta|6.3|3.8|10.0|168|858
EUR|NLD|Netherlands|0.6|0.3|1.3|737|6168
EUR|MKD|North Macedonia|30.9|20.7|42.7|95|513
EUR|NOR|Norway|0.6|0.1|3.0|29|421
EUR|POL|Poland|22.3|19.9|24.9|1356|5909
EUR|MDA|Moldova|59.2|51.7|66.3|190|480
EUR|RUS|Russian Federation|72.1|68.8|75.1|1202|3149
EUR|SWE|Sweden|1.1|0.5|2.1|1399|8034
EUR|CHE|Switzerland|1.7|1.0|2.6|1499|8245
EUR|TUR|Türkiye|47.1|45.1|48.9|4981|10569
EUR|UKR|Ukraine|73.3|69.4|77.1|450|1111
EUR|KOS|Kosovo (UNSCR 1244)|2.7|0.3|13.5|63|461
EMR|BHR|Bahrain|48.7|39.8|57.8|172|580
EMR|EGY|Egypt|64.6|55.4|72.9|102|1106
EMR|IRN|Iran|65.1|61.0|69.1|401|1685
EMR|IRQ|Iraq|60.6|54.7|66.3|319|593
EMR|JOR|Jordan|42.0|36.6|47.6|366|1039
EMR|KWT|Kuwait|26.9|22.3|31.6|427|1052
EMR|LBN|Lebanon|21.3|11.1|35.7|23|280
EMR|MAR|Morocco|26.2|22.4|30.2|581|1042
EMR|PSX|occupied Palestinian territory|12.3|6.5|21.7|83|261
EMR|OMN|Oman|31.0|26.5|35.5|378|1101
EMR|PAK|Pakistan|53.0|51.0|55.0|2113|7170
EMR|QAT|Qatar|5.4|3.3|8.3|270|850
EMR|SAU|Saudi Arabia|41.5|38.0|45.0|496|3927
EMR|TUN|Tunisia|31.7|27.3|36.4|403|1600
EMR|ARE|United Arab Emirates|17.1|14.9|19.6|893|4535
EMR|YEM|Yemen|15.7|8.2|26.5|33|57
WPR|AUS|Australia|0.3|0.0|1.2|137|708
WPR|BRN|Brunei Darussalam|1.6|0.6|3.3|203|623
WPR|KHM|Cambodia|13.8|9.6|19.4|200|621
WPR|HKG|Hong Kong SAR|1.6|0.9|2.9|960|1927
WPR|JPN|Japan|0.7|0.5|0.9|29454|153487
WPR|LAO|Lao PDR|2.6|0.6|7.7|47|142
WPR|MYS|Malaysia|9.8|8.8|10.9|6658|27055
WPR|PHL|Philippines|24.8|22.8|26.9|1867|8173
WPR|KOR|Republic of Korea|8.4|6.5|10.7|1244|5491"""
g = pd.DataFrame([r.split("|") for r in G.splitlines()], columns="region iso3 country pct lo hi n2023 n1823".split())
for c in ("pct","lo","hi"): g[c] = g[c].astype(float)
for c in ("n2023","n1823"): g[c] = g[c].astype(int)
assert ((g.lo<=g.pct)&(g.pct<=g.hi)).all() and g.iso3.is_unique
S = lambda r, ex=(): int(g[(g.region==r)&~g.iso3.isin(ex)].n1823.sum())
# transcription check against WHO Table A7.1 (countries with at least three years of data)
print("tested 2018-23, transcribed vs WHO: AMR", S("AMR"), 36555, "| SEAR", S("SEAR",("BGD","MDV")), 44515, "| EMR", S("EMR",("YEM",)), 26821)
assert S("AMR")==36555 and S("SEAR",("BGD","MDV"))==44515 and S("EMR",("YEM",))==26821
g.to_csv(D/"who_glass_crkp_bsi_2023.csv", index=False)

# WHO regional level 2023 (%) and annual relative change in the resistant percentage 2018-2023 (%)
T = pd.DataFrame([("Global",16.7,13.9,19.9,15.3,12.7,18.1,73),("African",15.9,13.2,19.1,20.2,8.2,34.4,10),("Americas",32.0,26.2,38.5,11.5,3.4,19.8,4),
 ("South-East Asia",41.2,30.3,53.1,16.4,13.2,19.7,7),("European",11.2,7.7,16.1,17.2,12.6,22.2,28),("Eastern Mediterranean",33.1,25.8,41.2,8.5,4.0,13.1,15),
 ("Western Pacific",3.8,2.0,6.9,14.6,9.6,19.7,9)], columns="region level level_lo level_hi apc apc_lo apc_hi n_countries".split())
T.to_csv(D/"who_glass_crkp_regions.csv", index=False)

# ---- national series outside the EU/EEA: counts and denominators ----
rate = lambda c, r, per: [a/b*per for a,b in zip(c,r)]                         # denominator implied by published count and rate
N = {"JPN":("Japan","CRE infections, notified",range(2019,2024),[2333,1957,2067,2016,2113],None),
 "USA":("United States","CP-CRE, clinical cultures, 24–29 states",range(2019,2024),[2267,1903,2534,3137,4341],[102253036,115487153,117033977,117566458,118211191]),
 "CAN":("Canada","CPE infections, 81–105 hospitals",range(2020,2025),[39,67,101,169,218],rate([39,67,101,169,218],[.05,.09,.12,.17,.20],1e4)),
 "GBR":("England","CPO, all specimens",range(2021,2026),[2663,4012,5769,7438,7052],rate([2663,4012,5769,7438,7052],[4.7,7.0,10.0,12.9,12.0],1e5)),
 "AUS":("Australia","CPE, all specimens",range(2019,2026),[878,646,600,829,1205,1529,1708],None),
 "NZL":("New Zealand","CPE patients, all specimens",range(2019,2024),[104,70,40,53,176],None)}
pd.DataFrame([(k,v[0],v[1],y,c,(v[4][i] if v[4] else np.nan)) for k,v in N.items() for i,(y,c) in enumerate(zip(v[2],v[3]))],
             columns="iso3 country measure year count denominator".split()).to_csv(D/"national_series_non_eea.csv", index=False)

lo, hi = 86/365.25, 387/365.25
Dur = rng.lognormal((np.log(lo)+np.log(hi))/2, (np.log(hi)-np.log(lo))/(2*1.96), NS)
qs = lambda x: [float(v) for v in np.quantile(x,[.5,.025,.975])]
def growth(y, t, N=None):
    y, t = np.asarray(y,float), np.asarray(t,float); off = np.zeros(len(y)) if N is None else np.log(np.asarray(N,float))
    f = sm.GLM(y, sm.add_constant(t-t.mean()), family=sm.families.Poisson(), offset=off).fit(); phi = max(1., f.pearson_chi2/f.df_resid)
    se = f.bse[1]*np.sqrt(phi); q = stats.t.ppf(.975,f.df_resid); return f.params[1], se, f.params[1]-q*se, f.params[1]+q*se, int(f.df_resid)
rows = []
for k,(c,m,y,x,d) in N.items():
    r,se,a,b,df = growth(x,list(y),d); R = qs(np.maximum(1+(r+se*stats.t.rvs(df,size=NS,random_state=rng))*Dur,0))
    rows.append((k,c,m,f"{min(y)}–{max(y)}",sum(x),r,se,a,b,*R))
W = pd.DataFrame(rows, columns="iso3 country measure years events r se r_lo r_hi R R_lo R_hi".split()); W.to_csv(O/"national_non_eea_R.csv", index=False)
print(W.round(3).to_string(index=False))

# regional growth of the resistant share -> net R, if total K. pneumoniae bloodstream infections are stable
rr = np.log1p(T[["apc","apc_lo","apc_hi"]]/100); T["r"],T["r_lo"],T["r_hi"] = rr.apc, rr.apc_lo, rr.apc_hi; T["se"] = (T.r_hi-T.r_lo)/3.92
T[["R","R_lo","R_hi"]] = [qs(1+(a+b*rng.standard_normal(NS))*Dur) for a,b in zip(T.r,T.se)]
T.to_csv(O/"who_region_R.csv", index=False); print(T.round(3).to_string(index=False))

# sensitivity: all national series together, definitions mixed
def reml(y, v):
    def nll(lt):
        w = 1/(v+np.exp(lt)); m = (w*y).sum()/w.sum(); return .5*(np.log(v+np.exp(lt)).sum()+np.log(w.sum())+(w*(y-m)**2).sum())
    t2 = np.exp(optimize.minimize_scalar(nll,bounds=(-18,2),method="bounded").x); w = 1/(v+t2); m = (w*y).sum()/w.sum(); k = len(y)
    se = np.sqrt((w*(y-m)**2).sum()/((k-1)*w.sum())); q = stats.t.ppf(.975,k-1); return dict(k=k,r=m,se=se,lo=m-q*se,hi=m+q*se,tau=float(np.sqrt(t2)))
C = pd.read_csv(O/"country_R.csv"); A = pd.concat([C[["iso3","country","r","se","r_lo","r_hi","R"]], W[["iso3","country","r","se","r_lo","r_hi","R"]]])
ma = reml(A.r.values, A.se.values**2); t = stats.t.rvs(ma["k"]-1,size=NS,random_state=rng)
out = {"all_national_pool":ma, "all_national_pool_R":qs(1+(ma["r"]+ma["se"]*t)*Dur), "all_unweighted_r":float(A.r.mean()), "n_growth_above_zero":int((A.r_lo>0).sum()), "n_total":len(A)}
kr = g.set_index("iso3").loc["KOR"]; out["n_glass"]=len(g); out["korea_rank_from_top"]=int((g.pct>kr.pct).sum()+1)
out["n_ge25"]=int((g.pct>=25).sum()); out["n_ge50"]=int((g.pct>=50).sum()); out["n_lt5"]=int((g.pct<5).sum()); out["region_n"]=g.region.value_counts().to_dict()
E = C[C.iso3!="KOR"].merge(g[["iso3","pct"]],on="iso3"); s = stats.spearmanr(E.pct,E.inc2025); s2 = stats.spearmanr(E.pct,E.r)
out["eea_overlap"]=dict(n=len(E), rho_level_incidence=float(s[0]), p=float(s[1]), rho_level_growth=float(s2[0]), p2=float(s2[1]))
out["n_any_country"]=len(set(g.iso3)|set(A.iso3)); json.dump(out, open(O/"global_summary.json","w"), indent=1); print(json.dumps(out, indent=1))
