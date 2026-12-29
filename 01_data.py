"""Phase 1.1 - assemble and cross-validate the study data.

Every number below was transcribed from the named public source on 2026-12-29.
KDCA portal: https://dportal.kdca.go.kr/pot/is/inftnsdsEDW.do (last update 2026-12-28 23:59 KST)
ECDC: EARS-Net annual report 2025, country summaries (EARS-Net-AER-All-Countries-2026.pdf)
World Bank: population estimates and projections (source 40), World Development Indicators
NASA POWER (MERRA-2) monthly 2 m air temperature, Seoul 37.57N 126.98E
OxCGRT stringency index; Prem et al. 2021 synthetic contact matrices (epydemix-data CSV mirror)
"""
import os, io, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "data"; D.mkdir(exist_ok=True)

# --- KDCA monthly notifications (surveillance began 3 June 2017; Dec 2026 incomplete) ---
M = {2017:[0,0,0,0,0,782,889,982,854,765,718,726],
 2018:[883,742,859,899,915,1004,1142,1293,1115,1162,975,965],
 2019:[1178,928,970,1085,1172,1123,1521,1714,1464,1636,1309,1269],
 2020:[1455,1306,1160,1231,1337,1623,1854,1725,1703,1680,1573,1474],
 2021:[1707,1415,1625,1707,1697,2052,2382,2507,2307,2174,1904,1833],
 2022:[2052,1628,1972,2473,2526,2456,2974,3327,3058,2675,2770,2632],
 2023:[3041,2537,2749,2584,2938,3469,3600,4255,3429,3589,3322,2892],
 2024:[4453,3229,2899,2994,3207,3112,4159,4312,3729,3767,3325,3160],
 2025:[3937,3738,3519,3751,3822,3942,4852,4552,4729,4263,3829,4119],
 2026:[4757,3591,4128,4218,4167,5007,5459,5509,5182,4838,4492,3531]}
TOT = {2017:5716,2018:11954,2019:15369,2020:18121,2021:23310,2022:30543,2023:38405,2024:42346,2025:49053,2026:54879}
rows = [(f"{y}-{m+1:02d}-01", v) for y, r in M.items() for m, v in enumerate(r)]
mon = pd.DataFrame(rows, columns=["month", "cases"]); mon["month"] = pd.to_datetime(mon.month)
mon = mon[mon.month >= "2017-06-01"].reset_index(drop=True)
mon["complete"] = mon.month < "2026-12-01"
mon.to_csv(D/"kdca_cre_monthly.csv", index=False)

AGES = ["0-9","10-19","20-29","30-39","40-49","50-59","60-69","70+"]
A = [[174,341,253,223,233,226,327,276,283,271],[46,79,80,88,103,115,129,132,125,136],
 [82,165,185,191,250,285,301,307,289,321],[136,264,328,311,417,499,594,577,660,701],
 [311,618,760,774,1042,1246,1469,1412,1469,1528],[703,1403,1789,2035,2372,2911,3416,3545,3816,4049],
 [1088,2265,2943,3407,4587,5861,7112,7624,8287,9108],[3176,6819,9031,11092,14306,19400,25057,28472,34121,38762]]
UNK = [0]*7+[1,3,3]
age = pd.DataFrame(A, index=AGES, columns=range(2017,2027)); age.index.name="age"; age.to_csv(D/"kdca_cre_age_year.csv")
deaths = pd.Series([37,143,203,226,277,539,663,848,944], index=range(2017,2026), name="deaths"); deaths.index.name="year"
deaths.to_csv(D/"kdca_cre_deaths.csv")

# --- KDCA Public Health Weekly Report tables ---
fac = pd.DataFrame({"year":[2018,2019,2020,2021,2022,2024],"facilities":[723,831,938,1067,1257,1610]})
fac.to_csv(D/"kdca_reporting_facilities.csv", index=False)
lt = pd.DataFrame({"year":[2019,2020,2022,2023,2024],"ltch_share":[0.070,0.082,0.123,0.151,0.211]})
lt.to_csv(D/"kdca_ltch_share.csv", index=False)

# --- internal consistency checks ---
chk = []
for y in M:
    chk.append((y, sum(M[y]), TOT[y], int(age[y].sum())+UNK[y-2017]))
chk = pd.DataFrame(chk, columns=["year","sum_months","portal_total","sum_ages"])
chk["ok"] = (chk.sum_months==chk.portal_total)&(chk.sum_ages==chk.portal_total)
print(chk.to_string(index=False)); chk.to_csv(D/"check_kdca.csv", index=False)

# --- EARS-Net: carbapenem-resistant K. pneumoniae BSI, est. incidence per 100 000 ---
n = np.nan
E = {"AUT":("Austria",[.20,.12,.15,.14,.29,.29,.18]),"BEL":("Belgium",[.27,.24,.26,.25,.47,.44,.46]),
"BGR":("Bulgaria",[2.24,2.19,3.52,3.91,7.75,10.62,10.23]),"HRV":("Croatia",[1.20,1.57,2.87,2.52,4.53,4.49,6.11]),
"CYP":("Cyprus",[2.61,2.55,5.51,9.87,9.80,19.81,21.29]),"CZE":("Czechia",[.09,.07,.16,.24,.26,.41,.35]),
"DNK":("Denmark",[.07,.19,.10,.10,.08,.10,.10]),"EST":("Estonia",[0,0,.15,.23,.44,.29,.44]),
"FIN":("Finland",[.06,.02,0,0,.02,.04,.06]),"FRA":("France",[.22,.08,.10,.13,n,.19,.21]),
"DEU":("Germany",[.20,.11,.18,.23,.23,.32,.30]),"GRC":("Greece",[13.05,14.96,23.30,18.02,21.44,14.89,16.28]),
"HUN":("Hungary",[.09,.06,.11,.57,.76,.97,1.55]),"ISL":("Iceland",[n,0,0,0,0,0,0]),
"IRL":("Ireland",[.11,.04,.06,.06,.04,.02,.02]),"ITA":("Italy",[8.43,8.73,6.99,7.77,9.29,9.29,10.00]),
"LVA":("Latvia",[0,.12,.23,.47,.89,2.08,1.67]),"LIE":("Liechtenstein",[n,n,n,n,0,0,0]),
"LTU":("Lithuania",[.54,.43,.18,.11,.73,2.39,2.08]),"LUX":("Luxembourg",[.16,.16,.16,.31,.30,.15,0]),
"MLT":("Malta",[2.13,2.05,1.84,1.21,.97,.93,.73]),"NLD":("Netherlands",[.02,.01,.02,.05,.04,.09,.11]),
"NOR":("Norway",[.04,.02,.04,.04,.08,.13,.02]),"POL":("Poland",[1.38,1.45,3.69,3.30,3.69,5.15,6.81]),
"PRT":("Portugal",[2.93,3.22,2.92,3.01,4.19,4.22,6.06]),"ROU":("Romania",[7.12,10.77,13.87,12.12,20.02,20.31,18.66]),
"SVK":("Slovakia",[.52,1.05,1.96,1.87,1.33,1.74,1.92]),"SVN":("Slovenia",[.05,0,.14,.34,.62,.62,.76]),
"ESP":("Spain",[.76,.60,.72,1.08,.96,1.20,1.27]),"SWE":("Sweden",[.03,.06,.03,.04,.12,.14,.08])}
ears = pd.DataFrame([(k,v[0],*v[1]) for k,v in E.items()], columns=["iso3","country",*range(2019,2026)])
ears.to_csv(D/"earsnet_crkp_bsi_incidence.csv", index=False)
print("EARS-Net countries:", len(ears), "| Slovenia 2024 0.62, Romania 2024 20.31, Greece 2021 23.30 match an independent review")

# --- World Bank population by 5-year band (female, male), collapsed to KDCA bands ---
P = {2017:([1023211,1116893,1100039,1435900,1647786,1576487,1675602,1956767,1989885,2227988,2042363,2120028,1623529,1180728,956555,875006,1099857],
           [1076396,1184974,1183643,1564796,1877940,1783261,1832871,2080966,2080005,2278771,2092072,2100372,1563545,1090015,799146,620235,504279]),
     2022:([710254,1039136,1119895,1114659,1498072,1698522,1595925,1682900,1959983,1992435,2227547,2030134,2102811,1597898,1143378,896079,1477150],
           [749830,1091539,1187387,1196765,1625120,1935851,1794106,1818392,2060181,2058343,2254459,2051198,2042361,1489852,1004978,693481,731950]),
     2026:([602849,778351,1087715,1135608,1243786,1595855,1698569,1562243,1768212,1926727,2061852,2192684,2037387,1997779,1443809,1023929,1705210],
           [635008,818125,1141688,1204860,1344196,1751508,1964218,1752979,1896856,2007420,2112002,2183713,2019199,1873851,1275411,835098,899837]),
     2031:([627006,613442,784340,1111354,1251697,1283108,1564643,1669924,1543048,1752950,1912135,2044419,2165885,1991871,1921254,1349155,2010515],
           [660632,641281,821170,1163614,1320585,1374747,1708458,1925947,1725574,1871598,1978093,2068702,2114675,1910419,1722865,1117167,1160552])}
def collapse(f, m):
    t = np.array(f)+np.array(m)
    return [t[2*i]+t[2*i+1] for i in range(7)]+[t[14:].sum()]
pk = pd.DataFrame({y:collapse(*v) for y,v in P.items()}, index=AGES)
B5 = [f"{5*i}-{5*i+4}" for i in range(15)]+["75+"]          # Prem's 16 bands
p5 = pd.DataFrame({y:(lambda t:[*t[:15], t[15]+t[16]])(np.array(v[0])+np.array(v[1])) for y,v in P.items()}, index=B5); p5.index.name="age5"; p5.to_csv(D/"korea_population_age5.csv")
yrs = np.arange(2017,2032)
pop = pd.DataFrame({a:np.interp(yrs, list(P), pk.loc[a]) for a in AGES}, index=yrs).T
pop.index.name="age"; pop.round(0).to_csv(D/"korea_population_age.csv")
wdi = {2018:51585058,2019:51764822,2020:51836239,2021:51769539,2022:51672569,2023:51712619,2024:51751065,2025:51684564}
print("max |interpolated total / WDI total - 1| =", round(max(abs(pop[y].sum()/v-1) for y,v in wdi.items()),4))
print((pop.loc["70+"]/pop.sum()).round(4).to_dict())

# --- Temperature (NASA POWER) ---
T = {2017:[-2.2,-1.04,4.14,10.97,16.8,21.47,25.33,24.38,20.07,14.17,5.04,-2.22],2018:[-4.68,-2.77,4.92,10.35,15.76,20.73,25.62,26.95,20.11,12.62,7.24,-1.18],
2019:[-1.83,-.4,4.73,10.04,16.69,20.88,24.89,26.06,21.53,15.36,7.03,1.0],2020:[.6,1.14,5.57,9.12,16.25,21.88,22.77,25.65,19.98,13.11,7.18,-.85],
2021:[-3.2,.67,6.12,11.31,15.3,21.09,26.08,24.82,21.28,15.18,7.74,.34],2022:[-2.95,-2.05,5.13,11.17,15.97,21.39,25.85,24.8,20.7,13.17,8.61,-3.44],
2023:[-2.71,.56,6.43,11.24,16.99,21.7,25.4,26.12,22.43,14.77,5.82,.21],2024:[-1.78,1.94,4.66,13.18,16.28,22.17,25.61,27.89,24.16,15.82,8.42,-.42],
2025:[-1.83,-2.8,4.74,10.34,15.24,21.36,26.38,26.59,22.41,15.76,7.55,.07]}
tmp = pd.DataFrame([(pd.Timestamp(y,m+1,1),v) for y,r in T.items() for m,v in enumerate(r)], columns=["month","t2m"])
tmp.to_csv(D/"seoul_t2m_monthly.csv", index=False)

# --- downloads: OxCGRT stringency, Prem 2021 matrices ---
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent":"python"}), timeout=60).read().decode()
f = D/"oxcgrt_kor_stringency_monthly.csv"
if not f.exists():
    o = pd.read_csv(io.StringIO(get("https://raw.githubusercontent.com/OxCGRT/covid-policy-tracker/master/data/timeseries/stringency_index_avg.csv")))
    k = o[(o.country_code=="KOR")&(o.jurisdiction=="NAT_TOTAL")].iloc[0,6:].astype(float); k.index=pd.to_datetime(k.index, format="%d%b%Y")
    k.resample("MS").mean().rename("stringency").rename_axis("month").to_csv(f)
B="https://raw.githubusercontent.com/epistorm/epydemix-data/main/data/South_Korea/contact_matrices/prem_2021/contacts_matrix_%s.csv"
for l in ["all","home","work","school","community"]:
    f = D/f"prem2021_kor_{l}.csv"
    if not f.exists(): f.write_text(get(B%l))
x = sum(np.loadtxt(D/f"prem2021_kor_{l}.csv",delimiter=",") for l in ["home","work","school","community"])
print("Prem: settings sum to 'all' ->", np.allclose(x, np.loadtxt(D/"prem2021_kor_all.csv",delimiter=","), atol=1e-3), x.shape)
