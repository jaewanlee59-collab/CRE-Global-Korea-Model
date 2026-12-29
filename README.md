# Carbapenem-resistant Enterobacterales: a global comparison and a modelling study of South Korea to 2031

Data, code and outputs for the manuscript *Ageing, ascertainment and transmission in the rise of carbapenem-resistant Enterobacterales: a global comparison and a modelling study of South Korea to 2031*.

All inputs are public, aggregated surveillance data. There are no individual patient records.

## Run it

Tested with Python 3.13 on Linux. A full run takes about 8 minutes, most of it in `05_system_dynamics.py`.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python run_all.py                # everything
    python run_all.py --figures      # figures only, from the files in output/

Every input is included, so no download is needed. A full run overwrites `output/` and `figures/`.

## Which script makes what

| Script | Manuscript section | Main results in `output/` | Figure |
|---|---|---|---|
| `01_data.py` | 2.2 | writes `data/`, with consistency checks | |
| `02_reproduction.py` | 2.4, 2.5, 3.1–3.4 | `country_R.csv`, `korea_Rt.csv`, `korea_age_rates.csv`, `reproduction_summary.json` | |
| `02b_global.py` | 2.4, 3.3 | `who_region_R.csv`, `national_non_eea_R.csv`, `global_summary.json` | |
| `03_ngm.py` | 2.6, 3.5 | `contact_matrix_8x8.csv`, `ngm_*.csv`, `ngm_summary.json` | |
| `04_forecast.py` | 2.7, 3.6, 3.7 | `cv_metrics.csv`, `dm_tests.csv`, `projection_annual.csv`, `projection_monthly.csv` | |
| `05_system_dynamics.py` | 2.8, 3.8, 3.9 | `sd_posterior.csv`, `sd_fit.csv`, `sd_scenarios.csv`, `sd_summary.json` | |
| `06_sensitivity.py` | 2.9, 3.10 | `sens_oat.csv`, `sens_prcc.csv`, `sens_sobol.csv` | |
| `07_figures_a.py` | | | 1 (`fig1_korea.png`), 3 (`fig3_ngm.png`), 4 (`fig4_forecast.png`) |
| `07b_figure2.py` | | | 2 (`fig2_map.png`) |
| `08_figures_b.py` | | | 5 (`fig5_cld.png`), 6 (`fig6_policy.png`), 7 (`fig7_sensitivity.png`) |

`figstyle.py` holds the shared figure style. `run_all.py` runs the scripts in order.

## Reproducibility

Random seeds are fixed, and repeated runs in one environment are identical. The files in `output/` and `figures/` are the ones reported in the manuscript. A clean installation from `requirements.txt` was compared with them:

- All steps except `04_forecast.py` matched to within floating-point rounding.
- In `04_forecast.py`, the SARIMAX model, and the ensemble that includes it, changed slightly. The likelihood is nearly flat in one parameter, so different builds of the numerical libraries stop at slightly different estimates. The ensemble median for 2031 was 109,130 against 112,079 in the manuscript (80% interval 65,618–169,941 against 65,618–170,628). No Diebold–Mariano test changed side of the 0.05 threshold.
- Figures can differ by a pixel or so in text rendering.

## Data sources

Values were transcribed on 29 December 2026 unless noted.

| File in `data/` | Source |
|---|---|
| `kdca_cre_monthly.csv`, `kdca_cre_age_year.csv`, `kdca_cre_deaths.csv` | [KDCA infectious disease portal](https://dportal.kdca.go.kr/pot/is/inftnsdsEDW.do) |
| `kdca_reporting_facilities.csv`, `kdca_ltch_share.csv` | KDCA, Public Health Weekly Report, yearly CRE articles |
| `earsnet_crkp_bsi_incidence.csv` | [ECDC EARS-Net country summaries](https://www.ecdc.europa.eu/sites/default/files/documents/EARS-Net-AER-All-Countries-2026.pdf) |
| `who_glass_crkp_bsi_2023.csv`, `who_glass_crkp_regions.csv` | [WHO, Global antibiotic resistance surveillance report 2025](https://www.who.int/publications/i/item/9789240116337), Tables A6.1 and A7.1, Figure 3.12 |
| `national_series_non_eea.csv` | National reports for [Japan](https://h-crisis.niph.go.jp/wp-content/uploads/2025/03/540.pdf), the [United States](https://doi.org/10.7326/ANNALS-25-02404), [Canada](https://www.canada.ca/en/public-health/services/reports-publications/canada-communicable-disease-report-ccdr/monthly-issue/2026-52/issue-5-may-2026/healthcare-associated-infections-antimicrobial-resistance-canadian-hospitals.html), [England](https://www.gov.uk/government/publications/english-surveillance-programme-for-antimicrobial-utilisation-and-resistance-espaur/espaur-report-2025-to-2026-chapter-2-antimicrobial-resistance-amr), [Australia](https://www.safetyandquality.gov.au/sites/default/files/2026-05/caralert-annual-report-2025.pdf) and [New Zealand](https://www.phfscience.nz/media/cziihxxt/2023-cpo-final.pdf) |
| `korea_population_age.csv`, `korea_population_age5.csv` | [World Bank](https://data.worldbank.org) population estimates and projections |
| `seoul_t2m_monthly.csv` | NASA POWER (MERRA-2), 37.57 N 126.98 E |
| `oxcgrt_kor_stringency_monthly.csv` | [Oxford COVID-19 Government Response Tracker](https://github.com/OxCGRT/covid-policy-tracker) |
| `prem2021_kor_*.csv` | Prem et al. 2021, from [epydemix-data](https://github.com/epistorm/epydemix-data) |
| `ne_50m_admin_0_countries.geojson` | [Natural Earth](https://github.com/nvkelso/natural-earth-vector) |

These data belong to their publishers, whose terms of use still apply. A licence on this repository covers the code, not the source data.

## Column names

- `r`: exponential growth rate per year. `R`: net reproduction number, 1 + rD, where D is mean carriage duration.
- `_lo`, `_hi`: 95% interval. In `projection_*.csv`, `q025` to `q975` are forecast quantiles.
- `pct`: percentage of *K. pneumoniae* bloodstream infections resistant to imipenem. `apc`: relative change in that percentage per year. `n2023`, `n1823`: infections tested in 2023 and in 2018–2023.
- `iso3`: ISO country code. `t2m`: mean monthly air temperature, °C.
- `prevA`, `prevL`: proportion of inpatients colonised in acute and long-term care hospitals. `acq`: new acquisitions. `inf`: clinical infections. `notif`: notifications.
- `prem2021_kor_*.csv` have no header: 16 × 16 matrices in five-year age bands, 0–4 to 75+.

## Limits to know before reuse

- KDCA counts are provisional. December 2026 is incomplete (`complete` is False) and excluded from the trend and forecast fits. The stock-and-flow calibration uses the 2026 annual total with 450 added for the missing days and late reports.
- National series outside the EU/EEA use different case definitions and are not directly comparable.
- A published [correction](https://doi.org/10.7326/ANNALS-25-04731) to the United States source was not available to us. Its counts have not been checked against it.
- Parameters marked "assumption" in `05_system_dynamics.py` are not Korean measurements. Replace them where national data exist.

The code and analyses were produced with Claude (Anthropic).
