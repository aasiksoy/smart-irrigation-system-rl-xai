# Project log

## 2026-10-24 — FAO-56 soil-water model
**Did:** Implemented SoilParams, CropParams (maize Kc curve), stress coefficient Ks,
daily water balance (step_day). Partial drainage (drain_rate) instead of textbook
same-day drainage, so soils differ in how fast moisture drops.
**Results:** Season test passes; water balance closes. Sandy vs clay behave differently
(threshold controller: sandy 280 mm irrigation / 73 mm drainage, clay 220 / 13).

## 2026-10-26 — Gymnasium environment
**Did:** IrrigationEnv: 5 discrete actions (0–20 mm), observation [θ, ET0, rain today,
rain tomorrow, season progress], reward = −(0.02·irrigation + 2·(1−Ks) + 0.02·drainage).
**Decided:** First reward weights (0.05/1/0.05) made "never irrigate" the best strategy →
raised stress weight to 2.0 and lowered water/drainage to 0.02. Now threshold oracle
(−7.1) beats fixed schedules and never-irrigate (−76.2).

## 2026-10-27 — First PPO agent
**Did:** PPO (MLP), 100k steps, one synthetic season, sandy soil. Added seeds.
**Results:** seed 0: −6.2 (255 mm, 1 stressed day) vs oracle −7.1 — on its training season.
Run-to-run variation without seeds: −8.1 vs −9.3 → need multiple seeds.

## 2026-10-28 — Generalization to unseen weather + observation scaling
**Did:** Train on 100 synthetic seasons, test on 50 unseen. Refactored run_season / evaluate.
**Results (unscaled obs, 300k):** varied −9.1, one-season −9.8, oracle −6.4, fixed 5 mm −20.3.
**Decided:** Scaled observations (OBS_SCALE = [0.5, 10, 50, 50, 1], chosen from training
data) — raw θ (~0.1) was swamped by rain (up to ~70).
**Results (scaled, 300k, 3 seeds):** varied −5.7 ± 0.0, one-season −5.6 ± 0.0,
oracle −6.4, fixed −20.3 → both PPO agents beat the oracle on unseen weather.
**Learned:** Earlier "overfitting" of the one-season agent was mostly the scaling issue.
With a fixed soil, weather variety is not a hard generalization test.

## 2026-10-31 — Randomized soils
**Did:** Env picks a random soil per episode (soil_options). make_soils() with pytest
tests. Soil experiment: 50 train soils, 20 unseen test soils, 10 test seasons.
Added fixed-trigger baseline (one θ trigger = mean training stress threshold, 0.195).
**Results (rule-based):** oracle −5.6, fixed 5 mm −19.9, fixed trigger −32.7
(404 mm AND 23.8 stressed days) → not knowing the soil is very costly for a simple rule.

## 2026-10-31 — Real weather (Open-Meteo)
**Did:** Download script for Leuven, Nicosia, Seville (1990–2023, daily rain, ET0, tmax, tmin).
Fixed an off-by-one-day bug (UTC vs local time). load_seasons() cuts each year into a
125-day season from the planting date. 5 pytest tests pass.
**Data:** July averages — Leuven 22.7 °C / ET0 3.7 / rain 2.4; Nicosia 36.2 / 7.3 / 0.1;
Seville 35.7 / 7.2 / 0.1 (mm/day).
**OBS_SCALE check (real weather, training years 1990–2015):** rain 99% ≤ 16 mm (max 59.9),
ET0 99% ≤ 8.8 mm (max 10.6) → scales [0.5, 10, 50, 50, 1] kept unchanged.

## 2026-10-31 — Informed agent: the price of not knowing the soil
**Settings:** 50 train soils (seed 0), 20 test soils (seed 1000), 100 train / 10 test synthetic
seasons, PPO MLP 300k steps, seeds 0–2. These settings are used in all later experiments.
**Results:** informed −5.3 ± 0.02 (239 mm, 1.7 stressed days), many soils (blind) −8.4 ± 0.37
(267 mm, 7.1), oracle −5.6, one soil −72.5. Many/one-soil runs reproduce earlier numbers exactly.
**Learned:** The entire gap to the oracle is caused by not knowing the soil.
Price of not knowing: 3.1 reward points, +29 mm water (+12%), +5.4 stressed days.
**Next:** LSTM (RecurrentPPO) — can memory infer the soil and close the gap?

## 2026-11-01 — LSTM agent
**Idea:** With an unknown soil, today's θ alone is not enough: θ = 0.2 can mean "wet" (sandy
soil) or "dry" (heavy soil). An LSTM keeps a memory between days (reset at the start of each
season), so it could learn the soil from how θ changes over several days.
**Did:** RecurrentPPO (sb3-contrib, MlpLstmPolicy), same setup as the informed experiment.
Added progress logging every 10k steps.
**Results (n_steps = 128, default):** −59.4 ± 35.3 (109 mm, 50.1 stressed days) → collapsed:
the agent learned to barely irrigate.
**Decided:** n_steps = 2048 (same as the MLP agents), so each update sees ~16 full seasons
instead of ~1.
**Results (n_steps = 2048):** −8.5 ± 0.86 (251 mm, 11.5 stressed days) → no better than the
blind MLP (−8.4).
**Learned:** Memory alone does not close the gap; the LSTM did not learn to infer the soil.
Recurrent RL is sensitive to hyperparameters (Ni et al. 2022). Speed: ~1.7 min per 10k steps.

## 2026-11-11 — Remember-start: one remembered value (pipeline step A)
**Did:** remember_start switch: the agent also sees θ on day 0. Every season starts at field
capacity, so this value equals θ_fc of the field.
**Results (3 seeds):** −5.9, −6.2, −5.8 → −6.0 ± 0.15 (254 mm, 1.5 stressed days).
Closes 79% of the gap between blind (−8.4) and informed (−5.3).
**Learned:** A single remembered value recovers most of the price of not knowing.
**Assumption:** The field starts near field capacity (pre-irrigation or wet winter).

## 2026-11-12 — Forecast ablation
**Did:** Env switches observe_et0 (True/False) and forecast ("perfect", "noisy", "none").
Noisy forecast: a rainy day is missed with p = 0.2, otherwise the amount is off by a
log-normal factor (σ = 0.4); a dry day gets a false alarm with p = 0.1 (exponential,
mean 3 mm). Made once per season in reset. Blind MLP agents, 3 seeds, 300k.
**Results:**
basic (no ET0, no forecast)   −8.99 ± 0.37 (293 mm, 5.0 stressed days)
+ ET0                         −8.80 ± 0.16 (292 mm, 5.2)
+ ET0 + perfect forecast      −8.35 ± 0.37 (267 mm, 7.1)
+ ET0 + noisy forecast        −8.42 ± 0.32 (274 mm, 6.4)
perfect-forecast agent tested with noisy forecast −8.54 ± 0.42 (268 mm, 7.4)
**Learned:** ET0 gives no clear gain. The forecast helps in all 3 seeds (≈ +0.5) and saves
~25 mm (9%) by skipping irrigation before rain. A noisy forecast is almost as good as a
perfect one. The forecast is worth ~0.5; knowing the soil is worth ~3.1.
**Decided:** Keep all inputs (ET0 + perfect forecast) for the other experiments, so results
stay comparable.
**Caveat:** 3 seeds, small differences → trends; add seeds 3–4 for the poster.

## 2026-11-12 — LSTM probe: why memory did not help
**Did:** agents/memory/probe_lstm.py: ridge regression from the LSTM memory (h, c) and from
the current observation to θ_fc, θ_wp, drain_rate; fit on 50 train soils, R² on 20 test soils,
on days 0, 1, 5, 10, 30, 60, 100. LSTM n_steps = 2048, seeds 0–2.
**Results:** θ_fc: memory ≈ observation (R² ≥ 0.9 until day 30; days 60–100: memory 0.05–0.77,
observation 0.66–0.81). θ_wp ≈ 0.5 for both (only through its correlation with θ_fc).
drain_rate ≈ 0 for both.
**Learned:** The LSTM keeps nothing beyond the current observation, so it acts like the blind
agent. Remember-start works because it keeps θ_fc all season.
**Likely reasons:** (1) early in the season today's θ already shows θ_fc, so there is no
pressure to store it; when it becomes useful (mid-season) it would have had to be stored weeks
earlier. (2) The reward is a weak, delayed signal: PPO's advantages mainly link actions to the
next few weeks (γ = 0.99, λ = 0.95). (3) Recurrent RL needs tuning and more samples; we used
defaults and 300k steps.

## 2026-11-12 — Stacking (MLP with last N days)
**Did:** simulator/memory/window_wrapper.py: last N days of obs + yesterday's irrigation.
agents/memory/experiment_stacking.py, blind PPO MLP, 300k.
**Results (3 seeds):** window 1 −8.83 (≈ blind), 3 −10.84, 7 −9.02, 14 −6.82.
**Results (5 seeds):** window 14 −7.42 ± 0.97 (32%), window 30 −6.95 ± 0.69 (47%, better than
blind in all seeds). Seeds split: some reach −6.1 (≈ remember-start), others ≈ −7.5.
**Learned:** Long history helps, short history hurts. Learning the soil from the reward alone
is unreliable across seeds; 3 seeds were too few (14-day looked like 51%).

## 2026-11-12 — CNN soil estimator
**Did:** 1D-CNN (simulator/memory/soil_cnn.py) predicts θ_wp, θ_fc, drain_rate from the last
30 days; trained on 1500 soils (seed 500), data from blind PPO + 20% random actions.
PPO trained on the estimates (agents/memory/experiment_estimator.py), 5 seeds.
**Results:** CNN R² (deterministic play): θ_fc 0.99 (days 0–29), 0.97 (30–59), ~0.8 (60+);
θ_wp ≈ 0.48; drain_rate ≈ 0. No distribution shift (probe_cnn_shift.py).
PPO + all 3 estimates −8.92 ± 1.03; PPO + θ_fc estimate only −8.51 ± 1.12 (≈ blind).
Informed agent + estimates −28.8.
**Noise test (noisy_informed.py):** informed agent with a fixed soil error per season:
0× −5.30, 0.25× −5.59, 0.5× −6.62, 1× CNN error (θ_fc ±0.018, θ_wp ±0.031) −10.64.
**Learned:** Soil information must be accurate to about ±0.01 θ_fc (≈ 5 mm) to help;
at the CNN's error it is worse than no information. Memory experiments closed.

## 2026-11-12 — Main pipeline decided
**Decided:** Instead of estimating the soil, the agent remembers two exact moments of the
soil-moisture signal:
A. θ on day 0 (= field capacity) — done.
B. θ when crop stress is first detected (= stress threshold).
Then PPO (MLP) → SHAP; test on real weather (with Elif's Open-Meteo pipeline) and AquaCrop.
LSTM, stacking and CNN are the evidence for this design, not part of the pipeline.
**Repo:** exploratory experiments moved to agents/memory/ and simulator/memory/.

## 2026-11-12 — Step B: stress detection from the moisture sensor
**Did:** IrrigationEnv switch stress_memory. On a day without rain or irrigation and with θ
below the day-0 value (no drainage), the drop in θ is the crop's water use. If it is more than
2% below Kc·ET0, the crop is stressed; θ at the start of that day is remembered. Agent sees
[stress detected (0/1), θ at detection]. Uses only farmer-known values.
**Checks:** defaults identical to the old env; no false alarms; when the soil is allowed to
dry, stress is detected in every season, θ at detection is 0.005 below the true threshold on
average with a spread of ±0.003 (well within the ±0.01 needed).
**Results (5 seeds):** remember_start −6.33 ± 0.54 (249 mm, 3.4 stressed days, 67%);
remember_start + stress_memory −5.86 ± 0.33 (240 mm, 4.3, 82%), better in all 5 seeds.
Stress detected in 98% of test seasons (median day 47), θ error −0.006.
**Learned:** Two exact values from the moisture sensor close 82% of the gap and make the agent
more reliable across seeds. Remember-start alone is 67% with 5 seeds (79% with 3 was optimistic).

## 2026-11-12 — Pipeline, 5 seeds, synthetic weather
**Did:** agents/experiment_pipeline.py synthetic: blind, informed, A, A+B with 5 seeds in one
table (blind and informed seeds 3–4 trained new, the rest loaded).
**Results:**
blind      −8.40 ± 0.34 (270 mm, 6.5 stressed days)   0%
A          −6.33 ± 0.54 (249 mm, 3.4)                 68%
A+B        −5.86 ± 0.33 (240 mm, 4.3)                 83%, stress detected 98%
informed   −5.35 ± 0.07 (239 mm, 1.8)                 100%
threshold rule (knows the soil) −5.62 (253 mm, 0.0)
**Learned:** References barely changed with 5 seeds (price of not knowing ≈ 3.05). A+B uses as
little water as the informed agent and comes close to the threshold rule.

## 2026-11-12 — Pipeline on real weather (Open-Meteo)
**Did:** agents/experiment_pipeline.py openmeteo: same 4 agents, train 1990–2015 (3 sites, 78
seasons), test 2016–2023 per site; 50 train / 20 test soils (seed 1000); 5 seeds.
Uses Elif's load_seasons and planting dates (Leuven 05-01, Nicosia 04-01, Seville 04-15).
**Results (gap closed):**
Leuven   blind −8.84 (214 mm), A −5.15 (90%), A+B −5.24 (88%), informed −4.76 (177 mm)
Nicosia  blind −16.60 (673 mm), A −12.83 (92%), A+B −12.77 (94%), informed −12.52 (614 mm)
Seville  blind −17.48 (699 mm), A −13.74 (91%), A+B −13.68 (93%), informed −13.39 (630 mm)
Stress detected in only 19% (Leuven), 9% (Nicosia), 10% (Seville) of seasons.
**Learned:** The price of not knowing is larger on real weather (≈ 4.1 at all sites; blind
uses 10–21% more water). A alone recovers ~90%. B rarely triggers because the agent irrigates
almost daily in these climates (few dry days to detect stress), so A+B ≈ A. B helps when the
soil is allowed to dry (synthetic: 68% → 83%).
**Open question:** A relies on every season starting at field capacity → test a random start.

## 2026-11-13 — Pipeline with a random start (tests the assumption of step A)
**Did:** experiment_pipeline.py synthetic random_start: each season starts at a random
60–100% of the plant-available water instead of at field capacity. 5 seeds, 95% CIs.
**Results:** blind −9.53 ± 0.42 (281 mm, 10.3 stressed days); A −6.24 ± 0.32 (262 mm, 78%);
A+B −5.55 ± 0.04, CI [−5.61, −5.49] (250 mm, 2.2, 95%, stress detected 100%);
informed −5.33 ± 0.10 (246 mm); threshold rule −5.58 (260 mm).
**Learned:** When the full-start assumption is broken, B takes over: A+B closes 95% of the
gap, matches the threshold rule with less water, and is very stable across seeds (std 0.04).
A depends on an assumption; B does not, which makes the pipeline robust.

## 2026-11-13 — Pipeline on real weather with a random start
**Did:** experiment_pipeline.py openmeteo random_start, 5 seeds, 95% CIs.
**Results (gap closed):** Leuven A 87%, A+B 93%; Nicosia A 91%, A+B 95%; Seville A 92%, A+B 95%.
Stress detected in 38% / 15% / 17% of seasons. A+B has about half the spread of A.
Blind seed 2 collapsed (38–40 stressed days in Nicosia/Seville) → large blind std;
conclusions unchanged without it. Threshold rule slightly beats informed PPO on real weather.
**Learned:** On real weather, B mainly makes the agent reliable (fixes A's worst seed, seed 3);
the mean gain is small and the CIs overlap → run 10 seeds.

## 2026-11-13 — 10 seeds for the pipeline
**Did:** experiment_pipeline.py with SEEDS = range(10), T_95 = 2.262 (95% CI with 10 seeds):
synthetic full start, real weather full start, real weather random start. Seeds 0–4 loaded,
5–9 trained. Run one after another (parallel runs did not work on the login node).
**Results (gap closed, A / A+B):**
synthetic, full start      70% / 88%  (B better in 10/10 seeds)
synthetic, random start    78% / 95%  (5 seeds; CIs do not overlap)
Leuven,  full start        89% / 89%
Nicosia, full start        96% / 94%
Seville, full start        96% / 94%
Leuven,  random start      85% / 92%  (B better in 9/10 seeds)
Nicosia, random start      86% / 91%  (B better in 6/10 seeds)
Seville, random start      85% / 92%  (B better in 6/10 seeds)
Synthetic references (10 seeds): blind −8.22 ± 0.32, informed −5.42 ± 0.18,
A −6.26 ± 0.60, A+B −5.76 ± 0.26, threshold rule −5.62.
Stress detected: synthetic 99%; real weather 18–30% (full start), 24–45% (random start).
**Learned:** A+B closes 88–95% of the gap in every condition. B clearly helps when the soil
dries (synthetic weather; Leuven with a random start) and on average with a random start in
hot climates. In hot climates with a full start, the agent irrigates almost daily, B rarely
triggers and adds nothing (A alone is already 89–96%). Measuring the threshold costs some
stress, which occasionally hurts a seed in hot climates (seed 9, random start: 10–11 stressed
days in Nicosia/Seville).
**Experiments for the intermediate report: done.**
**Next (after the report):** sensor noise on the moisture readings (main limitation of B),
AquaCrop transfer (Elif), SHAP.

- Noise 0.002 (realistic: good sensor, readings averaged over the day): A 87%, A + B 84% gap closed. B: 100% false alarms, θ error +0.070.
  Reason: the single-day detector compares two readings (noise ≈ √2 × 0.002 × 600 mm ≈ 1.7 mm) with a daily use of ~1–5 mm and a 2% margin → needs ~0.0001 precision.
- Decision: main pipeline = A (robust to noise). B only works with a perfect sensor → reported as a limitation.

## AquaCrop zero-shot transfer (2 Dec)
Setup: FAO-56 real-weather models (pipeline_openmeteo, 10 seeds) run unchanged in AquaCrop 3.1.0
(0.6 m soil profile, Zmax 0.6, p_up2 0.5), 20 unseen test soils x 8 test years per site.
Stressed day = Tr/TrPot < 0.99.

| agent    | Leuven        | Nicosia        | Seville        |
| blind    | -10.46 ± 0.74 | -26.82 ± 3.01  | -25.68 ± 2.27  |
| informed |  -5.27 ± 1.15 | -19.75 ± 5.59  | -19.50 ± 4.87  |
| A        |  -5.68 ± 0.81 | -17.96 ± 2.76  | -17.47 ± 2.35  |
| A + B    |  -5.21 ± 0.75 | -14.91 ± 0.95  | -15.67 ± 1.11  |

- Transfer works: all soil-aware agents far better than blind without retraining.
- A ≈ informed in Leuven; A better and more stable in hot sites (informed varies -13 to -31 over seeds):
  measuring the soil transfers better than knowing FAO-56 soil parameters.
- A + B best and most stable, but B has 90-96% false alarms (θ error +0.05): the too-high stress
  point makes the agent irrigate earlier, which suits AquaCrop's crop (likely stressed earlier at
  high ET0). B acts as a caution signal, not an accurate measurement.
- Informed is not an upper bound in AquaCrop → report reward / stress days / yield, not gap closed.
Baselines (reward, Leuven / Nicosia / Seville): zero -39.1 / -49.0 / -46.2; daily 10 mm -75.4 / -52.4 / -53.2;
fixed 5 mm/3 d -19.2 / -63.6 / -55.9; threshold (knows soil, FAO-56 stress point) -8.7 / -32.5 / -27.8.
- All PPO agents beat all baselines.
- Threshold rule is worse than blind PPO in hot sites (45 stressed days in Nicosia): AquaCrop's crop is
  stressed before the FAO-56 stress point → FAO-56 soil knowledge does not transfer; measuring (A) does.
- "Refill to FC" = "threshold 20 mm" (deficit at the stress point is always ≥ 24 mm → always 20 mm). Report one.
- No irrigation: crop dies early in hot sites (ends day ~70, yield ≈ 0).

## AquaCrop fine-tuning (2 Dec)
FAO-56 models fine-tuned 100k steps on AquaCrop (training soils seed 0, train years 1990-2015,
lr 1e-4), 10 seeds, same test set. Zero-shot rerun gave identical numbers (reproducible).

| agent    | Leuven zs → ft  | Nicosia zs → ft  | Seville zs → ft  |
| blind    | -10.46 → -9.05  | -26.82 → -21.94  | -25.68 → -22.72  |
| informed |  -5.27 → -3.66  | -19.75 → -13.14  | -19.50 → -13.91  |
| A        |  -5.68 → -4.76  | -17.96 → -14.51  | -17.47 → -14.99  |
| A + B    |  -5.21 → -4.77  | -14.91 → -14.77  | -15.67 → -15.57  |

- Fine-tuning helps every agent; informed gains most (std 5.6 → 0.7, stressed days 22 → 4 in Nicosia).
- After fine-tuning: A closes 80% (Leuven), 84% (Nicosia), 88% (Seville) of the gap, as in FAO-56.
- B adds nothing after fine-tuning (A + B ≈ A): its zero-shot advantage was only extra irrigation.
- Blind stays poor and unstable (seed 1 got worse: -37.8 in Nicosia).
- Story: zero-shot, measuring (A) transfers better than knowing parameters; after adaptation, informed
  is best again but A recovers 80-88% with one sensor reading instead of a soil lab analysis.

## SHAP analysis (4 Dec)
agents/xai/shap_analysis.py; explains expected irrigation (mm) = Σ P(action) × dose; exact SHAP,
300 days explained, 100 background days per condition; 10 seeds.
- Deficit test (A agent): shift θ only 3.14 ± 0.68 mm, A only 2.97 ± 0.74, both together
  0.33 ± 0.19 (FAO-56); AquaCrop fine-tuned 3.57 / 3.73 / 0.35 → the agent uses A − θ
  (FAO-56 depletion) without being told.
- Irrigation vs deficit: starts at 10-20 mm, levels off ~6 mm/day from 30 mm; FAO-56 stress
  starts at ~44 mm (mean RAW); deficit never above 50 mm → irrigates before stress.
- A agent: θ 39%, A 32% of |SHAP| (~70% measured soil info); rain forecast ~4%.
- Fine-tuning: season progress 6.6 → 16.6% (A), 6.1 → 12.6% (informed); adaptation = timing.
- Informed's reliance on wp + fc stays ~37% after fine-tuning: SHAP shares show how much,
  not how an input is used; the failure is not explained by over-reliance on parameters.
- Zero-shot vs home = same model on different days; the real comparison is zero-shot vs fine-tuned.
## Caution intervention: causal test (8 Dec) ★
agents/xai/caution_intervention.py: same trained agents, reading shown δ mm drier (δ = 5/10/15/20),
nothing retrained; 10 seeds, 10 unseen soils x 8 test years per site.
- FAO-56 home: every offset hurts (+10 mm: A -0.4 to -1.8, informed -0.8 to -1.4; 0/10 seeds improve at ≥10 mm, except A Leuven 3/10).
- AquaCrop zero-shot, +10 mm: A Nicosia +3.78 (9/10), Seville +2.59 (9/10), Leuven +0.91 (8/10);
  informed Nicosia +5.26 (7/10), Seville +4.32 (7/10), Leuven +0.86 (7/10). Sweet spot ~10-15 mm; +20 mm declines.
- Stressed days, Nicosia: informed 21.4 → 5.9, A 14.3 → 4.4 at +10 mm (~+50 mm water).
- Spearman(reward without offset, gain at +10 mm), hot sites, 20 agents = -0.96 (p = 2e-11):
  least cautious agents gain most.
- A + 10 mm ≈ fine-tuned A (Nicosia -14.5 vs -14.5, Seville -15.0 vs -15.0; rough: 10 vs 20 soils).
- Conclusion: caution causally trades home efficiency for robustness to model change.