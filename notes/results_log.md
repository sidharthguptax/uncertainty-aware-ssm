# Results Log

Working record of experimental results, interpretations and caveats. Organised by experiment.
Numbers are copied from script output; the per-day tables and JSON files named in each section regenerate them.

---

## 1. Implementation: DS³M replication

Reference: Xu, Peng & Chen, arXiv:2106.02329 v3 (Jan 2025). Official code: github.com/Sherry-Xu/Deep-Switching-State-Space-Model.

The replication follows the **official code** rather than the paper's specification, so that published numbers can be reproduced. Deviations from the paper (documented in the code headers):

| # | Component | Paper | Official code (followed here) |
|---|---|---|---|
| 1 | Transition matrix $\Gamma$ | learned $K \times K$ matrix | $\Gamma = \tfrac12\,\mathrm{softmax}(\mathrm{Linear}(T_0)) + \tfrac12 I$, forcing $\Gamma_{ii} \ge 0.5$ |
| 2 | Variance output | networks output $\log\Sigma$ (eqs. 5, 7) | networks output a standard deviation via Softplus |
| 3 | Network structure | 2-layer MLP per mean and per variance | shared 2-layer ReLU trunk, separate mean and std heads |
| 4 | Emission input | separate $z_t$ per regime in eq. (21) | one $z_t$, sampled under the sampled $d_t$, feeds every regime's emission |
| 5 | Initial conditions | $d_1 \sim$ Uniform, $z_1 \sim N(0,1)$ | $d_0 \sim$ Uniform, $z_0 = 0$ |
| 6 | KL annealing | 0.01 → 1 | 0.01 for the first half of training, then rising to ≈0.51 |

Simplifications relative to the official code:
- No early stopping (theirs averages all past validation losses and rarely triggers).
- No retraining loop. The official `main.py` retrains until the model uses both regimes on the test set; this is not mentioned in the paper.

Error found in the official evaluation: `main.py` compares regime forecasts against `d[-500:]` of the 2001-value label file, while forecast targets are `y[-500:]`. Given the verified alignment (Section 2), their labels are shifted one step later than the observations being forecast. This replication uses correctly aligned labels.

Settings (Appendix C, toy example): GRU hidden size 10, latent dimension 2, $K = 2$, window length 20, Adam (lr 0.001, ReduceLROnPlateau factor 0.1, patience 10), batch size 64, 100 epochs. The backward RNN producing $A_t$ has the same size as $h_t$.

---

## 2. Toy data conventions (verified against the official CSV)

Script: `experiments/toy/check_official.py`.

- **Noise convention.** The paper's $N(0, s)$ in eq. (23) means **standard deviation $s$**, not variance. Evidence: the official data's regime-0 std of $y$ is 19.98; eq. (23) under the standard-deviation reading predicts ≈19.4, and under the variance reading ≈6.6–7.3.
- **Alignment.** In the official files `y[i]` pairs with `d[i]`; `d` has one extra value at the end (2001 vs 2000). With this alignment, regime-1 std of $y$ is 0.76; with the alternative alignment, regime-0 points leak into regime 1 at each switch and it rises to 6.3.
- **Regime-1 discrepancy.** The official regime-1 data (std 0.76) is quieter than eq. (23) predicts under either noise convention (≈1.24 or ≈1.34). Their simulation code is not published, so the source cannot be identified. Consequence: an exact simulator of eq. (23) does not reproduce their dataset; validation therefore uses their CSV directly.
- **Own simulator** (`experiments/toy/simulate_toy.py`, standard-deviation convention): regime stds 19.83 / 1.26; estimated $\Gamma$ diagonal 0.943 / 0.957; mean durations 17.5 / 22.8 (theory: 20).
- **Data split.** The official code uses the last 500 points for testing and splits the first 1500 into 75% training / 25% validation, not the 1000/480/500 subsequences stated in Section 4.1.

---

## 3. Toy replication: 5 seeds

Scripts: `experiments/toy/run_seeds.py`. Results: `experiments/toy/results_5seeds.json`.

| Seed | RMSE | 90% coverage | Regime accuracy | Mean predicted duration |
|---|---|---|---|---|
| 1 | 14.932 | 0.842 | 0.796 | 9.1 |
| 2 | 16.593 | 0.858 | 0.806 | 8.8 |
| 3 | 14.418 | 0.882 | 0.814 | 10.2 |
| 4 | 16.021 | 0.852 | 0.844 | 11.6 |
| 5 | 20.167 | 0.832 | 0.588 | 500 (collapsed) |

**Seed 5 collapsed to a single regime**: it forecast the same regime at all 500 test points, and its validation loss barely decreased. The official code's retraining loop would discard and silently rerun such a run. **Collapse rate: 1 of 5 runs.**

Comparison with the paper (Table 1, DS³M, mean ± std over 5 runs):

| | All 5 seeds | 4 non-collapsed seeds | Paper |
|---|---|---|---|
| RMSE | 16.43 ± 2.26 | 15.49 ± 0.99 | 14.57 ± 0.35 |
| Regime accuracy | 0.770 ± 0.103 | 0.815 ± 0.021 | 0.788 ± 0.033 |
| Mean duration | — | 9.9 | 7.5 / 7.6 |
| 90% coverage | 0.853 ± 0.019 | 0.859 ± 0.017 | not reported |

Learned $\Gamma$, seed 3: $\begin{pmatrix} 0.84 & 0.16 \\ 0.07 & 0.93 \end{pmatrix}$. With regime labels swapped this is $\begin{pmatrix} 0.93 & 0.07 \\ 0.16 & 0.84 \end{pmatrix}$, against the paper's $\begin{pmatrix} 0.91 & 0.09 \\ 0.18 & 0.82 \end{pmatrix}$.

Interpretation:
- Regime accuracy and durations match or exceed the paper (correct label alignment may account for part of the accuracy difference).
- RMSE is about one point higher and more variable across seeds. Training had not converged at 100 epochs in any run.
- Lowest validation loss does not imply lowest RMSE (seed 2: validation loss 159, RMSE 16.6).
- **Coverage is below nominal in every run (0.83–0.88)**, even in-domain on data generated by a switching state-space model. This is the in-domain baseline for later coverage comparisons.

---

## 4. SPY setup

Scripts: `experiments/spy/download_spy.py`, `ds3m/data.py` (`load_spy`).

- **Data:** SPY daily adjusted close (yfinance, `auto_adjust=True`), 1999-12-31 to 2024-12-31; daily log returns $r_t = \log P_t - \log P_{t-1}$; 6,289 returns.
- **Splits:** train 2000–2015 (4,005 windows), validation 2016–2018 (734 windows), test 2019–2024 (1,510 trading days).
- **Normalisation:** training-period mean and std only (mean 0.000155, std 0.01272).
- **Windows:** length 20, built as for the toy data; each test day is forecast from the preceding 20 returns.
- **Model settings:** toy settings (hidden 10, latent 2, $K = 2$, 100 epochs). One training run takes about 7 minutes on the MacBook CPU.
- **Evaluation periods, fixed before any results were seen:**

| Period | Dates |
|---|---|
| 2019 | full year |
| 2020 | full year |
| COVID crash | 2020-02-20 to 2020-04-30 |
| 2021 | full year |
| 2022 | full year |
| 2023–2024 | two years |

---

## 5. SPY: first DS³M fit (seed 3)

> **Superseded in part by Section 8.** Seed 3 turned out to be the only one of five runs in which training proceeded normally under the official recipe. The coverage figures below are not representative of DS³M trained with that recipe.

Scripts: `experiments/spy/train_spy.py`, `experiments/spy/evaluate_spy.py`. Results: `experiments/spy/forecasts_seed3.csv`.

Learned $\Gamma = \begin{pmatrix} 0.99993 & 0.00007 \\ 0.49991 & 0.50009 \end{pmatrix}$.

- Regime 0 is near-absorbing (expected duration ≈15,000 days).
- Regime 1's diagonal sits exactly at the 0.5 floor imposed by deviation 1; the learnable part of its row has gone entirely to "switch back". **The floor is binding.**
- Implied stationary share of regime 1 ≈ 0.01%.

**Regime collapse:** the model forecast regime 0 on every test day (regimes used: 1). In this run DS³M behaved as a single-regime model, with volatility changes handled by the continuous within-regime dynamics.

Point forecasts: RMSE 0.01251 against 0.01255 for always predicting zero. No meaningful point-forecast skill, consistent with the unpredictability of daily return direction.

| Period | Days | 90% coverage | Mean interval width |
|---|---|---|---|
| 2019 | 252 | 0.933 | 0.0286 |
| 2020 | 253 | 0.893 | 0.0482 |
| COVID crash | 50 | 0.780 | 0.0926 |
| 2021 | 252 | 0.917 | 0.0271 |
| 2022 | 251 | 0.865 | 0.0490 |
| 2023–2024 | 502 | 0.898 | 0.0269 |
| **Overall** | 1510 | **0.901** | |

Interpretation: overall coverage is nominal only because over-coverage in calm years offsets under-coverage in stress periods. Intervals widen about 3.4× in the crash relative to calm years, but not enough.

Caveats: single seed (see Section 8 for five seeds); training not converged (validation loss still falling at epoch 100); one value of $K$; 200 Monte Carlo samples per forecast.

---

## 6. SPY: GARCH(1,1) baselines

Script: `experiments/spy/garch_spy.py`. Results: `experiments/spy/forecasts_garch_normal.csv`, `experiments/spy/forecasts_garch_t.csv`.

Same protocol as DS³M: constant mean + GARCH(1,1), parameters estimated on 2000–2015 only and then frozen; one-step-ahead forecasts using data up to the previous day.

Fitted parameters (returns in percent):

| | $\mu$ | $\omega$ | $\alpha$ | $\beta$ | $\alpha+\beta$ | $\nu$ |
|---|---|---|---|---|---|---|
| GARCH-N | 0.0559 | 0.0196 | 0.0991 | 0.8864 | 0.986 | — |
| GARCH-t | 0.0731 | 0.0143 | 0.1016 | 0.8915 | 0.993 | 7.36 |

90% coverage by period, with DS³M (seed 3) for comparison:

| Period | DS³M seed 3 | GARCH-N | GARCH-t |
|---|---|---|---|
| 2019 | 0.933 | 0.944 | 0.937 |
| 2020 | 0.893 | 0.901 | 0.897 |
| COVID crash | 0.780 | 0.800 | 0.800 |
| 2021 | 0.917 | 0.921 | 0.917 |
| 2022 | 0.865 | 0.865 | 0.861 |
| 2023–2024 | 0.898 | 0.912 | 0.908 |
| Overall | 0.901 | 0.909 | 0.905 |

Mean interval width in the crash: DS³M 0.093, GARCH-N 0.116, GARCH-t 0.117.

Interpretation:
- **The qualitative pattern is shared by all models**: over-coverage in calm years, under-coverage in the crash and 2022. It is not specific to DS³M; across five DS³M seeds (Section 8) the crash under-coverage is far more severe than GARCH's.
- DS³M seed 3 vs GARCH in the crash: 39 vs 40 covered days out of 50. This near-parity does **not** hold across seeds: mean DS³M crash coverage over five seeds is 0.436 (Section 8).
- **Heavy tails do not explain the crash under-coverage at the 90% level.** GARCH-t ($\nu \approx 7.4$) and GARCH-N give near-identical coverage; at the 5%/95% points a unit-variance $t_{7.4}$ and a Gaussian nearly coincide. Tail shape should matter at 99%, which has not yet been evaluated.
- GARCH widens its intervals more in the crash than DS³M, with almost no coverage gain.
- GARCH is fitted by maximum likelihood and gives identical results on every run; DS³M's results vary strongly with the random seed (Section 8).

---

## 7. Formal coverage tests

Script: `experiments/spy/coverage_tests.py`; tests in `ds3m/evaluation.py`.

- **Kupiec (1995):** likelihood-ratio test that the miss rate equals the nominal 10%.
- **Christoffersen (1998):** likelihood-ratio test that misses are independent over time (no clustering).

| Model | Miss rate | Kupiec p (overall) | Christoffersen p (overall) | Kupiec p (COVID crash) | Kupiec p (2022) |
|---|---|---|---|---|---|
| DS³M seed 3 | 0.099 | 0.932 | 0.138 | 0.013 | 0.074 |
| GARCH-N | 0.091 | 0.223 | 0.632 | 0.035 | 0.074 |
| GARCH-t | 0.095 | 0.545 | 0.509 | 0.035 | 0.048 |

Interpretation:
- **Over the full test period, all three models pass both standard tests.**
- **In the COVID crash, all three show significant under-coverage** (p < 0.05). 2022 is borderline.
- The standard whole-period backtest therefore declares every model well calibrated while concealing a significant failure during the regime break. This supports the proposal's methodological claim that coverage must be measured around documented regime breaks rather than over an aggregate held-out period.
- No significant clustering overall: about 150 misses over six years dilute the crash-period clustering; 50 days is too short for a reliable clustering test.

Caveats:
- Kupiec assumes independent misses; within the crash misses are likely dependent, so its p-values there are probably too small.
- Six tests (two periods × three models): individual borderline p-values deserve limited weight, although the crash result is consistent across all models.
- Evaluation periods were fixed before results were seen.
- DS³M results are from one seed, and that seed is not representative (Section 8). The GARCH results and the main finding (whole-period tests pass, crash window fails) are unaffected.

---

## 8. SPY: DS³M over 5 seeds, official training recipe

Script: `experiments/spy/run_seeds_spy.py` (variant `official`: date-ordered batches, no gradient clipping). Results: `experiments/spy/summary_5seeds.json`, `experiments/spy/forecasts_seed{1..5}.csv`.

| Seed | Regimes used | Overall | 2019 | 2020 | COVID crash | 2021 | 2022 | 2023–2024 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.812 | 0.925 | 0.676 | 0.220 | 0.877 | 0.641 | 0.876 |
| 2 | 1 | 0.927 | 0.972 | 0.834 | 0.380 | 0.972 | 0.821 | 0.982 |
| 3 | 1 | 0.901 | 0.933 | 0.893 | 0.780 | 0.917 | 0.865 | 0.898 |
| 4 | 1 | 0.875 | 0.948 | 0.771 | 0.340 | 0.948 | 0.701 | 0.942 |
| 5 | 2 | 0.926 | 0.968 | 0.838 | 0.460 | 0.988 | 0.849 | 0.958 |
| **Mean ± std** | | 0.888 ± 0.048 | 0.949 ± 0.021 | 0.802 ± 0.083 | **0.436 ± 0.211** | 0.940 ± 0.045 | 0.775 ± 0.099 | 0.931 ± 0.043 |

GARCH-N / GARCH-t crash coverage for comparison: 0.800 / 0.800.

Learned $\Gamma$ by seed:

| Seed | $\Gamma$ |
|---|---|
| 1 | $\begin{pmatrix} 0.530 & 0.470 \\ 0.017 & 0.983 \end{pmatrix}$ |
| 2 | $\begin{pmatrix} 0.969 & 0.031 \\ 0.480 & 0.520 \end{pmatrix}$ |
| 3 | $\begin{pmatrix} 0.99993 & 0.00007 \\ 0.49991 & 0.50009 \end{pmatrix}$ |
| 4 | $\begin{pmatrix} 0.958 & 0.042 \\ 0.445 & 0.555 \end{pmatrix}$ |
| 5 | $\begin{pmatrix} 0.656 & 0.344 \\ 0.216 & 0.784 \end{pmatrix}$ |

In four seeds one regime is near-absorbing and the other's diagonal sits at or near the 0.5 floor.

Training behaviour (validation loss, printed every 10 epochs):

| Seed | Behaviour | Learning rate |
|---|---|---|
| 1 | fell to epoch 30, then rose and plateaued | cut repeatedly, 1e-8 by epoch 90 |
| 2 | rose almost from the start (17,067 → 21,307) | cut from epoch 30, 1e-8 by epoch 70 |
| 3 | fell steadily (16,835 → 12,473) | stayed at 1e-3 |
| 4 | rose from epoch 10 (14,950 → 15,251) | cut from epoch 30, 1e-8 by epoch 70 |
| 5 | fell slowly (18,344 → 14,217) | cut to 1e-4, then 1e-5 |

Interpretation:
- **Training under the official recipe is unstable on SPY.** In seeds 1, 2 and 4 the validation loss rose early, the scheduler cut the learning rate until training effectively stopped, and the best checkpoint comes from the first 10–30 epochs, i.e. barely-trained models. Only seed 3 trained normally.
- **Regime collapse is the norm on SPY: 4 of 5 seeds** (toy data: 1 of 5). The one seed using two regimes (5) still under-covers badly in the crash (0.46).
- **Crash coverage varies enormously with the seed** (0.22–0.78), and averages 0.436 against GARCH's 0.800. Seed 3's near-parity with GARCH (Sections 5–6) was not representative.
- The paper's undisclosed retraining loop (retrain until both regimes are used) would hide both the collapse rate and the seed sensitivity.

Hypothesised causes (tested in Section 9 — shuffling and clipping did not help; the actual cause is dead single-unit ReLUs in the emission networks):
- Mini-batches are taken in date order and never shuffled: each epoch ends on late-2015 data, and validation is on calmer 2016–2018 data.
- No gradient clipping: the official `main.py` defines `clip = 10` but never applies it.
- The validation loss includes sampled regime paths, so it is noisy; with patience 10 the scheduler may cut the learning rate on noise.

Status: rerun with shuffled batches and gradient clipping at 10 (variant `stable`) — see Section 9.

Two questions to keep separate in the thesis:
1. Does the published training recipe work on financial data? (Evidence so far: no — high collapse rate, high seed sensitivity, concealed by the retraining loop.)
2. Does DS³M work on financial data when trained stably? (Pending.)

---

## 9. SPY: stabilised training, and the dead-ReLU diagnosis

Script: `experiments/spy/run_seeds_spy.py` (variant `stable`: shuffled mini-batches, gradient-norm clipping at 10). Results: `experiments/spy/summary_stable_5seeds.json`, `experiments/spy/forecasts_stable_seed{1..5}.csv`, `experiments/spy/ds3m_spy_stable_seed{1..5}_gamma.json`.

| Seed | Regimes used | Overall | 2019 | 2020 | COVID crash | 2021 | 2022 | 2023–2024 | Train loss at epoch 40 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.849 | 0.937 | 0.727 | 0.280 | 0.917 | 0.673 | 0.920 | 1.452 |
| 2 | 1 | 0.931 | 0.976 | 0.838 | 0.400 | 0.976 | 0.825 | 0.986 | 1.118 |
| 3 | 1 | 0.875 | 0.901 | 0.862 | 0.840 | 0.889 | 0.857 | 0.871 | 1.189 |
| 4 | 1 | 0.901 | 0.956 | 0.802 | 0.380 | 0.960 | 0.765 | 0.960 | 1.419 |
| 5 | 1 | 0.929 | 0.968 | 0.838 | 0.400 | 0.964 | 0.833 | 0.986 | 1.417 |
| **Mean ± std** | | 0.897 ± 0.035 | 0.948 ± 0.030 | 0.813 ± 0.053 | **0.460 ± 0.218** | 0.941 ± 0.037 | 0.790 ± 0.074 | 0.945 ± 0.049 | |

Collapsed runs: **5 of 5**. Compared with the official recipe (crash 0.436 ± 0.211, 4 of 5 collapsed), stabilisation brought no improvement.

Learned $\Gamma$ (diagonal): seed 1 (0.563, 0.954); seed 2 (0.946, 0.537); seed 3 (0.9996, 0.501); seed 4 (0.954, 0.572); seed 5 (0.999, 0.502). In every seed one diagonal entry is at or near the 0.5 floor.

**Training-loss benchmark.** Training data are normalised to mean 0, std 1. A model that always predicts a fixed $N(0,1)$ has average loss $\tfrac12\log(2\pi e) \approx 1.419$, the loss of having learned nothing. Train losses are compared at epoch 40, before the KL weight starts rising (from epoch 50 the annealed KL term raises the training loss independently of fit).
- Seeds 4 and 5 sit at 1.417–1.419, flat from epoch 10: no learning.
- Seed 1 at 1.452: no learning.
- Seeds 2 and 3 are well below (1.118, 1.189): real volatility dynamics were learned.

**Dead-ReLU check** (`experiments/spy/check_dead_relu.py`): share of validation inputs for which each regime's emission trunk outputs exactly zero, and the variation of the predicted emission std across inputs.

| Seed | Regime 0 emission | Regime 1 emission |
|---|---|---|
| 1 | dead (100% zero, std constant) | dead |
| 2 | dead | alive, std nearly constant (variation 0.001) |
| 3 | **alive** (std variation 0.29) | dead |
| 4 | dead | dead |
| 5 | dead | dead |

**8 of 10 regime-specific emission networks are dead.**

> Verified in Section 12: the first version of this check fed random $z \sim N(0,1)$; repeated with the model's own posterior $z$ on training, validation and test data, the verdicts are identical. The dead units are zero for every input in every period, and they are already dead at initialisation.

Mechanism: in the official architecture (deviation 3), each network's hidden width equals its output dimension. For a univariate series ($D = 1$) the emission trunk is $\mathrm{Linear}(12 \to 1) \to \mathrm{ReLU} \to \mathrm{Linear}(1 \to 1) \to \mathrm{ReLU}$, so all information passes through a single ReLU unit. If that unit's input is negative for every data point, it outputs zero everywhere: the emission mean and std become constants, and no gradient reaches the encoder, $z_t$ or the regimes beneath it. Whether this happens depends on the random initialisation and early updates — hence the seed lottery. This is the known "dying ReLU" phenomenon in narrow networks.

Interpretation:
- **Failure to learn** (seeds 1, 4, 5) is caused by dead emission networks in both regimes.
- **Regime collapse is caused by a dead regime, not by the data.** In seed 3, regime 0's emission is alive and regime 1's is dead; a dead regime can only emit one fixed distribution, so the model avoids it and $\Gamma$ pushes it to the 0.5 floor. The SPY "single-regime" result should therefore not be read as evidence that SPY has one regime.
- In seed 2 the prior $\Gamma$ favours regime 0, whose emission is dead, so forecasts have near-constant width despite some learning elsewhere.
- **The only seed with a working emission in its forecasting regime (seed 3) reached 0.84 crash coverage, above GARCH's 0.80.**
- The paper's own univariate experiments (toy, sleep apnea, unemployment) are exposed to the same failure mode; the official retraining loop would conceal it. Toy seed 5's collapse (Section 3) is likely the same mechanism (not yet verified).

This is a precisely characterised failure mode of the published architecture, matching the scope of RQ3 (targeted modification addressing an empirically located failure).

Planned modification (variant `wide`): hidden width 16 in every Gaussian network (transition, emission, posterior), with shuffling and clipping retained. Success criteria: training loss below 1.419 in most seeds, few or no dead networks, and much lower seed-to-seed variation in crash coverage.

---

## 10. Ablation design and pre-specified selection criteria

Recorded while configuration C5 was still training on its first seed, before any of its results were available.

**Purpose.** Replace sequential trial-and-error with a planned ablation in which every change targets a diagnosed mechanism, and every configuration is judged by criteria fixed in advance using training and validation data only.

**Factors**

| Factor | Levels | Mechanism it targets |
|---|---|---|
| Network hidden width | 1 (official, $= D$), 16 | dead single-unit ReLU (Section 9) |
| KL schedule | official (0.01, peaking at ≈0.51), paper (linear 0.01 → 1, then 1), none (constant 1) | posterior copying $y_t$ into $z_t$ when the KL weight is below 1 |
| Training procedure | official (date-ordered batches, no clipping), stabilised (shuffled batches, gradient-norm clipping at 10) | optimisation instability |

**Configurations** (all five seeds, 1–5; toy hyperparameters otherwise; $K = 2$)

| ID | Variant name | Width | KL schedule | Training | Status |
|---|---|---|---|---|---|
| C1 | `official` | 1 | official | official | complete (Section 8) |
| C2 | `stable` | 1 | official | stabilised | complete (Section 9) |
| C3 | `wide` | 16 | official | stabilised | stopped on seed 1 at epoch 20 |
| C4 | `wide_paperkl` | 16 | paper | stabilised | stopped on seed 1 at epoch 30 |
| C5 | `wide_nokl` | 16 | none | stabilised | complete (Section 11) |
| C6 | `stable_nokl` | 1 | none | stabilised | complete (Section 12) |

C6 is a control: C5 differs from C2 in both width and KL schedule, so C6 isolates the effect of the KL schedule at the official width (the dead-ReLU mechanism predicts it should not fix the narrow model).

**Observations from the stopped runs** (training and validation behaviour only; no test-period results were computed):
- C3, seed 1: training loss −1.95 (epoch 10) and −2.90 (epoch 20), i.e. near-zero predicted uncertainty on training data; validation loss 115,853 and 124,402 (≈8× earlier runs); learning rate cut to 1e-4 by epoch 20. Interpretation: with the KL weight at 0.01, the posterior (which sees $y_t$ through $A_t$) copies $y_t$ into $z_t$ and the widened emission reads it back. The narrow official networks cannot exploit this, so the official schedule only appears to work because of the bottleneck.
- C4, seed 1: training loss −0.58 (epoch 10, KL weight 0.19), 0.36 (epoch 20), 1.22 (epoch 30); validation loss 65,990 → 51,181 → 39,844; learning rate cut to 1e-4 by epoch 20 and 1e-5 by epoch 30. Copying occurred while the KL weight was low; recovery was too slow before the scheduler froze training.

Background: KL annealing (Bowman et al., 2016) was introduced to stop a latent variable from being ignored. The failure here is the reverse (the latent variable over-used). With a KL weight below 1 the objective is no longer a lower bound on the likelihood.

**Selection criteria — training and validation data only**

Requirements for a configuration to be considered trained reliably:
1. Training loss at epoch 40 below 1.419 (the loss of a fixed $N(0,1)$) in at least 4 of 5 seeds. For the official KL schedule, epoch 40 precedes any rise in the KL weight; for constant-weight configurations the comparison holds throughout.
2. In each seed, the emission network of the regime used for forecasting is not fully dead (`check_dead_relu`).

Among configurations meeting both requirements, ranking is by:
3. Mean validation loss over the five seeds (computed with KL weight 1, i.e. the negative ELBO, comparable across all configurations).

Also reported for every configuration, but not used for selection: regime collapse rate; seed-to-seed standard deviation of the validation loss.

**Test-period metrics** (overall and per-period coverage, Kupiec and Christoffersen tests) are computed for every completed configuration and reported in full, but **are not used to choose a configuration**. Note for transparency: test-period coverage of C1 and C2 had already been viewed before these criteria were written; the criteria above do not use it.

**Stopping rule.** The ablation is closed once C5 and C6 are complete. No configurations are added in response to test-period results. If no configuration meets the requirements, the finding is that DS³M cannot be trained reliably on SPY with these settings, with the documented mechanisms; the calibration comparison then proceeds with GARCH and the best-validated DS³M configuration, reported with that caveat.

---

## 11. Ablation C5: wide networks, KL weight 1 (`wide_nokl`)

Script: `experiments/spy/run_seeds_spy.py` (variant `wide_nokl`: hidden width 16, constant KL weight 1, shuffled batches, gradient clipping at 10). Results: `experiments/spy/summary_wide_nokl_5seeds.json`, `experiments/spy/forecasts_wide_nokl_seed{1..5}.csv`, `experiments/spy/ds3m_spy_wide_nokl_seed{1..5}_gamma.json`.

### Pre-specified criteria (training and validation only)

| Seed | Train loss, epoch 40 | Lowest printed validation loss | Emission networks (zero activations; std variation) |
|---|---|---|---|
| 1 | 1.171 | 11,814 | alive: 33% / 40%; 0.29 / 0.29 |
| 2 | 1.170 | 11,850 | alive: 50% / 28%; 0.28 / 0.27 |
| 3 | 1.171 | 11,762 | alive: 40% / 33%; 0.31 / 0.31 |
| 4 | 1.174 | 11,797 | alive: 39% / 63%; 0.29 / 0.29 |
| 5 | 1.143 | 10,728 | alive: 34% / 44%; 0.37 / 0.36 |

(Emission columns: regime 0 / regime 1. Partial zero activations are normal for ReLU layers; "dead" means 100%.)

- **Criterion 1 (train loss < 1.419 at epoch 40 in ≥ 4 of 5 seeds): met, 5 of 5.** Training converged smoothly; learning-rate cuts reflect plateaus, not rising validation loss.
- **Criterion 2 (forecasting regime's emission not dead): met.** All 10 regime-specific emission networks are alive, with state-dependent volatility.
- **Criterion 3 (mean validation loss):** ≈ 11,590, against ≈ 14,577 for C1 and ≈ 15,759 for C2 (means of the lowest values printed every 10 epochs; exact saved minima may be slightly lower). Seed 5, the only seed using two regimes in its forecasts, has a clearly lower validation loss (10,728) than the others (≈ 11,800).

C5 meets both requirements. Final selection follows once C6 is complete.

Learned $\Gamma$ (diagonal): seed 1 (0.804, 0.614); seed 2 (0.909, 0.602); seed 3 (0.858, 0.669); seed 4 (0.879, 0.654); seed 5 (0.649, 0.707). No diagonal entry sits at the 0.5 floor.

### Test-period results (reported, not used for selection)

| Seed | Regimes used (majority vote) | Overall | 2019 | 2020 | COVID crash | 2021 | 2022 | 2023–2024 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.874 | 0.889 | 0.877 | 0.820 | 0.889 | 0.845 | 0.871 |
| 2 | 1 | 0.873 | 0.893 | 0.838 | 0.740 | 0.881 | 0.857 | 0.884 |
| 3 | 1 | 0.890 | 0.921 | 0.870 | 0.820 | 0.901 | 0.869 | 0.890 |
| 4 | 1 | 0.885 | 0.913 | 0.866 | 0.800 | 0.905 | 0.869 | 0.878 |
| 5 | 2 | 0.863 | 0.889 | 0.830 | 0.840 | 0.877 | 0.857 | 0.863 |
| **Mean ± std** | | **0.877 ± 0.011** | 0.901 ± 0.015 | 0.856 ± 0.021 | **0.804 ± 0.038** | 0.890 ± 0.012 | 0.859 ± 0.010 | 0.877 ± 0.011 |

Comparison of crash and 2022 coverage: C1 0.436 ± 0.211 / 0.775 ± 0.099; GARCH-N 0.800 / 0.865; GARCH-t 0.800 / 0.861.

Coverage tests (p-values):

| Seed | Miss rate | Kupiec (overall) | Christoffersen (overall) | Kupiec (crash) | Kupiec (2022) |
|---|---|---|---|---|---|
| 1 | 0.126 | 0.001 | 0.783 | 0.086 | 0.006 |
| 2 | 0.127 | 0.001 | 0.416 | 0.001 | 0.030 |
| 3 | 0.110 | 0.205 | 0.247 | 0.086 | 0.111 |
| 4 | 0.115 | 0.053 | 0.987 | 0.035 | 0.111 |
| 5 | 0.137 | 0.000 | 0.440 | 0.189 | 0.030 |

For reference, C1 (official recipe): seeds 1, 2, 4, 5 have p ≈ 0.000 on nearly every test, including Christoffersen (strong clustering of misses); seed 3 is the exception. GARCH-N / GARCH-t: overall Kupiec 0.223 / 0.545, Christoffersen 0.632 / 0.509, crash 0.035 / 0.035.

### Interpretation

- **Seed sensitivity is removed.** Crash coverage ranges 0.74–0.84 across seeds (std 0.038, against 0.211 for C1).
- **Trained stably, DS³M matches GARCH in the stress periods** (crash 0.80 vs 0.80; 2022 0.86 vs 0.865) but does not beat it.
- **In the test period, DS³M's intervals are too narrow but their misses are not clustered.** Overall miss rates 0.110–0.137 (Kupiec rejects in 3 of 5 seeds, one borderline), while Christoffersen passes in all 5 seeds: misses are spread evenly rather than clustered. The model tracks *when* volatility changes. This differs from GARCH (calibrated on average over the test period, under-covers only in the crash) and from C1 (clustered misses from near-constant intervals).
- **Correction (see the calibration-period results below):** an earlier version of this section described the test-period under-coverage as a constant level offset, a fixed property of DS³M's intervals. That is not supported: in 2016–2018 the same models *over*-cover. The miss rate depends on the period.
- On the toy data DS³M also under-covered (0.84–0.88, Section 3). Whether this reflects a systematic property of its intervals or the particular test segments is now an open question.
- **Hypothesis, weakened:** that the emission noise, learned with $z_t$ drawn from the posterior (which has seen $y_t$), is too small for prior-sampled $z_{T+1}$ at forecast time. If that were the main effect, intervals would be too narrow in every period; the calibration-period over-coverage argues against it.
- **Regime usage:** the majority-vote metric reports one regime in 4 of 5 seeds, yet both regimes' emission networks are alive in every seed and no $\Gamma$ diagonal is at the floor. The metric cannot distinguish an unused regime from an occasionally used one; posterior regime probabilities over the test period are needed before drawing conclusions about SPY's regime structure. (Resolved in Section 21: the posterior equals the prior in all five seeds, including seed 5.)

Caveats: 5 seeds × 4 tests gives many p-values; the consistent patterns (overall under-coverage, absence of clustering) carry more weight than individual rejections. Validation-loss comparison uses printed values (every 10 epochs).

### Calibration-period forecasts (2016–2018)

Script: `experiments/spy/calib_forecasts.py`. Results: `experiments/spy/calib_garch_{normal,t}.csv`, `experiments/spy/calib_wide_nokl_seed{1..5}.csv`. These forecasts cover every trading day of the validation years (754 days), with parameters fitted on 2000–2015 only; they serve as the calibration set for the conformal methods.

| Model | 90% coverage, 2016–2018 | 90% coverage, test (2019–2024) |
|---|---|---|
| GARCH-N | 0.944 | 0.909 |
| GARCH-t | 0.932 | 0.905 |
| C5 seed 1 | 0.918 | 0.874 |
| C5 seed 2 | 0.930 | 0.873 |
| C5 seed 3 | 0.920 | 0.890 |
| C5 seed 4 | 0.936 | 0.885 |
| C5 seed 5 | 0.895 | 0.863 |

All models over-cover in 2016–2018, one of the calmest stretches in SPY's history, and cover less in the test period, which contains the COVID crash and 2022. For C5 the shift crosses the nominal level: too wide in calibration, too narrow in test.

### Prediction for the conformal experiment, recorded before it is run

- **Split conformal** learns a single correction from 2016–2018. Because every model over-covers there, it will *narrow* the intervals, so test-period coverage is expected to get **worse** for both DS³M and GARCH. Split conformal's guarantee requires the calibration and test periods to be exchangeable; 2016–2018 and 2019–2024 plainly are not.
- **ACI** updates online from test-period outcomes and does not assume exchangeability, so it is expected to bring test-period coverage back towards 0.90, overall and (more slowly) in the stress periods.
- If observed, this ordering — split conformal worse, ACI better — is a direct demonstration of the exchangeability failure under regime change that motivates the thesis.
- This replaces the earlier prediction (now withdrawn) that conformal correction would work better for DS³M than for GARCH because of a constant offset.

---

## 12. Ablation C6, closing the ablation, and the refined diagnosis

### C6: official width, KL weight 1 (`stable_nokl`)

Results: `experiments/spy/summary_stable_nokl_5seeds.json`, `experiments/spy/forecasts_stable_nokl_seed{1..5}.csv`.

Pre-specified criteria:

| Seed | Train loss, epoch 40 | Lowest printed validation loss | Emission networks (regime 0 / regime 1) |
|---|---|---|---|
| 1 | 1.459 | 14,918 | dead / dead |
| 2 | 1.295 | 12,888 | dead / alive but constant |
| 3 | 1.206 | 11,888 | alive / dead |
| 4 | 1.415 | 15,413 | dead / dead |
| 5 | 1.296 | 12,849 | dead / dead |

- **Criterion 1** is met on the letter (4 of 5 below 1.419), but seed 4 passes by 0.004 while showing the stuck pattern (flat at 1.415–1.418 from epoch 20).
- **Criterion 2 is not met:** in most seeds the emission network of the forecasting regime is dead.
- **Criterion 3:** mean validation loss ≈ 13,591.

Test-period results (reported, not used for selection):

| Seed | Regimes used | Overall | 2019 | 2020 | COVID crash | 2021 | 2022 | 2023–2024 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 0.891 | 0.960 | 0.783 | 0.360 | 0.948 | 0.765 | 0.946 |
| 2 | 2 | 0.922 | 0.964 | 0.830 | 0.400 | 0.972 | 0.821 | 0.972 |
| 3 | 1 | 0.891 | 0.921 | 0.877 | 0.820 | 0.889 | 0.873 | 0.894 |
| 4 | 1 | 0.881 | 0.948 | 0.771 | 0.360 | 0.952 | 0.725 | 0.944 |
| 5 | 2 | 0.926 | 0.972 | 0.842 | 0.480 | 0.980 | 0.829 | 0.966 |
| **Mean ± std** | | 0.902 ± 0.020 | 0.953 ± 0.020 | 0.821 ± 0.044 | **0.484 ± 0.194** | 0.948 ± 0.036 | 0.802 ± 0.058 | 0.945 ± 0.031 |

Learned $\Gamma$ (diagonal): seed 1 (0.539, 0.871); seed 2 (0.758, 0.665); seed 3 (0.9988, 0.503); seed 4 (0.930, 0.593); seed 5 (0.671, 0.735).

### Closing the ablation

| Config | Width | KL | Training | Criterion 1 | Criterion 2 | Mean validation loss |
|---|---|---|---|---|---|---|
| C1 | 1 | official | official | not met | not met | ≈ 14,577 |
| C2 | 1 | official | stabilised | not met | not met | ≈ 15,759 |
| C3 | 16 | official | stabilised | stopped (copying) | — | — |
| C4 | 16 | paper | stabilised | stopped (copying, frozen LR) | — | — |
| **C5** | **16** | **none (1)** | **stabilised** | **met (5/5)** | **met** | **≈ 11,590** |
| C6 | 1 | none (1) | stabilised | met on the letter (4/5) | not met | ≈ 13,591 |

**Selected configuration: C5**, on training and validation criteria only. The selection does not depend on how C6's seed 4 is judged: C5 ranks first on validation loss regardless. The ablation is closed.

Conclusions from the ablation:
- **Width is the decisive factor.** Only the widened configuration trains reliably in every seed; at the official width, dead units persist under every training procedure and KL schedule.
- **The KL weight also matters.** At the official width, KL weight 1 (C6) gives learning in more seeds than the official schedule (C2), and with wide networks a KL weight below 1 allows copying (C3, C4). Both fixes are needed.

### Refined diagnosis

**(a) Validity of the dead-unit check.** The first version fed random $z \sim N(0,1)$. It was repeated with the model's own posterior $z$ and on training, validation and test data separately (`experiments/spy/check_dead_relu.py`). For all narrow configurations (C1, C2, C6) the verdicts are unchanged: dead units are zero for every input in every period. An alternative explanation — units active only in turbulent training periods — is therefore rejected. C5's networks are alive in all periods (28–63% zero activations, normal for ReLU layers).

**(b) Dead at initialisation** (`experiments/spy/check_init_and_sigma.py`). Untrained models built with the same seeds show exactly the trained pattern: seed 1 dead/dead, seed 2 dead/alive, seed 3 alive/dead, seeds 4–5 dead/dead. The pattern is also identical across C1, C2 and C6, which share initial weights per seed. The dead units are dead from the start, fixed by the random initialisation; no training procedure can revive them. This explains why neither stabilisation (C2) nor the KL change (C6) fixed the narrow model.

**(c) Posterior labelling through $d_t$.** A dead emission network still outputs a constant Gaussian, with different constants per regime (training data, C6):

| Seed | Regime 0 (mean, std) | Regime 1 (mean, std) | Train loss, epoch 40 |
|---|---|---|---|
| 1 | −0.984, 0.658 | 0.246, 0.714 | 1.459 |
| 2 | 0.069, 0.473 | −0.087, 1.422 | 1.295 |
| 3 | −0.006, 0.851 (alive, varies) | 0.315, 0.461 | 1.206 |
| 4 | −0.000, 0.820 | 0.084, 0.429 | 1.415 |
| 5 | −0.086, 1.394 | 0.071, 0.457 | 1.296 |

In seeds 2 and 5 one regime is narrow and the other wide. The training objective weights each regime's likelihood by the posterior $q_{\phi_d}(d_t)$, which sees $y_t$ through $A_t$; the posterior can assign calm days to the narrow regime and volatile days to the wide one, i.e. label each day after seeing it. This yields training losses well below 1.419 with no working emission network. At forecast time the regime is drawn from the prior $\Gamma$, with no access to $y_{T+1}$, so the forecast is a near-fixed mixture — consistent with these seeds' poor crash coverage (0.40, 0.48). This is the same class of leak as the copying of $y_t$ into $z_t$ in C3/C4, through the discrete latent instead. Seed 4 has differing constants (0.82 / 0.43) yet remained stuck at 1.415; that case is not explained.

**(d) Weaknesses of the pre-specified criteria**, recorded rather than corrected after the fact:
1. Criterion 1 has no margin below 1.419; a stuck seed can pass by a negligible amount (C6 seed 4).
2. A training loss below 1.419 is not sufficient evidence of forecasting ability, because posterior labelling through $d_t$ can produce it (C6 seeds 2, 5).

Neither weakness affects the selection: C5 meets both requirements clearly and ranks first on validation loss.

---

## 13. Conformal recalibration: split conformal vs ACI

Script: `experiments/spy/conformal_spy.py`; methods in `ds3m/conformal.py`. Results: `experiments/spy/conformal_results.csv`, `experiments/spy/conformal_{split,aci}_*.csv`. Predictions were recorded in Section 11 before this was run.

**Method.**
- Conformity score per day: $s_t = |y_t - c_t| / w_t$, with $c_t$ the interval centre and $w_t$ its half-width. Recalibrated interval: $[c_t - q\,w_t,\; c_t + q\,w_t]$. Model-agnostic; uses only the saved interval bounds.
- **Split conformal:** $\hat q$ is the conformal $(1-\alpha)$ quantile of the 2016–2018 calibration scores, with the finite-sample correction $k = \lceil (n+1)(1-\alpha) \rceil$; applied unchanged to the whole test period.
- **ACI** (Gibbs & Candès, 2021): $q_t$ is the conformal $(1-\alpha_t)$ quantile of all scores observed before day $t$ (calibration plus earlier test days); $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \mathrm{err}_t)$, with $\gamma = 0.005$ (the authors' default, fixed in advance, not tuned). Implementation choice: when $\alpha_t \le 0$, $q_t$ is capped at the largest score observed so far instead of an infinite interval.
- Models: GARCH-N, GARCH-t, and the selected configuration C5 (five seeds).

**Split-conformal factors and ACI range**

| Model | Split $\hat q$ | ACI $q_t$ range |
|---|---|---|
| GARCH-N | 0.870 | 0.84–1.10 |
| GARCH-t | 0.913 | 0.86–1.08 |
| C5 seeds 1–5 | 0.954, 0.911, 0.948, 0.926, 1.019 | 0.95–1.20, 0.91–1.28, 0.95–1.18, 0.92–1.16, 1.01–1.28 |

**Results (90% coverage; mean width in daily log-return units)**

| Model | Method | Overall | 2019 | COVID crash | 2022 | Mean width | Kupiec p | Christoffersen p |
|---|---|---|---|---|---|---|---|---|
| GARCH-N | raw | 0.909 | 0.944 | 0.80 | 0.865 | 0.036 | 0.223 | 0.632 |
| GARCH-N | split | 0.869 | 0.917 | 0.76 | 0.805 | 0.031 | 0.000 | 0.996 |
| GARCH-N | ACI | 0.900 | 0.909 | 0.78 | 0.876 | 0.034 | 1.000 | 0.975 |
| GARCH-t | raw | 0.905 | 0.937 | 0.80 | 0.861 | 0.035 | 0.545 | 0.509 |
| GARCH-t | split | 0.877 | 0.921 | 0.76 | 0.829 | 0.032 | 0.005 | 0.870 |
| GARCH-t | ACI | 0.900 | 0.913 | 0.80 | 0.880 | 0.034 | 1.000 | 0.801 |
| C5 (5 seeds) | raw | 0.877 ± 0.011 | — | 0.804 ± 0.038 | 0.859 ± 0.010 | 0.0319 | 3 of 5 reject | all pass |
| C5 (5 seeds) | split | 0.858 ± 0.012 | — | 0.780 ± 0.060 | 0.843 ± 0.014 | 0.0303 | 5 of 5 reject | all pass |
| C5 (5 seeds) | ACI | **0.899 ± 0.001** | — | **0.852 ± 0.018** | **0.891 ± 0.005** | 0.0346 | all pass | all pass |

C5 + ACI by seed — crash: 0.84, 0.84, 0.86, 0.84, 0.88; 2022: 0.888, 0.896, 0.896, 0.884, 0.888; 2019: 0.897, 0.893, 0.897, 0.893, 0.901.

**Outcome against the recorded predictions**
- **Prediction 1 (split conformal makes test coverage worse): confirmed.** $\hat q < 1$ for 6 of 7 models — calibrated on the calm 2016–2018 period, it narrowed the intervals — and test coverage fell for all of them. Both GARCH models, which passed the overall Kupiec test before recalibration, fail it afterwards (p = 0.000, 0.005). The exception, C5 seed 5 ($\hat q = 1.02$), is essentially unchanged. A method with a finite-sample guarantee made every model worse because the calibration and test periods are not exchangeable.
- **Prediction 2 (ACI restores coverage): confirmed.** Overall coverage is 0.90 for every model (ACI's long-run guarantee, so the overall figure no longer discriminates between models). Calm-year over-coverage is removed (GARCH-N 2019: 0.944 → 0.909).

**Comparison in the stress periods**
- **COVID crash:** C5 + ACI 0.852 ± 0.018 against GARCH + ACI 0.78 (N) and 0.80 (t). All five C5 seeds (0.84–0.88) exceed both GARCH variants. GARCH-N + ACI is *worse* than raw GARCH-N in the crash (0.80 → 0.78).
- **2022:** C5 + ACI 0.891 ± 0.005 against 0.876 / 0.880.
- **At essentially equal mean width over the whole test period** (0.035 against 0.034). *Correction (Section 14):* equal width holds on average over 2019–2024, not within each period. The interval score shows that the better width allocation holds in the crash and in calm 2019, but not in 2022, where DS³M's higher coverage came at a cost the interval score judges not worth paying.

**Interpretation.** C5's test-period misses were not clustered (Section 11), so its intervals track *when* volatility changes and ACI only needs to correct the level. GARCH's crash failure is one of timing: the shock arrives faster than ACI with $\gamma = 0.005$ can respond, and ACI had narrowed GARCH's intervals during calm 2019, leaving it worse placed when the crash began. Neither DS³M alone nor GARCH alone is calibrated under regime change. *Revised in Section 14:* on coverage alone, DS³M + ACI is best in both stress periods; on the interval score, which also accounts for width and miss size, its advantage holds in the abrupt COVID break and in calm periods but not in 2022.

**Caveats**
- The crash covers 50 days: 0.852 vs 0.80 is about 2.6 more covered days. The consistency across all five seeds carries the weight, but it is one crash.
- 2022: about 4 more covered days out of 251.
- $\gamma$ fixed in advance (not tuned); AgACI would remove the choice.
- Coverage alone favours wide intervals; the formal comparison with the interval score is in Section 14.
- 200 Monte Carlo samples per DS³M forecast.

---

## 14. Interval-score comparison: DS³M vs GARCH

Script: `experiments/spy/interval_score_spy.py`; functions `interval_score` and `diebold_mariano` in `ds3m/evaluation.py`. Inputs: the raw and ACI-recalibrated test forecasts of C5 (five seeds) and GARCH-N / GARCH-t.

**Method.**
- **Interval score** (Gneiting & Raftery, 2007) for a central $(1-\alpha)$ interval $[\ell, u]$ and outcome $y$: $\mathrm{IS}_\alpha = (u - \ell) + \tfrac{2}{\alpha}(\ell - y)\mathbb{1}\{y < \ell\} + \tfrac{2}{\alpha}(y - u)\mathbb{1}\{y > u\}$, with $\alpha = 0.10$ (miss penalty factor 20). Lower is better; a proper scoring rule that combines width and miss size. Reported ×100 (percentage points).
- **Diebold–Mariano test** (1995) on daily score differences $d_t = \mathrm{IS}^{\mathrm{C5}}_t - \mathrm{IS}^{\mathrm{GARCH}}_t$, with a Newey–West (Bartlett) long-run variance using $\lfloor n^{1/3} \rfloor$ lags by default, and the Harvey–Leybourne–Newbold (1997) small-sample correction ($\mathrm{DM}^* = \mathrm{DM}\sqrt{(n-1)/n}$ for one-step forecasts, compared with $t_{n-1}$). One test per seed; counts of seeds with lower score and of seeds significantly better/worse at 5%.

**Results** (mean interval score ×100; C5 averaged over seeds; HLN-corrected tests)

| Comparison | Period | GARCH | C5 | C5 lower in | Significantly better / worse |
|---|---|---|---|---|---|
| Raw vs GARCH-N | Overall | 4.673 | 4.571 | 5/5 | 2 / 0 |
| | 2019 | 3.504 | 3.183 | 5/5 | 5 / 0 |
| | COVID crash | 18.775 | 17.225 | 4/5 | 1 / 0 |
| | 2022 | 6.424 | 6.696 | 0/5 | 0 / 2 |
| Raw vs GARCH-t | Overall | 4.680 | 4.571 | 5/5 | 2 / 0 |
| | 2019 | 3.487 | 3.183 | 5/5 | 5 / 0 |
| | COVID crash | 18.952 | 17.225 | 4/5 | 2 / 0 |
| | 2022 | 6.445 | 6.696 | 0/5 | 0 / 2 |
| ACI vs GARCH-N + ACI | Overall | 4.687 | 4.592 | 5/5 | 0 / 0 |
| | 2019 | 3.417 | 3.211 | 5/5 | 3 / 0 |
| | COVID crash | 19.386 | **16.827** | **5/5** | **4 / 0** |
| | 2022 | 6.508 | 6.748 | 0/5 | 0 / 0 |
| ACI vs GARCH-t + ACI | Overall | 4.694 | 4.592 | 5/5 | 0 / 0 |
| | 2019 | 3.428 | 3.211 | 5/5 | 3 / 0 |
| | COVID crash | 19.274 | **16.827** | **5/5** | **3 / 0** |
| | 2022 | 6.507 | 6.748 | 0/5 | 0 / 1 |

The HLN correction changed few verdicts relative to the uncorrected test (crash raw vs GARCH-N 2 → 1; crash ACI vs GARCH-t 4 → 3; 2022 ACI vs GARCH-N, significantly worse 1 → 0).

**Robustness to the lag choice** (COVID crash, after ACI; DM p-values over 0, 3, 6 and 10 lags):

| Seed | vs GARCH-N + ACI | vs GARCH-t + ACI |
|---|---|---|
| 1 | 0.008–0.019 | 0.030–0.067 (borderline) |
| 2 | 0.004–0.008 | 0.001–0.007 |
| 3 | 0.005–0.017 | 0.008–0.029 |
| 4 | 0.58–0.68 (not significant) | 0.72–0.77 (not significant) |
| 5 | 0.023–0.051 | 0.015–0.030 |

The crash result does not depend on the lag choice: seeds 2, 3 and 5 are significant at every setting, seed 1 is robust against GARCH-N and borderline against GARCH-t, and seed 4 is never significant (its score is lower but not distinguishably so).

**Findings (after ACI, DS³M = selected configuration C5)**
- **COVID crash:** DS³M has a lower interval score in all five seeds (16.8 against 19.3–19.4, about 13% lower), significantly in 3–4 of 5, robust to the HAC lag choice.
- **Calm 2019:** DS³M lower in all seeds; significant in 3 of 5.
- **2022:** GARCH lower in all five seeds; significant in at most one.
- **Overall:** DS³M slightly lower (about 2%) in all seeds; not significant.

**Hypothesis (from one example of each kind of period).** COVID was an abrupt shock (volatility jumped within days); 2022 was a persistent high-volatility bear market. GARCH's very persistent volatility ($\alpha + \beta \approx 0.99$) suits sustained regimes; DS³M appears better under abrupt breaks and in calm periods. Testing this needs more episodes of each type (other assets or longer histories).

**Caveats**
- Many tests (2 methods × 2 baselines × 4 periods × 5 seeds); the consistency of direction across seeds carries more weight than individual p-values.
- One crash and one bear market.
- Not yet established why DS³M loses in 2022 (wider intervals vs larger misses): to be decomposed.

**Qualified by Section 17.** Against GJR-GARCH, the leverage-aware classical baseline added afterwards, the COVID-crash advantage is no longer significant (1 of 5 seeds). The findings above hold against symmetric GARCH(1,1).

---

## 15. Fixed model vs walk-forward refits: design (recorded before running)

Script: `experiments/spy/run_refits_spy.py`. Output: `experiments/spy/forecasts_refit_wide_nokl_seed{1..5}.csv` (one 2019–2024 series per seed), refit weights `experiments/spy/ds3m_spy_refit{year}_seed{seed}.pt`.

**Question.** DS³M assumes a time-homogeneous regime process (Section 1; constant $\Gamma$). Does periodic refitting, which makes $\Gamma$ and all other parameters piecewise constant across refit windows, improve calibration over a single fixed model on non-stationary financial data? Committed to reporting the result whether positive or negative.

**Design**
- Configuration: C5 (selected, Section 12), seeds 1–5, each refit trained from scratch (no warm start).
- Cadence: yearly, at the start of each test year 2019–2024 (six refits per seed).
- Windows for test year $Y$: training 2000 to end of $Y-4$ (expanding); validation $Y-3$ to $Y-1$ (three years, fixed length); forecasts for year $Y$, one step ahead.
- Normalisation: each refit's own training-period mean and std.
- The 2019 refit uses exactly the fixed model's split and seed, so it doubles as a reproducibility check.
- Evaluation: the six yearly forecast tables per seed are joined into one 2019–2024 series and compared with fixed C5 on coverage by period, Kupiec/Christoffersen tests and the interval score (raw and with ACI, ACI calibrated on the same 2016–2018 calibration scores as before).
- GARCH counterpart (run separately): GARCH-N and GARCH-t re-estimated yearly on all data up to the end of $Y-1$. This gives GARCH slightly more recent data than DS³M's training window, so any DS³M advantage is conservative.
- Monte Carlo samples: 200 per forecast (as for the fixed-model comparisons).

**Prediction.** The 2020 refit's training data end in 2016 and its validation in 2019, so it has not seen a crash: COVID-crash coverage should be similar to the fixed model. Any benefit should appear from 2021 onwards, once 2020 enters validation and then training, and especially in 2023–2024.

---

## 16. Fixed model vs walk-forward refits: DS³M results

Script: `experiments/spy/refit_analysis.py`. Inputs: `experiments/spy/forecasts_wide_nokl_seed{1..5}.csv` (fixed C5) and `experiments/spy/forecasts_refit_wide_nokl_seed{1..5}.csv` (yearly refits, design in Section 15). Each refit seed is compared with the fixed model of the same seed. This section compares DS³M with itself only; the comparison with GARCH needs GARCH re-estimated on the same yearly schedule (pending).

**Reproducibility check.** The 2019 refit uses the fixed model's split and seed and reproduces its learned $\Gamma$ exactly in all five seeds. Differences in 2019 therefore come only from Monte Carlo noise (a different draw of the 200 samples), so the 2019 row is the noise yardstick for the other rows.

**Coverage** (90% intervals; mean ± std over seeds 1–5)

| Period | Fixed | Refit | Refit higher in |
|---|---|---|---|
| Overall | 0.877 ± 0.011 | 0.888 ± 0.009 | 4/5 |
| 2019 | 0.901 ± 0.015 | 0.907 ± 0.009 | 4/5 |
| 2020 | 0.856 ± 0.021 | 0.851 ± 0.016 | 1/5 |
| COVID crash | 0.804 ± 0.038 | 0.808 ± 0.050 | 3/5 |
| 2021 | 0.890 ± 0.012 | 0.893 ± 0.013 | 3/5 |
| 2022 | 0.859 ± 0.010 | 0.885 ± 0.008 | 5/5 |
| 2023–2024 | 0.877 ± 0.011 | 0.895 ± 0.018 | 4/5 |

**Width and interval score** (mean over seeds; interval score ×100 as in Section 14; Diebold–Mariano refit vs fixed per seed, HLN-corrected, 5%)

| Period | Width fixed | Width refit | IS fixed | IS refit | Refit lower in | Significantly better / worse |
|---|---|---|---|---|---|---|
| Overall | 0.0319 | 0.0326 | 4.571 | 4.537 | 4/5 | 1 / 0 |
| 2019 | 0.0244 | 0.0245 | 3.183 | 3.191 | 2/5 | 0 / 0 |
| 2020 | 0.0458 | 0.0454 | 7.394 | 7.287 | 5/5 | 0 / 0 |
| COVID crash | 0.0962 | 0.0975 | 17.225 | 16.753 | 4/5 | 0 / 0 |
| 2021 | 0.0239 | 0.0241 | 3.347 | 3.290 | 4/5 | 0 / 0 |
| 2022 | 0.0484 | 0.0494 | 6.696 | 6.635 | 4/5 | 0 / 0 |
| 2023–2024 | 0.0244 | 0.0262 | 3.398 | 3.403 | 2/5 | 0 / 0 |

**Width-matched check.** To separate extra width from better placement, the fixed model's intervals were widened uniformly around their own centres (`recalibrate` from `ds3m/conformal.py`) by the ratio of refit to fixed mean width, per seed and period, and coverage recomputed. If the widened fixed model matches refit's coverage, the gain is explained by width alone.

| Period | Fixed | Fixed widened to refit width | Refit | Width ratio |
|---|---|---|---|---|
| Overall | 0.877 | 0.884 | 0.888 | 1.024 |
| 2019 | 0.901 | 0.902 | 0.907 | 1.003 |
| 2020 | 0.856 | 0.854 | 0.851 | 0.992 |
| COVID crash | 0.804 | 0.804 | 0.808 | 1.014 |
| 2021 | 0.890 | 0.892 | 0.893 | 1.009 |
| 2022 | 0.859 | 0.867 | 0.885 | 1.023 |
| 2023–2024 | 0.877 | 0.898 | 0.895 | 1.074 |

"Placement" here means everything except average width: refit can move interval centres and redistribute width across days.

**Interpretation**
- Refitting never makes DS³M significantly worse, in any period or seed. Interval scores are lower in most periods, but only one seed's improvement is significant (overall), none within a period.
- **2022: mostly earned.** Coverage rises 0.859 → 0.885 in 5/5 seeds. Uniform widening to the same mean width gives only 0.867, so about 0.018 of the 0.026 gain (≈70%) comes from placement, consistent with the slightly lower interval score. In absolute terms the gain is modest: 0.018 of ≈250 trading days is about 4–5 extra days covered per seed.
- **2023–2024: bought with width.** Width +7%, interval score flat; the width-matched fixed model reaches 0.898, at least as high as refit. Plausible cause: the 2023 and 2024 refits validate on windows containing 2022 and learn wider intervals for a calmer period.
- **COVID crash: unchanged**, as predicted in Section 15. Width-matched coverage equals fixed coverage (0.804); one more year of pre-crash training data cannot teach the model about a crash.
- **2019 noise yardstick:** differences of about ±0.01 in interval score and ±0.005 in coverage are Monte Carlo noise; 2019 shows no significant seed.
- **Against the prediction:** the crash part was confirmed. The benefit was expected mainly in 2023–2024; it appeared most clearly in 2022 instead, and the 2023–2024 coverage gain turned out to be width only.
- **Conclusion:** yearly walk-forward refitting partly addresses the time-homogeneity assumption on $\Gamma$ (it helps in a new persistent volatility regime, 2022) but does not solve it: it cannot anticipate abrupt events and can over-widen afterwards. Reported as committed in Section 15.

**Learned $\Gamma$ across refits** (from `experiments/spy/ds3m_spy_refit{year}_seed{seed}_gamma.json`; range over the six refit years per seed)

| Seed | $\Gamma_{11}$ range | $\Gamma_{22}$ range |
|---|---|---|
| 1 | 0.773–0.811 | 0.600–0.646 |
| 2 | 0.909–0.913 | 0.584–0.602 |
| 3 | 0.773–0.858 | 0.644–0.755 |
| 4 | 0.845–0.910 | 0.591–0.712 |
| 5 | 0.603–0.723 | 0.644–0.738 |

Within a seed, $\Gamma_{11}$ moves by 0.004–0.12 across refit years; across seeds in the same year it spans 0.19–0.31 (e.g. 2019: 0.649–0.909). So for regime 1 the seed determines the learned persistence more than the data window does. For $\Gamma_{22}$ the within-seed and across-seed spreads are similar (≈0.02–0.12 vs ≈0.06–0.17), so the observation holds for regime 1 only.

---

## 17. GJR-GARCH baseline: a leverage-aware classical benchmark

Scripts: `experiments/spy/garch_spy.py` (new arguments `o` and `fit_end`), `experiments/spy/calib_forecasts.py`, `experiments/spy/conformal_spy.py`, `experiments/spy/interval_score_spy.py` (baselines collected in `BASELINES`). New files: `experiments/spy/forecasts_gjr_{normal,t}.csv`, `experiments/spy/calib_gjr_{normal,t}.csv`, `experiments/spy/conformal_{split,aci}_forecasts_gjr_{normal,t}.csv`; GJR rows added to `experiments/spy/conformal_results.csv`.

**Why it was added (decided before any GJR result was seen).** The supervisor asked whether the GARCH baselines are benchmarked in the literature. GARCH(1,1) is the standard reference (Hansen & Lunde, 2005: no evidence that it is outperformed on exchange rates), but the same study finds it clearly inferior to models with a leverage effect on equity (IBM) returns. For an equity index, GJR-GARCH (Glosten, Jagannathan & Runkle, 1993) is therefore the stronger classical baseline. Added on that argument alone; not part of the original design.

**Model.** $\sigma_t^2 = \omega + \alpha a_{t-1}^2 + \gamma a_{t-1}^2 \mathbb{1}\{a_{t-1} < 0\} + \beta \sigma_{t-1}^2$, with $a_{t-1}$ the previous return minus the constant mean. $\gamma = 0$ gives GARCH(1,1). Same protocol as Section 6: estimated on 2000–2015, frozen, one-step-ahead forecasts; Gaussian (GJR-N) and Student-t (GJR-t) innovations.

**Checks.** With `o = 0` the extended function reproduces the Section 6 parameters and forecast files exactly; re-running the calibration-period script reproduces the DS³M and GARCH calibration files exactly; the GARCH rows of the interval-score comparison reproduce Section 14 to the last digit.

**Fitted parameters** (returns in percent; persistence $\alpha + \beta + \gamma/2$)

| | $\mu$ | $\omega$ | $\alpha$ | $\gamma$ | $\beta$ | Persistence | $\nu$ |
|---|---|---|---|---|---|---|---|
| GJR-N | 0.0153 | 0.0211 | 0.0000 | 0.1762 | 0.8934 | 0.981 | — |
| GJR-t | 0.0392 | 0.0166 | 0.0000 | 0.1835 | 0.8938 | 0.986 | 8.68 |

- $\alpha$ at its lower bound and $\gamma \approx 0.18$: volatility responds only to negative returns, the standard result for the S&P 500. With a parameter on the boundary the usual standard errors are unreliable; the forecasts are unaffected.
- $\nu$ rises from 7.36 (GARCH-t) to 8.68: part of the apparent tail heaviness under symmetric GARCH is asymmetry.

**Coverage** (90% intervals)

| Period | GARCH-N | GARCH-t | GJR-N | GJR-t | C5 raw (5 seeds) | C5 + ACI (5 seeds) |
|---|---|---|---|---|---|---|
| Overall | 0.909 | 0.905 | 0.909 | 0.903 | 0.877 | 0.899 |
| 2019 | 0.944 | 0.937 | 0.944 | 0.933 | — | — |
| 2020 | 0.901 | 0.897 | 0.909 | 0.897 | — | — |
| COVID crash | 0.800 | 0.800 | **0.860** | **0.860** | 0.804 | 0.852 |
| 2021 | 0.921 | 0.917 | 0.913 | 0.905 | — | — |
| 2022 | 0.865 | 0.861 | 0.884 | 0.880 | 0.859 | 0.891 |
| 2023–2024 | 0.912 | 0.908 | 0.902 | 0.902 | — | — |

Mean width in the crash: GJR-N 0.121, GJR-t 0.121 (GARCH 0.116–0.117). GJR covers 43 of 50 crash days against GARCH's 40, with intervals about 4% wider, and is slightly narrower than GARCH in calm years.

**Conformal recalibration** (calibration period 2016–2018, as Section 13)

| Model | Calib. coverage | Split $q$ | Method | Overall | Crash | 2022 | Kupiec $p$ | Christoffersen $p$ |
|---|---|---|---|---|---|---|---|---|
| GJR-N | 0.944 | 0.863 | raw | 0.909 | 0.86 | 0.884 | 0.223 | 0.434 |
| | | | split | 0.857 | 0.78 | 0.801 | 0.000 | 0.292 |
| | | | ACI | 0.899 | 0.84 | 0.873 | 0.932 | 0.929 |
| GJR-t | 0.936 | 0.888 | raw | 0.903 | 0.86 | 0.880 | 0.666 | 0.970 |
| | | | split | 0.862 | 0.80 | 0.813 | 0.000 | 0.302 |
| | | | ACI | 0.899 | 0.84 | 0.880 | 0.864 | 0.884 |

- GJR without recalibration passes both coverage tests over the full test period; it is the best-calibrated model before recalibration.
- Split conformal degrades GJR as it did GARCH and DS³M (Section 13): the calm calibration period gives $q < 1$, which shrinks test intervals. The non-exchangeability finding now holds for three model classes.
- ACI does not help GJR in the crash (0.86 → 0.84, one day): its raw intervals already adapt quickly, leaving little to correct. In the crash, C5 + ACI (0.852) and GJR (0.84–0.86) are within one day of each other.

**Interval score: C5 vs GJR** (×100, lower is better; HLN-corrected Diebold–Mariano per seed, default lags; counts out of 5 seeds)

| Comparison | Period | GJR | C5 | C5 lower in | Significantly better / worse |
|---|---|---|---|---|---|
| Raw vs GJR-N | Overall | 4.553 | 4.571 | 2/5 | 0 / 0 |
| | 2019 | 3.376 | 3.183 | 5/5 | 5 / 0 |
| | COVID crash | 17.309 | 17.225 | 3/5 | 0 / 0 |
| | 2022 | 6.431 | 6.696 | 0/5 | 0 / 2 |
| Raw vs GJR-t | Overall | 4.567 | 4.571 | 3/5 | 0 / 0 |
| | 2019 | 3.360 | 3.183 | 5/5 | 3 / 0 |
| | COVID crash | 17.371 | 17.225 | 3/5 | 0 / 0 |
| | 2022 | 6.465 | 6.696 | 0/5 | 0 / 2 |
| ACI vs GJR-N + ACI | Overall | 4.569 | 4.592 | 3/5 | 0 / 0 |
| | 2019 | 3.323 | 3.211 | 5/5 | 2 / 0 |
| | COVID crash | 17.595 | 16.827 | 4/5 | 1 / 0 |
| | 2022 | 6.491 | 6.748 | 0/5 | 0 / 3 |
| ACI vs GJR-t + ACI | Overall | 4.599 | 4.592 | 3/5 | 0 / 0 |
| | 2019 | 3.340 | 3.211 | 5/5 | 2 / 0 |
| | COVID crash | 17.649 | 16.827 | 4/5 | 1 / 0 |
| | 2022 | 6.515 | 6.748 | 0/5 | 0 / 2 |

**Robustness to the lag choice** (COVID crash, after ACI; DM p-values over 0, 3, 6 and 10 lags)

| Seed | vs GJR-N + ACI | vs GJR-t + ACI |
|---|---|---|
| 1 | 0.80–0.84 | 0.79–0.83 |
| 2 | 0.010–0.074 | 0.004–0.064 |
| 3 | 0.17–0.38 | 0.21–0.40 |
| 4 | 0.25–0.37 | 0.35–0.43 |
| 5 | 0.09–0.13 | 0.04–0.10 |

Only seed 2 is significant, and only with lags ≥ 3; seed 5 is borderline against GJR-t at 6–10 lags; the others are not close.

**Findings**
- **COVID crash: no significant DS³M advantage over GJR.** C5 + ACI scores about 4–5% lower than GJR + ACI (16.8 vs 17.6) in 4/5 seeds, but is significant in only one seed. Against GJR without recalibration (17.3) the gap is about 3%. The robust crash advantage of Section 14 (13% lower, 3–4 of 5 seeds significant) holds against symmetric GARCH only.
- **Calm 2019: DS³M better**, in all five seeds against every GJR variant; significant in 5/5 (raw vs GJR-N), 3/5 (raw vs GJR-t) and 2/5 (after ACI).
- **2022: GJR better**, lower than C5 in all five seeds; C5 significantly worse in 2–3 seeds.
- **Overall: tie.** Means within 0.03, no seed significant in either direction.
- **Interpretation (hypothesis, untested).** Much of DS³M's crash advantage over GARCH may come from reacting more strongly to falls than to rises, which GJR captures with the single parameter $\gamma$. Testable by checking whether DS³M's predicted interval width responds asymmetrically to the sign of the previous return (a news-impact curve for DS³M).
- **Consequence for Section 14's hypothesis** (DS³M better under abrupt breaks, GARCH under persistent regimes): the abrupt-break part does not hold against GJR. What remains is that DS³M is better in calm periods and worse in the persistent 2022 regime, against both classical baselines.
- **Consequence for the refit comparison** (Section 15): the yearly GARCH counterpart will include GJR-N and GJR-t as well.

**Caveats**
- Adds 2 baselines × 2 methods × 4 periods × 5 seeds tests to Section 14's set; consistency across seeds carries more weight than single p-values.
- One crash with 50 trading days: one day of coverage is 0.02.

---

## 18. Walk-forward refits: baselines, and refit DS³M vs refit baselines

Scripts: `experiments/spy/garch_refit_spy.py` (yearly baseline refits), `experiments/spy/refit_analysis.py` (all refit comparisons; Section 16 covers its first three blocks). New files: `experiments/spy/forecasts_refit_{garch,gjr}_{normal,t}.csv`; `experiments/spy/conformal_aci_forecasts_refit_wide_nokl_seed{1..5}.csv`; `experiments/spy/conformal_aci_forecasts_refit_{garch,gjr}_{normal,t}.csv`.

**Design** (as Section 15, with GJR added per Section 17)
- GARCH-N, GARCH-t, GJR-N, GJR-t re-estimated at the start of each test year $Y = 2019, \dots, 2024$ on all data from 2000 to the end of $Y-1$; forecasts one step ahead for every day of $Y$; the six years joined into one 2019–2024 series per model. Parameters are frozen within a year; the volatility filter uses all returns up to the previous day, as in the fixed version.
- The baselines' estimation data end the day before the forecast year, three years later than DS³M's training data (DS³M also needs a validation window). This favours the baselines, so any DS³M advantage is conservative.
- Unlike DS³M, the 2019 baseline refit is not identical to the fixed model (estimation ends in 2018, not 2015).
- Check: each refit series has exactly the dates of the fixed series (1,510 days; asserted in the script).
- ACI on refit forecasts starts from each model's fixed 2016–2018 calibration scores (`calib_*.csv`), as recorded in Section 15, and then adapts online.
- Comparisons: interval score ×100, HLN-corrected Diebold–Mariano with default lags; DS³M per seed (counts out of 5); baselines are deterministic (one test per model and period).

**Baseline parameters across refit years** (returns in percent; year = forecast year, estimated on data to the end of the previous year)

| Year | GARCH-N $\alpha$ / $\beta$ | GARCH-t $\alpha$ / $\beta$ / $\nu$ | GJR-N $\alpha$ / $\gamma$ / $\beta$ | GJR-t $\gamma$ / $\beta$ / $\nu$ |
|---|---|---|---|---|
| Fixed (to 2015) | 0.099 / 0.886 | 0.102 / 0.892 / 7.36 | 0.000 / 0.176 / 0.893 | 0.184 / 0.894 / 8.68 |
| 2019 | 0.110 / 0.876 | 0.112 / 0.887 / 6.18 | 0.000 / 0.187 / 0.886 | 0.198 / 0.888 / 6.95 |
| 2020 | 0.118 / 0.865 | 0.121 / 0.878 / 6.06 | 0.000 / 0.200 / 0.877 | 0.212 / 0.879 / 6.80 |
| 2021 | 0.129 / 0.854 | 0.132 / 0.867 / 5.96 | 0.009 / 0.184 / 0.876 | 0.217 / 0.876 / 6.50 |
| 2022 | 0.130 / 0.852 | 0.135 / 0.862 / 5.95 | 0.008 / 0.189 / 0.874 | 0.226 / 0.871 / 6.50 |
| 2023 | 0.127 / 0.857 | 0.131 / 0.868 / 6.13 | 0.006 / 0.182 / 0.882 | 0.216 / 0.878 / 6.65 |
| 2024 | 0.124 / 0.859 | 0.128 / 0.870 / 6.34 | 0.004 / 0.178 / 0.886 | 0.211 / 0.880 / 6.90 |

- Volatility reacts faster in more recent data: $\alpha$ (or $\gamma$) up, $\beta$ down, persistence nearly unchanged.
- Tails heavier than in the fixed fit ($\nu$ about 6 for GARCH-t, 6.5–7 for GJR-t), already in the 2019 refit, i.e. from 2016–2018 data (which include the February 2018 volatility spike), before COVID.
- The crash did not increase estimated asymmetry under GJR-N: $\gamma$ falls (0.200 → 0.184) and $\alpha$ becomes slightly positive once 2020 enters the data, consistent with the large rebound days of March 2020. Under GJR-t, $\gamma$ rises slightly (0.212 → 0.226).

**Baselines, fixed → refit** (interval score ×100; DM p-value of refit vs fixed)

| Period | GARCH-N | GARCH-t | GJR-N | GJR-t |
|---|---|---|---|---|
| Overall | 4.673 → 4.650 (0.195) | 4.680 → 4.672 (0.614) | 4.553 → 4.540 (0.243) | 4.567 → 4.572 (0.673) |
| 2019 | 3.504 → 3.476 (0.018) | 3.487 → 3.473 (0.351) | 3.376 → 3.350 (0.015) | 3.360 → 3.342 (0.211) |
| 2020 | 7.699 → 7.535 (0.036) | 7.746 → 7.640 (0.152) | 7.418 → 7.297 (0.020) | 7.451 → 7.361 (0.085) |
| COVID crash | 18.775 → 18.012 (0.011) | 18.952 → 18.405 (0.080) | 17.309 → 16.794 (0.003) | 17.371 → 16.920 (0.012) |
| 2021 | 3.548 → 3.537 (0.478) | 3.546 → 3.540 (0.753) | 3.393 → 3.395 (0.822) | 3.396 → 3.400 (0.826) |
| 2022 | 6.424 → 6.465 (0.186) | 6.445 → 6.488 (0.135) | 6.431 → 6.474 (0.048) | 6.465 → 6.561 (0.002) |
| 2023–2024 | 3.423 → 3.437 (0.188) | 3.422 → 3.440 (0.150) | 3.344 → 3.356 (0.013) | 3.357 → 3.378 (0.044) |

Coverage, fixed → refit: crash GARCH 0.800 → 0.820, GJR-N 0.860 → 0.880, GJR-t unchanged at 0.860; 2022 GJR-N 0.884 → 0.865, GJR-t 0.880 → 0.857; overall 0.909 → 0.909 (GARCH-N), 0.905 → 0.903 (GARCH-t), 0.909 → 0.903 (GJR-N), 0.903 → 0.895 (GJR-t).

- **Crash: refitting helps every baseline by 3–4%**, significantly for GARCH-N, GJR-N and GJR-t, although the 2020 refit has not seen a crash (data to 2019). The gain comes from the faster reaction learned on 2016–2019 data.
- **2022: refitting hurts GJR** (significantly), while it helped DS³M (Section 16). Possible mechanism, untested: the 2022 refit includes 2020, whose rebounds lower $\beta$ (GJR-t 0.894 → 0.871); a less persistent model fits a persistent bear market worse.
- **2023–2024:** small significant worsening for GJR (about 0.5%).
- **Overall:** no baseline changes significantly. Yearly refitting is not a free improvement: it trades faster crash response for lower persistence.

**Refit DS³M vs refit baselines, raw forecasts** (cell: baseline IS · DS³M lower in · significantly better / worse)

| Period | DS³M IS | vs GARCH-N | vs GARCH-t | vs GJR-N | vs GJR-t |
|---|---|---|---|---|---|
| Overall | 4.537 | 4.650 · 5/5 · 2/0 | 4.672 · 5/5 · 3/0 | 4.540 · 4/5 · 0/0 | 4.572 · 4/5 · 0/0 |
| 2019 | 3.191 | 3.476 · 5/5 · 5/0 | 3.473 · 5/5 · 5/0 | 3.350 · 5/5 · 3/0 | 3.342 · 5/5 · 3/0 |
| 2020 | 7.287 | 7.535 · 4/5 · 0/0 | 7.640 · 4/5 · 1/0 | 7.297 · 4/5 · 0/0 | 7.361 · 4/5 · 0/0 |
| COVID crash | 16.753 | 18.012 · 4/5 · 1/0 | 18.405 · 5/5 · 1/0 | 16.794 · 3/5 · 0/0 | 16.920 · 3/5 · 0/0 |
| 2021 | 3.290 | 3.537 · 5/5 · 5/0 | 3.540 · 5/5 · 5/0 | 3.395 · 5/5 · 2/0 | 3.400 · 5/5 · 2/0 |
| 2022 | 6.635 | 6.465 · 0/5 · 0/0 | 6.488 · 0/5 · 0/0 | 6.474 · 0/5 · 0/0 | 6.561 · 2/5 · 0/0 |
| 2023–2024 | 3.403 | 3.437 · 5/5 · 0/0 | 3.440 · 5/5 · 0/0 | 3.356 · 0/5 · 0/0 | 3.378 · 0/5 · 0/0 |

**Refit DS³M vs refit baselines, after ACI** (same layout)

| Period | DS³M IS | vs GARCH-N | vs GARCH-t | vs GJR-N | vs GJR-t |
|---|---|---|---|---|---|
| Overall | 4.569 | 4.664 · 5/5 · 1/0 | 4.695 · 5/5 · 3/0 | 4.564 · 4/5 · 0/0 | 4.613 · 4/5 · 0/0 |
| 2019 | 3.217 | 3.407 · 5/5 · 3/0 | 3.434 · 5/5 · 4/0 | 3.320 · 5/5 · 1/0 | 3.342 · 5/5 · 2/0 |
| 2020 | 7.298 | 7.612 · 4/5 · 0/0 | 7.705 · 5/5 · 2/0 | 7.339 · 4/5 · 0/0 | 7.441 · 4/5 · 0/0 |
| COVID crash | 16.396 | 18.546 · 5/5 · 3/0 | 18.708 · 5/5 · 3/0 | 17.036 · 4/5 · 0/0 | 17.216 · 4/5 · 1/0 |
| 2021 | 3.327 | 3.519 · 5/5 · 3/0 | 3.554 · 5/5 · 3/0 | 3.410 · 5/5 · 0/0 | 3.427 · 5/5 · 0/0 |
| 2022 | 6.713 | 6.532 · 0/5 · 0/0 | 6.533 · 0/5 · 0/0 | 6.531 · 0/5 · 0/1 | 6.597 · 1/5 · 0/0 |
| 2023–2024 | 3.423 | 3.451 · 4/5 · 0/0 | 3.465 · 5/5 · 0/0 | 3.386 · 0/5 · 0/0 | 3.430 · 3/5 · 0/0 |

Coverage after ACI: DS³M (mean of 5 seeds) overall 0.900, crash 0.840, 2022 0.900; crash GARCH-N 0.800, GARCH-t 0.820, GJR-N 0.840, GJR-t 0.860; 2022 GARCH-N 0.880, GARCH-t 0.892, GJR-N 0.869, GJR-t 0.873; overall 0.898–0.900 for all baselines. In 2022 DS³M + ACI covers more than GJR but scores worse: wider, not better placed.

Refit DS³M + ACI has the lowest crash interval score of any configuration evaluated (16.40; fixed DS³M + ACI 16.83, refit GJR-N raw 16.79).

**Summary against the strongest baseline, GJR-N, in all four settings** (GJR-N IS vs DS³M IS; DS³M seeds significantly better / worse)

| Period | Fixed, raw | Fixed, ACI | Refit, raw | Refit, ACI |
|---|---|---|---|---|
| Overall | 4.553 vs 4.571 (0/0) | 4.569 vs 4.592 (0/0) | 4.540 vs 4.537 (0/0) | 4.564 vs 4.569 (0/0) |
| 2019 | 3.376 vs 3.183 (5/0) | 3.323 vs 3.211 (2/0) | 3.350 vs 3.191 (3/0) | 3.320 vs 3.217 (1/0) |
| COVID crash | 17.309 vs 17.225 (0/0) | 17.595 vs 16.827 (1/0) | 16.794 vs 16.753 (0/0) | 17.036 vs 16.396 (0/0) |
| 2022 | 6.431 vs 6.696 (0/2) | 6.491 vs 6.748 (0/3) | 6.474 vs 6.635 (0/0) | 6.531 vs 6.713 (0/1) |

**Findings**
- **Under yearly refitting of every model**, DS³M is never significantly worse than any baseline in any period without recalibration, and significantly worse in one seed only once after ACI (2022 vs GJR-N). With fixed models it was significantly worse in 2022 in 2–3 seeds.
- **Against GARCH(1,1)**, refit DS³M is better overall (1–3 seeds significant), in calm years (2019, 2021: 3–5 seeds) and, after ACI, in the crash (3/5).
- **Against GJR**, refit DS³M is tied overall and in the crash, better in calm years (2019: 1–3 seeds; 2021: 0–2), and worse but not significantly in 2022 and 2023–2024.
- **Main empirical result (all four settings):** DS³M is never better than GJR-GARCH overall. It is consistently better in calm periods and consistently worse in the persistent 2022 regime; refitting reduces the 2022 gap from significant to mostly not significant. In the crash it is numerically better after ACI but almost never significantly. The deep regime-switching model matches, but does not beat, a one-parameter leverage extension of GARCH.

**Caveats**
- Many tests (4 baselines × 2 methods × 7 periods × 5 seeds); direction consistent across seeds carries more weight than single p-values.
- One crash (50 days) and one persistent bear market.
- ACI on refit forecasts starts from the fixed models' calibration scores; with $\gamma = 0.005$ the starting point matters mainly in the first months of 2019.

**Coverage tests on the refit forecasts** (`experiments/spy/refit_analysis.py`, last block; same tests as Section 7; p-values)

| Model | Method | Miss rate | Kupiec | Christoffersen | Crash Kupiec | 2022 Kupiec |
|---|---|---|---|---|---|---|
| DS³M s1 | raw | 0.106 | 0.444 | 0.992 | 0.013 | 0.422 |
| DS³M s2 | raw | 0.114 | 0.077 | 0.877 | 0.013 | 0.548 |
| DS³M s3 | raw | 0.126 | 0.001 | 0.382 | 0.189 | 0.162 |
| DS³M s4 | raw | 0.105 | 0.496 | 0.260 | 0.004 | 0.548 |
| DS³M s5 | raw | 0.109 | 0.236 | 0.991 | 0.647 | 0.693 |
| GARCH-N | raw | 0.091 | 0.223 | 0.434 | 0.086 | 0.111 |
| GARCH-t | raw | 0.097 | 0.666 | 0.522 | 0.086 | 0.229 |
| GJR-N | raw | 0.097 | 0.666 | 0.737 | 0.647 | 0.074 |
| GJR-t | raw | 0.105 | 0.551 | 0.881 | 0.371 | 0.030 |
| DS³M s1 | ACI | 0.098 | 0.796 | 0.479 | 0.086 | 0.851 |
| DS³M s2 | ACI | 0.101 | 0.932 | 0.929 | 0.371 | 0.983 |
| DS³M s3 | ACI | 0.101 | 0.864 | 0.338 | 0.647 | 0.983 |
| DS³M s4 | ACI | 0.097 | 0.730 | 0.187 | 0.004 | 0.654 |
| DS³M s5 | ACI | 0.101 | 0.932 | 0.846 | 0.647 | 0.851 |
| GARCH-N | ACI | 0.100 | 1.000 | 0.539 | 0.035 | 0.316 |
| GARCH-t | ACI | 0.101 | 0.864 | 0.884 | 0.086 | 0.693 |
| GJR-N | ACI | 0.101 | 0.932 | 0.929 | 0.189 | 0.111 |
| GJR-t | ACI | 0.102 | 0.797 | 0.280 | 0.371 | 0.162 |

- **Refitting repairs DS³M's overall calibration in most seeds.** Fixed C5 raw rejected the overall Kupiec test in 3 of 5 seeds (Section 13, `conformal_results.csv`: p = 0.001, 0.001, 0.205, 0.053, 0.000); refit C5 raw rejects in 1 of 5 (seed 3, miss rate 0.126). All baselines pass with or without refitting.
- **Crash:** refit DS³M raw still rejects in 3 of 5 seeds (miss rate too high); no raw baseline rejects. After ACI, DS³M rejects in 1 seed (s4) and GARCH-N rejects. With 50 days these tests have low power.
- **2022:** only refit GJR-t rejects (p = 0.030), consistent with refitting hurting GJR-t in 2022.
- **After ACI every model passes the overall Kupiec test** (miss rates 0.097–0.102), as ACI is designed to achieve.
- **Christoffersen:** no rejections for any model, raw or ACI: misses do not cluster detectably at a one-day lag over 2019–2024.

---

## 19. Interval-score decomposition: width vs miss penalties

Script: `experiments/spy/decompose_is.py`. Splits the interval score (×100, $\alpha = 0.10$) into width, the penalty for outcomes below the interval ($\tfrac{2}{\alpha}(\ell - y)$ on those days) and the penalty for outcomes above it. Raw forecasts; DS³M averaged over seeds 1–5; the totals reproduce the scores of Sections 14, 16–18 exactly.

| Period | Model | Width | Penalty below | Penalty above | Total | Misses below / above |
|---|---|---|---|---|---|---|
| Overall | DS³M fixed | 3.189 | 0.988 | 0.394 | 4.571 | 102.2 / 83.8 |
| | DS³M refit | 3.265 | 0.905 | 0.367 | 4.537 | 91.0 / 78.4 |
| | GARCH-N | 3.553 | 0.910 | 0.210 | 4.673 | 88 / 49 |
| | GJR-N | 3.486 | 0.830 | 0.237 | 4.553 | 87 / 50 |
| | GJR-N refit | 3.460 | 0.840 | 0.240 | 4.540 | 93 / 53 |
| 2019 | DS³M fixed | 2.440 | 0.624 | 0.119 | 3.183 | 13.4 / 11.6 |
| | DS³M refit | 2.448 | 0.619 | 0.124 | 3.191 | 13.0 / 10.4 |
| | GARCH-N | 2.832 | 0.584 | 0.088 | 3.504 | 10 / 4 |
| | GJR-N | 2.766 | 0.526 | 0.083 | 3.376 | 10 / 4 |
| | GJR-N refit | 2.724 | 0.543 | 0.083 | 3.350 | 11 / 5 |
| 2020 | DS³M fixed | 4.578 | 2.186 | 0.630 | 7.394 | 17.8 / 18.6 |
| | DS³M refit | 4.539 | 2.148 | 0.600 | 7.287 | 19.2 / 18.4 |
| | GARCH-N | 5.347 | 2.137 | 0.215 | 7.699 | 16 / 9 |
| | GJR-N | 5.387 | 1.865 | 0.166 | 7.418 | 15 / 8 |
| | GJR-N refit | 5.283 | 1.812 | 0.201 | 7.297 | 16 / 9 |
| COVID crash | DS³M fixed | 9.623 | 6.632 | 0.970 | 17.225 | 6.8 / 3.0 |
| | DS³M refit | 9.753 | 6.319 | 0.681 | 16.753 | 6.8 / 2.8 |
| | GARCH-N | 11.598 | 6.513 | 0.664 | 18.775 | 6 / 4 |
| | GJR-N | 12.053 | 5.225 | 0.031 | 17.309 | 6 / 1 |
| | GJR-N refit | 11.954 | 4.840 | 0.000 | 16.794 | 6 / 0 |
| 2021 | DS³M fixed | 2.386 | 0.714 | 0.247 | 3.347 | 15.2 / 12.4 |
| | DS³M refit | 2.405 | 0.648 | 0.236 | 3.290 | 14.8 / 12.2 |
| | GARCH-N | 2.764 | 0.671 | 0.114 | 3.548 | 12 / 8 |
| | GJR-N | 2.668 | 0.620 | 0.105 | 3.393 | 13 / 9 |
| | GJR-N refit | 2.668 | 0.633 | 0.094 | 3.395 | 13 / 9 |
| 2022 | DS³M fixed | 4.837 | 1.276 | 0.584 | 6.696 | 23.8 / 11.6 |
| | DS³M refit | 4.944 | 1.111 | 0.580 | 6.635 | 18.0 / 10.8 |
| | GARCH-N | 4.783 | 1.146 | 0.495 | 6.424 | 23 / 11 |
| | GJR-N | 4.763 | 1.078 | 0.590 | 6.431 | 20 / 9 |
| | GJR-N refit | 4.735 | 1.132 | 0.607 | 6.474 | 24 / 10 |
| 2023–2024 | DS³M fixed | 2.445 | 0.561 | 0.392 | 3.398 | 32.0 / 29.6 |
| | DS³M refit | 2.625 | 0.448 | 0.331 | 3.403 | 26.0 / 26.6 |
| | GARCH-N | 2.791 | 0.458 | 0.174 | 3.423 | 27 / 17 |
| | GJR-N | 2.661 | 0.442 | 0.240 | 3.344 | 29 / 20 |
| | GJR-N refit | 2.670 | 0.457 | 0.229 | 3.356 | 29 / 20 |

**Findings**
- **Why DS³M loses in 2022.** Fixed DS³M vs GJR-N: total gap 0.265 = width +0.074, penalty below +0.198, penalty above −0.006. About three quarters of the loss is larger and more frequent misses on falls (23.8 vs 20 days below the interval). Refit DS³M misses fewer falls than GJR (18 vs 20) and its penalty below is close to GJR's (1.111 vs 1.078), but it gets there by widening (4.944 vs 4.763): the refit gap of 0.161 is almost entirely width (+0.181). Refitting converts DS³M's 2022 loss from downside misses into excess width.
- **Why DS³M wins in calm years: sharpness.** 2019: DS³M's intervals are about 12% narrower than GJR's (2.44 vs 2.77), which outweighs its larger penalties (+0.13 combined). The same holds in 2021.
- **The crash is a tie between two opposite strategies.** DS³M is much narrower (9.6–9.8 vs 12.0) but pays more for misses (penalty below 6.3–6.6 vs 4.8–5.2; above 0.7–1.0 vs 0.0–0.03). GJR is wide and almost never misses a rally.
- **Miss asymmetry.** Classical models miss mostly on the downside (GARCH-N 88 below / 49 above; GJR-N 87 / 50), as expected for symmetric intervals around a constant positive mean on negatively skewed returns. DS³M's misses are nearly symmetric (102 / 84 fixed; 91 / 78 refit), so it misses many more rallies (above-penalty 0.37–0.39 vs 0.21–0.24 overall). DS³M's narrow intervals cost it mainly on the upside in calm years and on the downside in 2022 and the crash.
- **Summary.** DS³M's advantage is sharpness; its cost is tail misses, on both sides. GJR's advantage is the tails, especially the downside.

---

## 20. News-impact check: does DS³M's interval width respond asymmetrically?

Script: `experiments/spy/news_impact.py`. Tests the hypothesis of Section 17 (DS³M's crash advantage over GARCH may come from reacting more to falls than to rises, as GJR does).

**Method.** For each model's fixed 2019–2024 forecasts (one model over the whole period, so no refit jumps), OLS of the daily change in log interval width on the size of the previous day's fall and of its rise (in percent): $\Delta \log w_t = c + b_{\downarrow} \max(-r_{t-1}, 0) + b_{\uparrow} \max(r_{t-1}, 0) + e_t$. Newey–West (HAC, 5 lags) standard errors; Wald test of $b_{\downarrow} = b_{\uparrow}$. GARCH-N and GJR-N serve as references with known behaviour.

| Model | $b_{\downarrow}$ (per 1% fall) | $b_{\uparrow}$ (per 1% rise) | p ($b_{\downarrow} = b_{\uparrow}$) |
|---|---|---|---|
| DS³M s1 | +0.0786 | −0.0581 | 0.000 |
| DS³M s2 | +0.0565 | −0.0973 | 0.000 |
| DS³M s3 | +0.0871 | −0.0599 | 0.000 |
| DS³M s4 | +0.0760 | −0.0559 | 0.000 |
| DS³M s5 | +0.0432 | −0.1089 | 0.000 |
| GARCH-N | +0.0571 | +0.0376 | 0.003 |
| GJR-N | +0.0861 | −0.0086 | 0.000 |

**Reference check.** GJR-N widens after falls and does not respond to rises ($\alpha = 0$), as its parameters imply. GARCH-N widens after both; its mild asymmetry comes from centring shocks on a positive constant mean, which makes falls larger shocks than rises of the same size.

**Findings**
- **DS³M has learned an asymmetric response, in all five seeds** ($p < 0.001$). After a fall its intervals widen about as much as GJR's (+0.04 to +0.09 per 1%, GJR +0.086).
- **It is more asymmetric than GJR:** after a rise its intervals narrow (−0.06 to −0.11 per 1%), whereas GJR's do not change. This resembles the behaviour of implied volatility, which tends to fall on up days.
- **Hypothesis of Section 17 supported:** DS³M learned the leverage effect from 20-day return windows without it being built in, which is consistent with its advantage over symmetric GARCH vanishing against GJR.
- **Consistent with Section 19** (not proven): narrowing after rises would explain DS³M's many upside misses, for example missing large rebound days that follow rises, as in March–April 2020 (upside penalty in the crash 0.7–1.0 vs GJR 0.0–0.03).

**Caveats.** A linear, one-lag description of a nonlinear model; DS³M's width carries Monte Carlo noise (200 samples), which adds noise to the dependent variable but does not bias the slopes.

---

## 21. Regime usage over the test period

Script: `experiments/spy/regime_usage.py`. Output: `experiments/spy/regimes_wide_nokl_seed{1..5}.csv` (daily probabilities). Fixed C5, seeds 1–5, 2019–2024.

**Method.**
- $p_{\text{post}}$: posterior probability that day $T$ is in regime 1, estimated from 200 draws of $d_T$ from the inference network (which sees the window including $y_T$).
- $p_{\text{pred}}$: probability that day $T+1$ is in regime 1, the quantity the forecast uses: $p_{\text{pred}} = (1 - p_{\text{post}})\,\Gamma_{01} + p_{\text{post}}\,\Gamma_{11}$ (exact).
- Reference: the stationary probability of regime 1 under $\Gamma$, $\pi_1 = \Gamma_{01} / (\Gamma_{01} + \Gamma_{10})$, i.e. the long-run share of regime 1 implied by the transition matrix alone, without any data. $\pi_1$ was computed from the saved $\Gamma$ before seeds 3–5 were inspected, as a prediction.

| Seed | $\Gamma$ diagonal | $\pi_1$ | Mean $p_{\text{post}}$ | Days $p_{\text{post}} > 0.5$ | $p_{\text{pred}}$ range | Crash mean $p_{\text{post}}$ | corr($p_{\text{post}}$, $\lvert y \rvert$) | corr($p_{\text{post}}$, width) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.804, 0.613 | 0.336 | 0.342 | 0 / 1510 | 0.29–0.39 | 0.345 | −0.02 | −0.08 |
| 2 | 0.909, 0.602 | 0.186 | 0.189 | 0 / 1510 | 0.15–0.25 | 0.208 | +0.05 | +0.15 |
| 3 | 0.858, 0.669 | 0.301 | 0.315 | 0 / 1510 | 0.25–0.37 | 0.338 | +0.13 | +0.27 |
| 4 | 0.879, 0.654 | 0.259 | 0.274 | 0 / 1510 | 0.21–0.35 | 0.306 | +0.16 | +0.18 |
| 5 | 0.649, 0.707 | 0.545 | 0.544 | 1317 / 1510 | 0.50–0.58 | 0.528 | −0.05 | −0.06 |

Period means of $p_{\text{post}}$ (2019, 2020, 2021, 2022, 2023–2024) stay within 0.02 of the overall mean in every seed; the largest movement is the COVID crash in seeds 3 and 4 (+0.02 to +0.03).

**Findings**
- **The regime posterior equals the prior.** In every seed the mean posterior probability of regime 1 is within 0.015 of $\pi_1$, the share implied by $\Gamma$ alone; the predictions for seeds 3–5 were confirmed (0.301 vs 0.315, 0.259 vs 0.274, 0.545 vs 0.544). The day-to-day variation is mostly Monte Carlo noise (standard error of $p_{\text{post}}$ with 200 draws ≈ 0.03).
- **Regime collapse in 5 of 5 seeds, in the strict sense:** the regime carries (almost) no information about the data. Regime 1 is never more likely than not in seeds 1–4, and in seed 5 the probability sits just above 0.5 on every day.
- **Seed 5's apparent use of two regimes was an artefact of the majority-vote metric** (Section 11: 88.5% of days in regime 1): with $p \approx 0.545$ on every day, the 200-sample majority vote flips at random, usually towards regime 1 (87% of days have $p_{\text{post}} > 0.5$).
- **A trace of signal in seeds 3 and 4:** weak positive correlation with $\lvert y \rvert$ and width (0.13–0.27) and a crash rise of 0.02–0.03. Averaged over 50 days this exceeds sampling noise, but it moves $p_{\text{pred}}$ by about 0.01: negligible for the forecasts.
- **Consequence.** On SPY every forecast mixes the two regime networks in fixed proportions. All state-dependent behaviour of DS³M — volatility tracking, the asymmetric response of Section 20, the sharpness of Section 19 — comes from the continuous part (GRU encoder $h_t$ and latent $z_t$). DS³M matches GJR-GARCH (Sections 17–18) without using its switching mechanism: on this data it acts as a deep continuous state-space model.
- **Link to Section 12:** consistent with the posterior-labelling diagnosis there. Even with live emission networks (C5), training does not produce regimes that the forecast can use.

**Caveat.** Fixed models only; the refit models' $\Gamma$ are very close to the fixed ones within each seed (Section 16), so the same is expected but not verified.

---

## 22. Final robustness run: 1,000 Monte Carlo samples, 90% and 99% intervals

Scripts: `experiments/spy/final_forecasts.py` (forecasts), `experiments/spy/final_analysis.py` (analysis). Outputs in `experiments/spy/final/`: `{fixed,refit}_ds3m_seed{1..5}_{90,99}.csv`, `{fixed,refit}_{garch,gjr}_{normal,t}_99.csv`, and the full printout `final_analysis.txt`. `garch_forecasts` gained a `level` argument (90% results unchanged).

**Design (decided before running).** Sections 8–21, based on 200 samples, remain the main analysis. This section checks (i) whether 1,000 samples change the 90% results, and (ii) evaluates 99% intervals, where tail shape matters. DS³M: fixed C5 and yearly refits, seeds 1–5, both levels computed from the same 1,000 draws per day. Baselines: 90% files unchanged (deterministic); 99% fixed and yearly-refit versions. Raw forecasts only (no ACI). Interval score with $\alpha = 0.10$ (penalty factor 20) and $\alpha = 0.01$ (factor 200); HLN-corrected Diebold–Mariano as before; Kupiec at the nominal miss rate (0.10 or 0.01).

### 90%: 200 vs 1,000 samples (DS³M, mean over seeds)

| Version | Period | Coverage 200 → 1,000 | IS 200 → 1,000 |
|---|---|---|---|
| Fixed | Overall | 0.877 → 0.884 | 4.571 → 4.516 |
| | 2019 | 0.901 → 0.901 | 3.183 → 3.170 |
| | 2020 | 0.856 → 0.864 | 7.394 → 7.279 |
| | COVID crash | 0.804 → 0.804 | 17.225 → 16.829 |
| | 2021 | 0.890 → 0.897 | 3.347 → 3.302 |
| | 2022 | 0.859 → 0.874 | 6.696 → 6.594 |
| | 2023–2024 | 0.877 → 0.883 | 3.398 → 3.370 |
| Refit | Overall | 0.888 → 0.894 | 4.537 → 4.503 |
| | 2019 | 0.907 → 0.911 | 3.191 → 3.174 |
| | 2020 | 0.851 → 0.855 | 7.287 → 7.200 |
| | COVID crash | 0.808 → 0.816 | 16.753 → 16.373 |
| | 2021 | 0.893 → 0.896 | 3.290 → 3.259 |
| | 2022 | 0.885 → 0.899 | 6.635 → 6.629 |
| | 2023–2024 | 0.895 → 0.902 | 3.403 → 3.372 |

**200 samples handicap DS³M systematically.** Every change goes the same way (coverage up, score down) and exceeds the Monte Carlo yardstick of Section 16, which measured the *variance* between two 200-sample runs, not this *bias*. Reason: noise in the estimated interval endpoints raises the expected interval score (the score is convex in the endpoints) and lowers expected coverage (an endpoint jittered inward loses more probability than one jittered outward gains, because the density falls towards the tails). The main analysis is therefore slightly conservative for DS³M; the classical baselines, with analytic intervals, have no such noise.

### 90%: DS³M (1,000 samples) vs baselines — changes in verdict relative to Sections 17–18

Seed counts significantly better / worse (HLN DM, 5%); full table in `final_analysis.txt`.

| Comparison | Period | 200 samples | 1,000 samples |
|---|---|---|---|
| Fixed vs GARCH-N / GARCH-t | Overall | 2/0, 2/0 | **5/0, 5/0** |
| | COVID crash | 1/0, 2/0 | 2/0, 3/0 |
| Fixed vs GJR-N | Overall (DS³M lower in) | 0/0 (2/5) | 0/0 (4/5) |
| | COVID crash | 0/0 | 1/0 |
| | 2022 | 0/2 | 0/2 |
| Fixed vs GJR-t | Overall (DS³M lower in) | 0/0 (3/5) | 0/0 (5/5) |
| Refit vs GARCH-N / GARCH-t | Overall | 2/0, 3/0 | 3/0, 4/0 |
| Refit vs GJR-N | Overall | 0/0 | 0/0 |
| | 2021 | 2/0 | 3/0 |
| Refit vs GJR-t | Overall | 0/0 | **2/0** |
| | 2021 | 2/0 | 3/0 |
| All, 2019 | vs GJR | 3–5/0 | 5/0 |

- No verdict reverses. Against GARCH the advantage becomes clearer (fixed: significant overall in all five seeds).
- Against GJR-N the overall result stays a tie (no significant seed in any setting); DS³M's mean score is now lower in 4/5 seeds. Against refit GJR-t, DS³M is significantly better overall in 2 of 5 seeds.
- 2022 remains the period where GJR-N is better (2 seeds significant, fixed).
- **The main conclusion holds, slightly strengthened:** DS³M matches GJR-GARCH at the 90% level and is at most marginally better overall.

### 99%: coverage and Kupiec (expected miss rate 0.01; 1,510 days, so ≈ 15 expected misses)

| Version | Model | Miss rate | Kupiec p | Crash misses (p) | 2022 misses (p) |
|---|---|---|---|---|---|
| Fixed | DS³M s1–s5 | 0.032, 0.029, 0.025, 0.025, 0.019 (mean 0.026) | 0.000–0.003 (5/5 reject) | 5, 5, 3, 5, 2 | 6, 7, 6, 5, 3 |
| | GARCH-N | 0.016 | 0.034 | 4 (0.002) | 3 (0.763) |
| | GARCH-t | 0.011 | 0.630 | 3 (0.015) | 3 (0.763) |
| | GJR-N | 0.019 | 0.003 | 2 (0.107) | 6 (0.060) |
| | GJR-t | 0.013 | 0.227 | 2 (0.107) | 3 (0.763) |
| Refit | DS³M s1–s5 | 0.024, 0.025, 0.017, 0.019, 0.012 (mean 0.019) | 0.000, 0.000, 0.011, 0.003, 0.467 (4/5 reject) | 4, 3, 2, 4, 1 | 3, 3, 6, 4, 3 |
| | GARCH-N | 0.017 | 0.019 | 3 (0.015) | 3 (0.763) |
| | GARCH-t | 0.010 | 0.979 | 1 (0.532) | 3 (0.763) |
| | GJR-N | 0.021 | 0.000 | 2 (0.107) | 6 (0.060) |
| | GJR-t | 0.012 | 0.467 | 1 (0.532) | 3 (0.763) |

### 99%: interval score ($\alpha = 0.01$, ×100), DS³M mean over seeds

| Version | Period | GARCH-N | GARCH-t | GJR-N | GJR-t | DS³M | DS³M sig. better / worse (vs N, t, GJR-N, GJR-t) |
|---|---|---|---|---|---|---|---|
| Fixed | Overall | 8.161 | 8.029 | 8.069 | 8.044 | 8.339 | 0/1, 0/0, 0/1, 0/1 |
| | 2019 | 6.149 | 6.177 | 5.940 | 5.904 | 5.576 | 0/0, 1/0, 0/0, 2/0 |
| | COVID crash | 34.879 | 29.146 | 29.211 | 27.127 | 30.159 | 0/0, 1/0, 0/0, 1/0 |
| | 2022 | 10.184 | 10.155 | 10.452 | 10.228 | 11.060 | 0/1, 0/0, 0/0, 0/0 |
| | 2023–2024 | 5.383 | 5.678 | 5.205 | 5.417 | 5.681 | 0/0, 0/0, 0/2, 0/0 |
| Refit | Overall | 8.124 | 8.061 | 8.138 | 8.113 | 8.089 | 0/0, 0/0, 0/0, 1/0 |
| | 2019 | 6.137 | 6.206 | 5.924 | 5.868 | 5.655 | 0/0, 0/0, 0/0, 1/0 |
| | COVID crash | 32.062 | 27.147 | 28.460 | 26.417 | 27.074 | 1/0, 1/0, 0/0, 1/0 |
| | 2021 | 6.232 | 6.290 | 6.103 | 6.339 | 5.374 | 1/0, 3/0, 0/0, 4/0 |
| | 2022 | 10.246 | 10.223 | 10.534 | 10.163 | 11.020 | 0/1, 0/0, 0/0, 0/0 |

(Where DS³M is "significantly better" despite a higher mean, the mean is driven by other seeds; see the full table.)

**Findings at 99%**
- **Tail shape now matters, as predicted in Section 6.** Student-t baselines are calibrated (GARCH-t and GJR-t pass Kupiec, fixed and refit); Gaussian baselines are not (GARCH-N and GJR-N reject). In the crash the gap is large: GARCH-N 34.9 vs GARCH-t 29.1.
- **DS³M's tails are too thin.** Fixed DS³M misses 2.6% of days on average (2.6 times nominal) and rejects Kupiec in all five seeds; refitting lowers this to 1.9% (4 of 5 seeds reject). DS³M behaves like a Gaussian model in the tails, despite its mixture structure.
- **Interval score:** fixed DS³M is worst overall (8.34 vs 8.03–8.16; significantly worse in one seed against three baselines); refit DS³M ties (8.09 vs 8.06–8.14). DS³M remains better in calm years (2019, 2021), and worse in 2022 and, against the t-models, in the crash.
- **Consistent with Section 19:** DS³M's advantage is sharpness in the body of the distribution; its cost is tail misses. At 90% the two roughly balance against GJR; at 99%, where the miss penalty is 200 instead of 20, the tails dominate and the t-models win on calibration.
- **Monte Carlo caveat:** the 0.5% and 99.5% quantiles rest on about 5 of the 1,000 draws, so the endpoint-noise bias found at 90% is larger here and again works against DS³M. Its size at 90% (≈ +0.007 coverage from 200 to 1,000 samples) suggests the true miss rate may be a few tenths of a percent lower; with ≈ 39 misses observed against 15 expected (fixed), the Kupiec rejections would not change.

**Overall conclusion of the evaluation.** At 90%, DS³M matches GJR-GARCH and beats symmetric GARCH; at 99%, DS³M's tails are too thin and the Student-t classical models are the only well-calibrated ones. DS³M's uncertainty is informative in the body of the distribution, not in the extreme tails.

---

## Status of open questions (final)

**Answered**
- Ablation and selected configuration: C5 (Sections 10–12).
- ACI vs split conformal: split conformal worsens coverage under non-exchangeability; ACI repairs it (Sections 13, 17).
- Fixed model vs walk-forward refits (committed experiment): Sections 16 and 18.
- Leverage-aware baseline (GJR-GARCH): Section 17.
- Why DS³M loses in 2022: larger misses on falls (fixed), excess width (refit) — Section 19.
- Asymmetric response of DS³M (news impact): Section 20.
- Regime usage: posterior equals the prior, strict regime collapse in 5 of 5 seeds — Section 21.
- Sensitivity to the number of Monte Carlo samples, and 99% intervals: Section 22.

**Not done — limitations and future work**
- **Regime collapse robustness:** longer training to convergence; the paper's $\Gamma$ parameterisation without the 0.5 floor; $K = 3$ and $K = 4$ (classical Markov-switching studies find 2–4 regimes for equity returns: Turner, Startz & Nelson 1989; Ang & Bekaert 2002; Guidolin & Timmermann 2005, 2007; Maheu, McCurdy & Song 2012), with $K$ chosen on validation predictive log-likelihood only.
- **Regime usage of the refit models:** expected to match the fixed models (their $\Gamma$ are close, Section 16), not verified.
- **AgACI** (Zaffran et al., 2022), to remove the dependence of ACI on $\gamma$; ACI at the 99% level.
- **Abrupt vs persistent episodes** (Sections 14, 17): only one crash and one bear market; other assets or longer histories needed.
- **More Monte Carlo samples for 99% tails** (Section 22): the 0.5% quantile from 1,000 draws is noisy, which works against DS³M; not expected to change the Kupiec rejections.
- **Why refitting hurts GJR in 2022:** described (Section 19); the $\beta$ counterfactual was not run, as it concerns a baseline only.
- **Narrow-interval hypothesis** (Section 11): whether emission noise learned under posterior $z_t$ is too small for prior-sampled $z_{T+1}$; weakened by the calibration-period over-coverage; not tested.
- **Toy seed 5:** dead-ReLU mechanism assumed by analogy with SPY (Section 9), not verified.

Learned $\Gamma$ is saved next to the model weights (`*_gamma.json`) for all runs from Section 9 onwards.
