# PIRL-4-BEL

**Physics-Informed Deep Reinforcement Learning for Life-Extending Fast Charging of Vehicle Lithium-Ion Batteries**

By [Xiankui Wu](https://scholar.google.com.hk/citations?hl=zh-CN&user=S4APvPAAAAAJ). If you use this code, please cite the manuscript (below) and the related work it builds on.

```bibtex
@article{wu2026pirl,
  title   = {Physics-Informed Deep Reinforcement Learning for Life-Extending Fast Charging
             of Vehicle Lithium-Ion Batteries},
  author  = {Wu, Xiankui and ...},
  journal = {IEEE Transactions on Industrial Electronics},
  year    = {2026},
  note    = {Manuscript; volume/pages to be completed on acceptance}
}
```

Related: P. Li, X. Wu, R. Grosu, J. Hou, M. Ilolov, S. Xiang, "Applying Neural Network to Health Estimation and Lifetime Prediction of Lithium-ion Batteries," *IEEE Trans. Transportation Electrification*, 2024. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10672538)

---

## 1. What this repository is

One executable notebook (`Physics-Informed Deep Reinforcement Learning ... .ipynb`) is the single source of
**every number, table and figure** in the paper. It runs the whole chain end to end:

> 20 in-service vehicles → charge-session segmentation → capacity labels → 3rd-order RC + thermal + ageing
> identification → deadline-constrained MDP → DDPG → paired evaluation on 256 held-out packs → camera-ready artwork.

Nothing is imported from a pre-trained dump: the digital twin, the baselines, the policies and the figures are
all produced by the notebook itself.

### Key results (45 min budget, 256 held-out packs, paired)

| Quantity | Value |
|---|---|
| Capacity loss per charge, PI-DDPG | **26.46 mAh** |
| Time-matched CC–CV | 32.12 mAh → **−17.6 %** (95 % CI [5.23, 6.11] mAh) |
| 1C CC–CV | 41.92 mAh → **−36.9 %** |
| Best competing protocol that completes the budget | −4.6 % |
| Distance to the empirical ceiling of its own action family | **+2.4 %** (documented, not hidden) |
| Completion rate | 100 % (99.6 % at 30 min) |
| Inference cost | 3.97 µs / decision / pack, single CPU core |

The 2.4 % gap is deliberate content, not a defect to be tuned away: the optimum of the problem lies on the
deadline constraint, the empirical ceiling is a constant-margin rule, and a per-pack oracle recovers only
0.008 % of it. See §VII of the manuscript.

---

## 2. Repository layout

```
PRL-4BEL/
├── Physics-Informed Deep Reinforcement Learning ... .ipynb   # the paper, executable
├── README.md
├── figstyle.py                 # design system (palette, panel tags, save() -> PNG + PDF)
├── figs_fleet_twin.py          # Fig. 1  fleet fade, one ageing clock, twin fidelity (6 panels)
├── figs_ageing.py              # Fig. 2  ageing law: surface, isotherms, fleet position
├── figs_policy.py              # Fig. 3  one charge at every SOH, 8 panels
├── figs_stats.py               # Fig. 4  per-pack comparison, 8 panels
├── figs_ceiling.py             # Fig. 5  ceiling / tilt / oracle margin
├── figs_si.py                  # Figs. S1, S2, S3  (model order, ablations, robustness)
├── SI_Experiments.ipynb        # Figs. S4-S7 + Tables S-I, S-III
│                               #   fleet audit, thermal identifiability, ageing LOO, seeds
├── tools/
│   └── sync_fig_cells.py       # regenerates the Fig. 1 and Fig. 5 notebook cells from their scripts,
│                               #   patches the rest of §21, then proves every PNG is byte-identical
├── cache/                      # caches the figure scripts read (no vehicles.pkl: §2 rebuilds it)
├── results/
│   ├── *.csv, *.json           # every table and the headline numbers
│   ├── figures_v2/             # Figs. 1-5 and S1-S3: 600 dpi PNG + vector PDF
│   └── figures_si/             # Figs. S4-S7: 600 dpi PNG + vector PDF
└── manuscript/
    ├── TIE_PIRL_FastCharging.tex/.pdf    # main text (5 figures, 10 tables)
    ├── TIE_PIRL_Supplementary.tex/.pdf   # SI (Tables S-I…S-VII, Figs. S1–S7)
    └── figures/                          # what \graphicspath points at
```

---

## 3. Requirements

Tested on Windows 10/11, CPU only, in a conda environment (`D:\anoconda\envs\Bat`). No GPU is used or needed.

| Package | Tested version | Role |
|---|---|---|
| Python | 3.9.21 | ≥ 3.9 (uses `dataclasses`, `np.trapz` compatibility shim) |
| numpy | 2.0.2 | vectorised pack simulator |
| pandas | 2.2.3 | session tables, CSVs |
| scipy | 1.13.1 | `least_squares` (ECM), `minimize` (profiles), `PchipInterpolator` (OCV) |
| torch | 2.5.1 | actor / critic, CPU only |
| matplotlib | 3.9.2 | all artwork: 600 dpi PNG + vector PDF |
| jupyter | any recent | to run the notebook |
| MiKTeX / TeX Live | IEEEtran class | optional, to rebuild the PDF |

Hardware actually used: 16-thread CPU, 16 GB RAM, no GPU. Disk: 1.1 GB of raw CSV plus ~450 MB of cache,
so allow 2 GB free. Memory is dominated by the parsed log cache while `cache/vehicles.pkl` is written.

### Install

```bash
conda create -n pirl python=3.9 -y
conda activate pirl
pip install numpy==2.0.2 pandas==2.2.3 scipy==1.13.1 matplotlib==3.9.2
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install jupyter
```

---

## 4. Data

The dataset is the complete charging log of **20 battery-electric logistics vehicles**, 23 Jul 2019 –
15 Nov 2021 (27.7 months), logged at a nominal 8–10 s period. It is **not** redistributed here; request it
from the operator (see the manuscript's data-availability statement).

Put one CSV per vehicle in a folder and point the notebook at it:

```
<your-data-dir>/
├── #1.csv
├── #2.csv
├── ...
└── #20.csv
```

Required columns (names are used verbatim, `§2` of the notebook):

| Column | Unit | Notes |
|---|---|---|
| `record_time` | `YYYYMMDDHHMMSS` | parsed as string, no timezone |
| `soc` | % | BMS-reported, 0–100 |
| `pack_voltage (V)` | V | pack terminal voltage (96 cells in series) |
| `charge_current (A)` | A | negative on charge |
| `max_temperature (℃)` | °C | pack maximum |
| `min_temperature (℃)` | °C | pack minimum |

Then tell **§1** where the logs are. `ROOT` is resolved from the folder the notebook is run in, so only the
data path has to be given — either by editing `DATA`, or from the environment without touching the notebook:

```bash
set PIRL_DATA=D:\path\to\logs        # Windows
export PIRL_DATA=/path/to/logs       # Linux / macOS
```

Everything downstream is cached in `cache/`. This pack ships the caches the figure scripts need
(`v2_*.npz`, `v2_actor_s0.pt`, `state_a.pkl`, `events_capacity.pkl`, …) but **not** `vehicles.pkl`, the
450 MB parsed log; §2 rebuilds it from the CSVs in about three minutes.

---

## 5. Quick start

```bash
# 1. open the paper
jupyter notebook "Physics-Informed Deep Reinforcement Learning for Life-Extending Fast Charging of Vehicle Lithium-Ion Batteries.ipynb"

# 2. or execute it headless (≈ 1 h cold, ≈ 10 min warm)
jupyter nbconvert --to notebook --execute --inplace \
  "Physics-Informed Deep Reinforcement Learning for Life-Extending Fast Charging of Vehicle Lithium-Ion Batteries.ipynb"

# 3. rebuild the PDF (twice, for cross-references)
cd manuscript && pdflatex TIE_PIRL_FastCharging.tex && pdflatex TIE_PIRL_FastCharging.tex
pdflatex TIE_PIRL_Supplementary.tex && pdflatex TIE_PIRL_Supplementary.tex
```

Cold/warm refers to `cache/`: the first run parses 1.1 GB of CSV (~3 min) and trains three seeds
(66 s for all three, early stopping included); afterwards every stage is seconds.

---

## 6. How the notebook is organised

Run top to bottom. Each stage either estimates a quantity from data or declares an assumption that is later
stress-tested; no stage reads a result from a previous paper.

| § | Stage | Produces |
|---|---|---|
| 1 | Environment, configuration, reproducibility | config hash, paths, `CFG` |
| 2 | Field-data import, session segmentation, audit | `table_data_audit.csv` |
| 3 | Ampere-hour integration, capacity calibration | `table_capacity_calibration.csv` |
| 4 | OCV–SOC, `R0`, `n`-order RC identification (separable block LS) | `cache/ecm.npz`, RMSE |
| 5 | Lumped thermal identification | `cache/thermal.npz` |
| 6 | Throughput-resolved ageing law | `cache/ageing.npz`, LOO error |
| 7 | MDP + vectorised battery simulator (`Fleet`) | `10^5` steps/s |
| 8 | Baselines (CC–CV, MSCC, boost, CP–CV, greedy) | `rollout()` |
| 9 | Actor–critic (DDPG) on the one-sided residual coordinate | `Actor`, `Critic`, `DDPG` |
| 10 | Training protocol, seed selection, recovery test | `AGENTS`, `HIST`, `table_selection.csv` |
| 11 | Main comparison, margin scan | `table_main_comparison.csv`, `table_headroom.csv` |
| 12 | Generalisation, ablation, sensitivity | `table_ood/uncertainty/sensitivity/...csv` |
| 14 | Statistical resolution | `table_statistics.csv` |
| 15 | Are the baselines straw men? | `table_tuning.csv` |
| 16 | Robustness of the conclusion | `table_envelope/drift/...csv` |
| 17 | Where the safety envelope binds | `table_physics_ablation.csv` |
| 18 | The evidence, on one page | `headline.json` (partial) |
| 20 | What the physics is actually buying (vanilla ablation) | `table_ablation.csv` |
| 21 | Camera-ready figure system | `results/figures_v2/*.png` and `*.pdf`, `manifest.json` |
| 22 | Artefact export | `headline.json`, full file listing |

---

## 7. Configuration

All knobs live in one `@dataclass` in **§1**. Change it there; do not edit constants deeper in the notebook.
The hash printed at the end of §1 (`Config hash : xxxxxxxx`) is your experiment ID.

```python
@dataclass
class CFG:
    # --- data ---------------------------------------------------------------
    n_cell: int = 96            # series cells of the pack (314–386 V)
    dt_nom: float = 8.0         # nominal logging period [s]
    gap_split: float = 600.0    # rest gap that separates two sessions [s]
    dur_min: float = 600.0      # session duration bounds [s]
    dur_max: float = 14400.0
    dsoc_min: float = 15.0      # usable SOC span of a session [%]
    cap_dsoc_min: float = 30.0  # stricter span required for a capacity label [%]
    i_abs_max: float = 150.0    # reject current spikes [A]
    # --- ECM ----------------------------------------------------------------
    n_rc: int = 3               # RC branches (order study: Table S-I, Fig. S1)
    tau_grid: tuple = ((10, 20, 40, 80), (150, 300, 600, 1200), (1800, 3600, 5400, 7200))
    ocv_knots: int = 13
    # --- ageing -------------------------------------------------------------
    t_ref: float = 298.15       # 25 °C reference
    # --- RL -----------------------------------------------------------------
    dt_ctrl: float = 20.0       # control period [s]
    soc0: float = 0.20          # initial SOC (drawn 0.15–0.30 at reset)
    soc_tgt: float = 0.80
    v_max: float = 4.15         # upper cut-off per cell [V]
    t_max: float = 55.0         # safety temperature [°C] (fleet maximum = 49)
    i_max_c: float = 2.5        # C-rate ceiling
    # --- training -----------------------------------------------------------
    seeds: tuple = (0, 1, 2)
    n_env: int = 64             # parallel training packs
    steps_per_iter: int = 64
    n_iter: int = 220
    batch: int = 160
    n_upd: int = 2              # gradient updates per step
    gamma: float = 1.0          # undiscounted on purpose
    lr: float = 3e-4
    warmup: int = 30
```

Module-level constants that are *model*, not settings (they are stated in the paper and should not be tuned
silently): `IPL0/PPL/EPPL/KAPPA/KPL` (plating branch), `SHAPE = 2.0` (progress shaping), `ACTION_SCALE = 1.2`
(log-range of the residual), `W_DMG = 10`, `MISS_PEN = 10`.

| Constant | Value | Meaning |
|---|---|---|
| `W_DMG` | 10 | weight on capacity loss (in units of `Q_ref`) |
| `MISS_PEN` | 10 | terminal penalty per unit of missing SOC |
| `SHAPE` | 2.0 | potential-based shaping `Φ = c·s` (telescopes; no effect on the optimum) |
| `ACTION_SCALE` | 1.2 | `λ` in `I = a_need·exp(λ tanh κ)·Ī`, `κ ∈ [0, 2]` |
| `KAPPA` | 4.0 | plating-branch sharpness; `κ = 0` in the ablation means "plating removed" |

---

## 8. The model at a glance

**State** — 11 dimensions (`Fleet.OBS`), all normalised:

```text
x = [ s, 20u₁, 20u₂, 20u₃, (T−25)/10, 1−t/τ, τ/3600, q/Q₀, I/1C, (τ−t)/3600, a_need ]
```

`a_need = (s̄−s)·q·3600 / ((τ−t)·Ī)` is the normalised current that meets the deadline exactly. It is an
*input*, not an action: the policy and the rule-based baselines see the same information.

**Action** — one scalar residual `κ ∈ [0, 2]`, decoded as
`I = clip(a_need · exp(1.2·tanh κ), 0, 1) · Ī(s, u, T)`.
`κ = 0` is exactly the deadline-tracking rule; `κ ≥ 0` is the arithmetic lower bound of the feasible set.

**Envelope** — `Ī = min{(V_max − OCV − Σuᵢ)/R₀, 2.5C·q, ½(1+(55−T)/2)·2.5C·q}`; applied as a shield after
decoding, and the shield can be removed (`Fleet(..., shield=False)`) for ablation.

**Reward** — `r = −W_DMG·ΔQ_loss/Q_ref − 5·max(0, V−V_max)² − 0.02·max(0, T−T_max)² + SHAPE·Δmin(s, s̄)`,
plus a terminal `−MISS_PEN·max(s̄−s(τ), 0)` on timeout. Undiscounted (`γ = 1`).

**Networks** — three-layer MLPs, 32 hidden units, ReLU: actor 2562 parameters (11→32→32→1), critic 1505.
Polyak target with `τ = 0.005`. Exploration: Gaussian noise on `κ`, `σ = 0.35`.

**Training** — 3 seeds × 64 packs × 220 iterations × 64 steps, batch 160, 2 updates/step, actor lr `1e-4`,
critic lr `5e-4`, replay `3×10⁵`, checkpoint by validation score (`seed 99`, 64 packs, `patience = 6`),
initialisation at `κ = +0.8` with the prior excluded so that the reported agent is demonstrably learned.

**Evaluation** — one held-out fleet of 256 packs at `seed 2024`, identical packs for every protocol
(paired), percentile bootstrap (`10⁴`) + exact sign test. Minimum detectable difference 0.61 mAh.

---

## 9. Calling the components from Python

The code lives in notebook cells, so the simplest route is to execute the notebook once and then work in the
same kernel. If you want a script, extract the cells you need (`§1–§8` for simulation, `§9–§10` for learning).

### 9.1 Simulate a protocol

```python
import numpy as np

# §8 entry point: ctrl(env) -> fraction of the admissible current, shape (B,)
df = rollout(greedy_ctrl(1.12), tau_min=45, B=256, seed=2024)

print(df.damage_mAh.mean())      # ~25.8 mAh on the 256-pack reporting fleet
print(100 * df.reached.mean())   # completion [%]
print(df.peakT.mean(), df.peakV.max())
```

Available controllers: `cc_ctrl(1.0)`, `mscc_ctrl([(0.5, 1.2), (0.65, 0.9), (0.8, 0.6)])`,
`boost_ctrl(2.0, 0.7, 0.5)`, `cp_ctrl(55)`, `greedy_ctrl(1.12)`, `cc_once_ctrl(1.0)`,
`taper_ctrl(...)`, and `rl_ctrl(agent)` for a learned one.

### 9.2 Step the simulator yourself

```python
rng = np.random.default_rng(0)
env = Fleet(B=8, rng=rng, shield=True, tau_choices=(45,))   # 8 packs, single 45 min budget

obs = env.obs()                       # (8, 11)
obs, rew, done, info = env.step(np.full(8, 0.8))   # 80 % of the envelope
info.keys()                           # V, I, dQ, reached, timeout, miss
```

`Fleet` resets episodes automatically through `done`; call `env.reset(idx)` for a fresh draw.
`env.admissible()` returns `Ī`, `env.need_fraction()` returns `a_need`, `env.q` is the accumulated loss in Ah.

### 9.3 Load the reported actor

```python
import torch

agent = DDPGOneSided(Fleet.OBS)                       # same class as training
agent.pi.load_state_dict(torch.load('cache/v2_actor_s0.pt', map_location='cpu'))
agent.pi.eval()

df = rollout(rl_ctrl(agent), tau_min=45, B=256, seed=2024)   # 26.46 mAh, 100 % completion
```

`agent.act(obs)` returns the decoded action (fraction of `Ī`), not the raw `κ`.

### 9.4 Retrain

```python
agent, hist = train(seed=0, n_iter=220, reward_mode='physics')

hist['val'], hist['best_it'], hist['best_val']   # validation trace and the selected checkpoint
```

`reward_mode` accepts `'physics'` (reported), `'no_plating'`, `'no_soc'`, `'time'`.
`policy_cls=DDPGAbs` trains the vanilla absolute-action baseline of §20; `env_kw=dict(shield=False)` removes
the envelope; `init_bias=0.8, allow_prior=False` reproduces the recovery experiment.

### 9.5 Ageing rate

```python
damage_rate(I, s, T)                    # mAh per Ah, calibrated law (Eq. 4)
damage_rate(I, s, T, kappa=0)           # plating branch removed
damage_rate(I, s, T, gamma=0.0)         # high-SOC stress removed
cc_cv_damage(1.0)                       # reference: 1C CC–CV 20→80 %, normaliser of the reward
```

---

## 10. Figures

`figstyle.py` is the single design system: 7.16 in double-column width, one palette, panel tags inside
the axes, no grid, no in-plot titles. `fs.save()` writes every figure twice — a 600 dpi PNG, which is what
the notebook-versus-script byte check compares and what goes into slides, and a vector PDF, which is what
the manuscript includes. Both `.tex` files name the artwork without an extension and declare
`\DeclareGraphicsExtensions{.pdf,.png,.jpg}`, so the vector copy wins; the declaration is not optional,
because MiKTeX would otherwise pick the PNG sitting next to it. The PDF is also what keeps 7 pt labels
crisp at print resolution.

```bash
python figs_fleet_twin.py   # Fig. 1   fig01_fleet_twin.png   (needs cache/v2_fit.npz)
python figs_ageing.py       # Fig. 2   fig07_ageing.png       (needs cache/ageing.npz)
python figs_policy.py       # Fig. 3   fig10_policy.png       (needs cache/v2_traj.npz, scipy)
python figs_stats.py        # Fig. 4   fig13_statistics.png   (needs cache/v2_traj.npz)
python figs_ceiling.py      # Fig. 5   fig16_ceiling.png      (needs cache/v2_margin.npz)
python figs_si.py           # Figs. S1-S3  figS1_order / figS2_ablation / figS3_robustness
```

The `cache/v2_*.npz` files those scripts read are produced by **§21** of the notebook, which is the canonical
path and draws every figure in one pass:

| § | Produces |
|---|---|
| 21.1 | design system; `figsave()` writes a 600 dpi PNG and a matching PDF |
| 21.2 | `cache/v2_traj.npz` — 5 protocols × 256 packs, per-step trajectories (set `REBUILD_TRAJ = True` to re-simulate; needs §8 and §20) |
| 21.3 | Fig. 1 `fig01_fleet_twin.png`; `cache/v2_fit.npz` — ECM refit on 60 held-out sessions, recomputed automatically if absent |
| 21.4 | nothing — the circuit sketch that opens the twin half of Fig. 1 is drawn by hand |
| 21.5 | Fig. 2 `fig07_ageing.png` — the ageing-rate surface and the fleet inside it |
| 21.6 | Fig. 3 `fig10_policy.png` — one charge at every state of health |
| 21.7 | Fig. 4 `fig13_statistics.png` — per-pack comparison, forest, budgets, fairness |
| 21.8 | Fig. 5 `fig16_ceiling.png`; `cache/v2_margin.npz` — margin ladder of the greedy rule, one rollout per margin |
| 21.9 | the remaining panels of the figure set, drawn from the same design system |
| 21.10 | `results/figures_v2/manifest.json` |

`results/figures_v2/manifest.json` records, for each file, the panel tag, the width, the vector copy's size
and the claim it carries.

| Figure | Claim |
|---|---|
| Fig. 1 `fig01_fleet_twin` | fleet fade against throughput; throughput and calendar age are one clock; fade-rate dispersion; twin fidelity (one session, parity, per-vehicle V-RMSE) |
| Fig. 2 `fig07_ageing` | ageing-rate surface and the fleet inside it |
| Fig. 3 `fig10_policy` | one charge at every state of health: command, margin, deadline, loss rate, damage, SOH dependence, life projection |
| Fig. 4 `fig13_statistics` | per-pack loss against three references (colour = charge delivered), their ECDFs, the nine-protocol ranking, the budget sweep, the fairness plane, and the slack that sizes the gain |
| Fig. 5 `fig16_ceiling` | the ceiling: tilt (run twice, each normalised to its own zero-tilt loss), margin with its 1.10–1.12 plateau, per-pack regret |

---

## 11. Outputs

| File | Content |
|---|---|
| `results/headline.json` | every headline number, nested by data / ecm / thermal / ageing / rl |
| `results/table_main_comparison.csv` | 7 protocols × 4 budgets × 3 seeds, 256 packs |
| `results/table_statistics.csv` | paired gain, CI, win rate, sign-test p |
| `results/table_headroom.csv` | load-tilt scan (the zero-headroom result) |
| `results/table_tuning.csv` | tuned-rule family: the margin that plateaus at 1.10–1.12 |
| `results/table_model_order.json` | `n = 1…4` comparison, AIC/BIC |
| `results/table_ablation.csv` | reward ablation (unrestricted action space) |
| `results/table_envelope.csv`, `table_ood.csv`, `table_uncertainty.csv`, `table_sensitivity.csv` | ablations and robustness |
| `results/table_generalisation.csv` | ambient / SOH / hot-start without retraining |
| `results/figures_v2/*.png`, `*.pdf` | camera-ready artwork, raster and vector, + `manifest.json` |

`§22` prints the complete list after every run, so a missing artefact is visible immediately.

---

## 12. Reproducibility notes

* **Seeds.** `torch.manual_seed(0)`, `np.random.seed(0)` in §1; training seeds `{0, 1, 2}` differ only in
  initialisation and exploration noise and agree to `1e-3` mAh. Evaluation fleet is seed 2024; validation
  fleet is seed 99 and is never reported.
* **Weights.** The notebook keeps no checkpoints; the reported actor (seed 0) is persisted to
  `cache/v2_actor_s0.pt` so that the behaviour figure and external users can load it without retraining.
  To regenerate it from scratch: run §20, then `torch.save(AGENTS[0].pi.state_dict(), 'cache/v2_actor_s0.pt')`.
* **Cache.** `cache/vehicles.pkl` (450 MB) holds the parsed logs and is **not** part of this pack — the
  first run of §2 rebuilds it from the CSVs in under three minutes. Delete it again to re-parse; delete
  `cache/ecm.npz|thermal.npz|ageing.npz` to re-identify; delete `cache/v2_*.npz|pt` to re-train and
  re-simulate the figures.
* **Config hash.** Printed in §1; quote it when reporting a run.
* **Determinism.** Everything is CPU and single-threaded per process (`torch.set_num_threads(cpu−1)`), so a
  rerun on the same machine reproduces the numbers; the only sampling is the fleet draw.

---

## 13. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `FileNotFoundError: ...\data\VB\#1.csv` | edit `DATA` in §1 |
| Data import takes ~3 min every run | `cache/vehicles.pkl` is missing or was deleted |
| `AttributeError: module 'numpy' has no attribute 'trapz'` | numpy ≥ 2.0; the notebook already shims this, keep the shim |
| Training stalls at `κ = 0` and completion looks fine | expected on the one-sided boundary; see Supplementary S-III |
| A figure script fails on `AGENTS` | run notebook §20 (training) then §21, which caches the trajectories and the actor |
| Very slow training | check `torch.get_num_threads()`; on Windows, more than physical cores hurts |
| `pdflatex` cannot find `fig01_fleet_twin.png` | copy `results/figures_v2/*.png` **and** `*.pdf` into `manuscript/figures/` |
| The PDF still embeds the raster | `\DeclareGraphicsExtensions{.pdf,.png,.jpg}` must be declared after `graphicx`; MiKTeX prefers the PNG otherwise |
| PDF not overwriting | the file is open in a viewer; close it or compile into `build/` |

---

## 14. License and contact

Code: research use. The vehicle logs remain the property of the fleet operator and are not covered by any
code licence. Questions and issues: open an issue in this repository or contact the corresponding author of
the manuscript.
