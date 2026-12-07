# PIRL-4BEL

**Physics-informed Differentiable Policy Gradient for Life-Extending Fast Charging of Vehicle Lithium-Ion Batteries**

By [Xiankui Wu](https://scholar.google.com.hk/citations?hl=zh-CN&user=S4APvPAAAAAJ), if you use this code, please cite our paper:

```bibtex
@article{wu2025ldnet,
  title={LDNet-RUL: lightweight deformable neural network for remaining useful life prognostics of lithium-ion batteries},
  author={Wu, Xiankui and Li, Penghua and Deng, Zhongwei and Liu, Zhitao and Kurboniyon, Mekhrdod S and Xiang, Sheng and Yin, Gang},
  journal={IEEE Transactions on Power Electronics},
  volume={40},
  number={9},
  pages={13514--13528},
  year={2025},
  publisher={IEEE}
}
```

```bibtex
@article{li2024applying,
  title={Applying neural network to health estimation and lifetime prediction of lithium-ion batteries},
  author={Li, Penghua and Wu, Xiankui and Grosu, Radu and Hou, Jie and Ilolov, Mamadsho and Xiang, Sheng},
  journal={IEEE Transactions on Transportation Electrification},
  volume={11},
  number={1},
  pages={4224--4248},
  year={2024},
  publisher={IEEE}
}
```

---

## 1. Overview

This repository provides a fully reproducible, end-to-end physics-informed policy optimization and multi-fidelity verification pipeline for deadline-constrained fast charging of electric-vehicle (EV) lithium-ion battery packs:

1. **Stage I — Leak-Free Vehicle-Disjoint Electro-Thermal-Electrochemical Digital Twin (`pirl_twin_and_sim.py`)**:
   - Processes 29,555 charging sessions (27,128 capacity-labelled sessions) from 20 in-service logistics EVs monitored over 27.7 months.
   - Enforces a strict **vehicle-disjoint split**: Vehicles `#1–#14` for parameter identification, Vehicles `#15–#16` for model-order and hyperparameter selection, and completely unseen Vehicles `#17–#20` for held-out evaluation.
   - Integrates a 3rd-order equivalent-circuit model (ECM), transient RC polarization heat generation with active liquid-cooling battery thermal management system (BTMS) dynamics, Subramanian solid-phase diffusion, Butler–Volmer graphite anode overpotential $\phi_a$, and passivating SEI + calendar + cathodic lithium-plating kinetics.

2. **Stage II — Physics-Informed Differentiable Policy Optimization (`PI-DPG`, `pirl_control_and_validation.py`)**:
   - Parameterizes coordinated two-sided charging-current and active-BTMS cooling residuals around a deadline-tracking prior via a lightweight 2,242-parameter neural actor (`ResidualActor`).
   - Enforces a closed-form discrete-time **Reachability–Safety Control Barrier** $[I_b(x_k), \min(\bar{I}(x_k), I_{g,k})]$ guaranteeing cell voltage $V \le 4.15\ \mathrm{V}$, pack temperature $T \le 55\ ^\circ\mathrm{C}$, graphite anode potential $\phi_a \ge +5\ \mathrm{mV}$ vs. $\mathrm{Li/Li^+}$, and deadline completion.
   - Propagates exact multi-step electro-thermal-electrochemical sensitivities through the differentiable physics rollout, overcoming the Bellman variance and boundary collapse of model-free one-sided DDPG.

3. **Stage III — Multi-Fidelity Verification (`run_full_pipeline.py`)**:
   - Paired 256-pack evaluation (`seed = 2024`, 4,000 bootstrap resamples + exact two-sided sign test) across 30, 45, 60, and 90 min charging budgets against conventional protocols (`CC-CV`, `CP-CV`, `Boost`, `MSCC`, `CC-CV time-matched`, `CC per-charge`), tuned analytical baselines (`Tuned deadline rule`, `Analytical SOC-taper`), model-free RL (`One-sided DDPG`, `Model-free PPO`), and `Online Receding-Horizon NMPC`.
   - **Independent 54-State Spatial Finite-Volume SPMeT PDE Cross-Validation** (18-shell solid spherical diffusion in anode/cathode + 16-node electrolyte diffusion + 2-node core-surface thermal PDE).
   - **Closed-Loop Noisy EKF BMS Observer-in-the-Loop** (`3 mV` voltage noise, `0.5 A` current noise, `0.5 K` thermal noise, $\pm 3\%$ initial SOC error, 12-bit current DAC quantization) and single-core CPU latency benchmarking (`torch.set_num_threads(1)`).

---

## 2. Repository Structure

```text
PRL-4BEL1/
├── PIRL-4BEL.ipynb                                           # Main interactive Jupyter Notebook
├── Plot_All_Figures.ipynb                                    # Cell-by-cell interactive plotting notebook (Fig. 1-6 & S1-S7)
├── SI_Experiments.ipynb                                      # Supplementary diagnostics notebook
├── pirl_twin_and_sim.py                                      # Stage I: Leak-free twin identification
├── pirl_control_and_validation.py                            # Stage II-III: PI-DPG, baselines, SPMeT & EKF
├── run_full_pipeline.py                                      # End-to-end master experiment runner
├── figs_arch.py                                              # Renders Fig. 1 Stage I-III architecture schematic
├── generate_all_figures.py                                   # Generates all 12 vector PDF + 600-dpi PNG data figures
├── figstyle.py                                               # Publication figure styling system
├── cache/                                                    # Identified twin parameters, actor weights & trajectories
└── results/
    ├── headline.json                                         
    ├── table_*.csv, table_model_order.json                   
    ├── figures_v2/                                           
    └── figures_si/                                           
```

---

## 3. Quick Start

### Interactive Inspection (Recommended)
Open `PIRL-4BEL.ipynb` in Jupyter Notebook / JupyterLab. Pre-computed caches (`cache/*.npz`, `cache/v2_actor_s0.pt`) and result tables (`results/*.csv`) are included so you can verify policy rollouts and figures immediately without raw fleet CSVs.

### Full Re-Execution from Raw Telemetry
Point `PIRL_DATA` to the directory containing `#1.csv ... #20.csv` and run:
```bash
python run_full_pipeline.py
python generate_all_figures.py
```

### Requirements
- Python >= 3.9, NumPy >= 2.0, Pandas >= 2.2, SciPy >= 1.13, PyTorch >= 2.5 (CPU), Matplotlib >= 3.9.
- All timing and training benchmarks use deterministic single-thread CPU execution (`torch.set_num_threads(1)`).

## 4. Acknowledgements

We sincerely thank our co-author **Zhongwei Deng** for providing the fleet telemetry data that made this study possible.

The charging-session data used in this work originate from the following publication:

```bibtex
@article{deng2023prognostics,
  title={Prognostics of battery capacity based on charging data and data-driven methods for on-road vehicles},
  author={Deng, Zhongwei and Xu, Le and Liu, Hongao and Hu, Xiaosong and Duan, Zhixuan and Xu, Yu},
  journal={Applied Energy},
  volume={339},
  pages={120954},
  year={2023},
  publisher={Elsevier}
}

