<div align="center">

# PIRL-4BEL

### Physics-Informed Differentiable Policy Gradient for Life-Extending Fast Charging of Vehicle Lithium-Ion Batteries

[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-blue.svg?style=plastic)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.5-ee4c2c.svg?style=plastic)](https://pytorch.org/)

</div>

PyTorch implementation of **Physics-Informed Differentiable Policy Gradient for Life-Extending Fast Charging of Vehicle Lithium-Ion Batteries**.

- **If you find this work useful, please star ⭐ the repo!**

---

## 1. Overview

This repository provides a fully reproducible, end-to-end physics-informed policy optimization and multi-fidelity verification pipeline for deadline-constrained fast charging of electric-vehicle (EV) lithium-ion battery packs:

1. **Stage I — Leak-Free Vehicle-Disjoint Electro-Thermal-Electrochemical Digital Twin (`pirl_twin_and_sim.py`)**
2. **Stage II — Physics-Informed Differentiable Policy Optimization (`PI-DPG`, `pirl_control_and_validation.py`)**
3. **Stage III — Multi-Fidelity Verification (`run_full_pipeline.py`)**

---

## 2. Repository Structure

```text
PIRL-4BEL/
├── PIRL-4BEL.ipynb                    # Main interactive Jupyter Notebook
├── Plot_All_Figures.ipynb             # Cell-by-cell interactive plotting notebook (Fig. 2-6 & S1-S7)
├── SI_Experiments.ipynb               # Supplementary diagnostics notebook
├── pirl_twin_and_sim.py               # Stage I: Leak-free twin identification
├── pirl_control_and_validation.py     # Stage II-III: PI-DPG, baselines, SPMeT & EKF
├── run_full_pipeline.py               # End-to-end master experiment runner
├── cache/                             # Identified twin parameters, actor weights & trajectories
└── results/
    ├── table_*.csv
    ├── figures_v2/
    └── figures_si/
```

---

## 3. Get Started

### Requirements
- Python >= 3.9, NumPy >= 2.0, Pandas >= 2.2, SciPy >= 1.13, PyTorch >= 2.5 (CPU), Matplotlib >= 3.9.
- All timing and training benchmarks use deterministic single-thread CPU execution (`torch.set_num_threads(1)`).

### Quick Run
```bash
python run_full_pipeline.py
```

For interactive execution and figure reproduction, run `PIRL-4BEL.ipynb` and `Plot_All_Figures.ipynb`.

---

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
```

---

## Star History

<a href="https://www.star-history.com/#xiankuiwu/PIRL-4BEL&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=xiankuiwu/PIRL-4BEL&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=xiankuiwu/PIRL-4BEL&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=xiankuiwu/PIRL-4BEL&type=Date" />
 </picture>
</a>
