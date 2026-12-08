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
   
2. **Stage II — Physics-Informed Differentiable Policy Optimization (`PI-DPG`, `pirl_control_and_validation.py`)**:
   
3. **Stage III — Multi-Fidelity Verification (`run_full_pipeline.py`)**:
  
---

## 2. Repository Structure

```text
PRL-4BEL1/
├── PIRL-4BEL.ipynb                                           # Main interactive Jupyter Notebook
├── Plot_All_Figures.ipynb                                    # Cell-by-cell interactive plotting notebook (Fig. 2-6 & S1-S7)
├── SI_Experiments.ipynb                                      # Supplementary diagnostics notebook
├── pirl_twin_and_sim.py                                      # Stage I: Leak-free twin identification
├── pirl_control_and_validation.py                            # Stage II-III: PI-DPG, baselines, SPMeT & EKF
├── run_full_pipeline.py                                      # End-to-end master experiment runner
├── cache/                                                    # Identified twin parameters, actor weights & trajectories
└── results/                                       
    ├── table_*.csv            
    ├── figures_v2/                                           
    └── figures_si/                                           
```

---


## Requirements
- Python >= 3.9, NumPy >= 2.0, Pandas >= 2.2, SciPy >= 1.13, PyTorch >= 2.5 (CPU), Matplotlib >= 3.9.
- All timing and training benchmarks use deterministic single-thread CPU execution (`torch.set_num_threads(1)`).

## 3. Acknowledgements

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

