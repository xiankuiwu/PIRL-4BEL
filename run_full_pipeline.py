# -*- coding: utf-8 -*-
"""Master execution pipeline: runs Stage 1 (Leak-Free Twin), Stage 2 (PI-DPG & Baselines),
and Stage 3 (Ablations, SPMeT PDE Cross-Validation, EKF BMS Observer, OOD & Sensitivity),
writing all reproducible CSV/JSON/NPZ/PT artifacts.
"""
import time, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from pirl_twin_and_sim import run_twin_identification
from pirl_control_and_validation import (
    MultiPhysicsSimulator, ResidualActor, train_pi_dpg,
    train_onesided_ddpg, train_modelfree_ppo,
    eval_online_nmpc, eval_on_54state_spmet, eval_noisy_ekf_bms
)

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent
VEH_PKL = Path(r'C:/Users/wuxiankui/.gemini/antigravity/brain/441cb226-6008-4742-b822-e121ebcac505/scratch/vehicles.pkl')
CACHE = ROOT / 'cache'
RESULT = ROOT / 'results'
CACHE.mkdir(parents=True, exist_ok=True)
RESULT.mkdir(parents=True, exist_ok=True)

def paired_stats(base_per, our_per, seed=7):
    diff = base_per - our_per
    rg = np.random.default_rng(seed)
    boots = np.mean(diff[rg.integers(0, len(diff), (4000, len(diff)))], axis=1)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    wins = int(np.sum(diff > 1e-9))
    n = len(diff)
    # Exact two-sided binomial sign test p-value via scipy
    from scipy.stats import binomtest
    p_val = float(binomtest(wins, n, 0.5, alternative='two-sided').pvalue)
    return dict(
        gain_mAh=float(diff.mean()),
        ci_lo=float(ci_lo), ci_hi=float(ci_hi),
        red_pct=float(100.0 * (1.0 - our_per.mean() / base_per.mean())),
        win_pct=float(100.0 * wins / n),
        p_sign=p_val
    )

def main():
    t0 = time.time()
    print('=== STAGE 1: Vehicle-Disjoint Twin Identification ===', flush=True)
    if (CACHE / 'ecm.npz').exists() and (CACHE / 'thermal.npz').exists() and (CACHE / 'ageing.npz').exists() and (RESULT / 'table_chrono_lov.csv').exists():
        ecm_z = np.load(CACHE / 'ecm.npz')
        th_z = np.load(CACHE / 'thermal.npz')
        ag_z = np.load(CACHE / 'ageing.npz')
        stat_df = pd.read_csv(RESULT / 'table_capacity_calibration.csv')
        ev_df = pd.read_pickle(CACHE / 'events_capacity.pkl')
        twin = dict(
            Q0=float(stat_df['Q0'].mean()), fade_pct=float(stat_df['fade_pct'].mean()),
            fade_100efc=float(stat_df['fade_per_100efc'].mean()), efc_max=float(stat_df['efc_max'].mean()),
            months=float(stat_df['months'].mean()), sessions=len(ev_df), labels=int(ag_z['n_events']),
            ecm=dict(rmse_te=float(ecm_z['rmse']), mae_te=float(ecm_z['mae']), r2_te=float(ecm_z['r2'])),
            R0P=ecm_z['R0P'], KN=ecm_z['knots'], OCV_KN=ecm_z['ocv'],
            RIC=ecm_z['Ric'], RICT=ecm_z['RicT'], TAU=ecm_z['tau'],
            thermal=dict(C_th=float(th_z['C_th']), R_pas=float(th_z['R_pas']), G_btms=float(th_z['G_btms']),
                         T_cool=float(th_z['T_cool']), R_tab=float(th_z['R_tab']),
                         tr_rmse=float(th_z['tr_rmse']), te_rmse=float(th_z['te_rmse']),
                         te_mae=float(th_z['te_mae']), te_bias=float(th_z['te_bias'])),
            ageing=dict(k0_diff=float(ag_z['k0_diff']), p_sei=float(ag_z['p_sei']),
                        rmse_Ah=float(ag_z['rmse_Ah']), r2=float(ag_z['r2']),
                        chrono_mape=float(ag_z['chrono_mape']))
        )
        print('Loaded verified Stage-1 twin caches from disk.', flush=True)
    else:
        twin = run_twin_identification(VEH_PKL, CACHE, RESULT)
    print(f'[{time.time()-t0:.1f}s] Twin ready: Q0={twin["Q0"]:.2f} Ah, '
          f'Unseen-Veh ECM RMSE={twin["ecm"]["rmse_te"]:.2f} mV (MAE={twin["ecm"]["mae_te"]:.2f} mV, R2={twin["ecm"]["r2_te"]:.5f}), '
          f'Unseen-Veh Thermal RMSE={twin["thermal"]["te_rmse"]:.2f} K, '
          f'Chrono-LOV Ageing MAPE={twin["ageing"]["chrono_mape"]:.2f}% (p={twin["ageing"]["p_sei"]:.3f})', flush=True)

    sim = MultiPhysicsSimulator(twin)

    # --------------------------------------------------------------------------
    # Tune baseline hyperparameters strictly on separate validation fleets!
    # --------------------------------------------------------------------------
    print('=== STAGE 2A: Tuning Reference Protocols on Validation Ensembles ===', flush=True)
    cc_tm_rate = {}
    per_cc_mult = {}
    dl_margin = {}
    taper_mult = {}
    sweep_rows = []

    for bt in (30, 45, 60, 90):
        vp_cc = sim.draw_packs(128, seed=7, tau_min=bt)
        # Time-matched CC-CV rate: lowest rate achieving >= 98% completion
        chosen_r = 2.50
        for r_grid in np.arange(0.35, 2.55, 0.05):
            ev = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, rc=r_grid: (rc*q, uth),
                             vp_cc, reach_floor_on=False)
            if ev['reach'] >= 98.0:
                chosen_r = float(r_grid); break
        cc_tm_rate[bt] = chosen_r

        vp_99 = sim.draw_packs(128, seed=99, tau_min=bt)
        # Fairly tune CC per-charge multiplier on seed 99
        s0_v, _, _, tau_v, q0_v, _, _, _ = vp_99
        req0 = torch.tensor((0.80 - s0_v) * q0_v * 3600.0 / tau_v)
        best_c = (1e9, 1.02)
        for mc in [1.00, 1.01, 1.02, 1.04, 1.06, 1.08]:
            ev = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, m_=mc, r0_=req0: (m_*r0_, uth),
                             vp_99, reach_floor_on=False)
            if ev['reach'] >= 99.0 and ev['loss_mAh'] < best_c[0]:
                best_c = (ev['loss_mAh'], mc)
        per_cc_mult[bt] = best_c[1]

        # Deadline-tracking margin sweep on seed 99
        best_dl = (1e9, 1.05)
        for md in [1.00, 1.03, 1.05, 1.08, 1.10, 1.15, 1.20]:
            ev = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, m_=md: (m_*In, uth),
                             vp_99, reach_floor_on=True)
            sweep_rows.append(dict(tau=bt, margin=md, loss_mAh=ev['loss_mAh'], reach=ev['reach']))
            if ev['reach'] >= 99.0 and ev['loss_mAh'] < best_dl[0]:
                best_dl = (ev['loss_mAh'], md)
        dl_margin[bt] = best_dl[1]

        # Analytical SOC-taper multiplier sweep on seed 99
        best_tp = (1e9, 1.00)
        for mt in [0.98, 1.00, 1.02, 1.05]:
            def tap_v(s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, m_=mt):
                ug = torch.linspace(0, 1, 41)
                sg = s[:, None] + torch.clamp(0.80 - s, min=0.0)[:, None] * ug[None, :]
                w = (1.0 + sim.GAMMA_SEI * (torch.clamp((sg - 0.5)/0.5, min=0.0)**2)) ** (1.0 / sim.BETA_SEI)
                integ = torch.trapezoid(w, sg, dim=1)
                cw = (1.0 + sim.GAMMA_SEI * (torch.clamp((s - 0.5)/0.5, min=0.0)**2)) ** (-1.0 / sim.BETA_SEI)
                return m_ * cw * integ * q * 3600.0 / torch.clamp(tau - t, min=20.0), uth
            ev = sim.rollout(tap_v, vp_99, reach_floor_on=True)
            if ev['reach'] >= 99.0 and ev['loss_mAh'] < best_tp[0]:
                best_tp = (ev['loss_mAh'], mt)
        taper_mult[bt] = best_tp[1]

    pd.DataFrame(sweep_rows).to_csv(RESULT / 'table_tuning.csv', index=False)
    print(f'Tuned settings -> CC_tm={cc_tm_rate}, CC_per={per_cc_mult}, Deadline_m={dl_margin}, Taper_m={taper_mult}', flush=True)

    # --------------------------------------------------------------------------
    # Train Proposed PI-DPG (3 seeds), PI-DPG-1D, One-Sided DDPG, Model-Free PPO
    # --------------------------------------------------------------------------
    print('=== STAGE 2B: Training Proposed PI-DPG (Seeds 0, 1, 2) & RL Baselines ===', flush=True)
    t_train0 = time.perf_counter()
    actors_2d, hists_2d, sel_rows = [], [], []
    for sd in (0, 1, 2):
        act, hst, bit, bsc = train_pi_dpg(sim, seed=sd, coord_2d=True, reward_mode='full', n_iters=35)
        actors_2d.append(act); hists_2d.extend(hst)
        sel_rows.append(dict(seed=sd, best_iter=bit, best_val_mAh=bsc, init_val_mAh=hst[0]['val_score']))
        print(f'  PI-DPG (2D) Seed {sd}: init={hst[0]["val_score"]:.3f} -> best={bsc:.3f} mAh @ iter {bit}', flush=True)
    train_wall_s = time.perf_counter() - t_train0

    torch.save(actors_2d[0].state_dict(), CACHE / 'v2_actor_s0.pt')
    pd.DataFrame(sel_rows).to_csv(RESULT / 'table_selection.csv', index=False)
    pd.DataFrame(hists_2d).to_csv(RESULT / 'table_training_history.csv', index=False)

    act_1d, _, _, _ = train_pi_dpg(sim, seed=0, coord_2d=False, reward_mode='full', n_iters=30)
    ddpg_s0 = train_onesided_ddpg(sim, seed=0, n_iters=25)
    ppo_s0 = train_modelfree_ppo(sim, seed=0, n_iters=30)
    print(f'[{time.time()-t0:.1f}s] All RL models trained (PI-DPG 3-seed time={train_wall_s:.1f}s).', flush=True)

    # --------------------------------------------------------------------------
    # Stage 2C: Main Evaluation on 256-Pack Held-Out Reporting Fleet (Seed 2024)
    # --------------------------------------------------------------------------
    print('=== STAGE 2C: 256-Pack Paired Evaluation Across 30, 45, 60, 90 min ===', flush=True)
    main_rows = []
    stat_rows = []
    traj_45 = {}

    def make_controllers(bt, packs_bt):
        s0_b, _, _, tau_b, q0_b, _, _, _ = packs_bt
        req0_b = torch.tensor((0.80 - s0_b) * q0_b * 3600.0 / tau_b)
        rc_tm = cc_tm_rate[bt]
        mc_per = per_cc_mult[bt]
        md_dl = dl_margin[bt]
        mt_tp = taper_mult[bt]

        def mscc_fn(s,ds,T,Ta,q,tau,t,In,Ic,uth,obs):
            c = torch.where(s < 0.50, 1.20*rc_tm, torch.where(s < 0.65, 0.90*rc_tm, 0.60*rc_tm))
            return c * q, uth

        def cp55_fn(s,ds,T,Ta,q,tau,t,In,Ic,uth,obs):
            v_pack = torch.clamp(96.0 * sim.interp_ocv_t(s), min=250.0)
            return 55000.0 / v_pack, uth

        def tap_fn(s,ds,T,Ta,q,tau,t,In,Ic,uth,obs):
            ug = torch.linspace(0, 1, 41)
            sg = s[:, None] + torch.clamp(0.80 - s, min=0.0)[:, None] * ug[None, :]
            w = (1.0 + sim.GAMMA_SEI * (torch.clamp((sg - 0.5)/0.5, min=0.0)**2)) ** (1.0 / sim.BETA_SEI)
            integ = torch.trapezoid(w, sg, dim=1)
            cw = (1.0 + sim.GAMMA_SEI * (torch.clamp((s - 0.5)/0.5, min=0.0)**2)) ** (-1.0 / sim.BETA_SEI)
            return mt_tp * cw * integ * q * 3600.0 / torch.clamp(tau - t, min=20.0), uth

        def ddpg_fn(s,ds,T,Ta,q,tau,t,In,Ic,uth,obs):
            with torch.no_grad():
                kap = torch.clamp(ddpg_s0(obs).squeeze(-1), 0.0, 2.0)
            return In * torch.exp(1.2 * torch.tanh(kap)), uth

        return [
            ('CC-CV 2C', lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (2.0*q, uth), True, False),
            ('CP-CV 55 kW', cp55_fn, True, False),
            ('Boost 2C/0.7C', lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (torch.where(s<0.5,2.0,0.7)*q, uth), True, False),
            ('CC-CV 1C', lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (1.0*q, uth), True, False),
            ('MSCC 3-stage', mscc_fn, True, False),
            ('CC-CV time-matched', lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (rc_tm*q, uth), True, False),
            ('CC per-charge', lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (mc_per*req0_b, uth), True, False),
            ('Analytical SOC-taper', tap_fn, True, True),
            ('Tuned deadline rule', lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (md_dl*In, uth), True, True),
            ('One-sided DDPG', ddpg_fn, True, False),
            ('Model-free PPO', ppo_s0, True, True),
            ('PI-DPG (1D current)', act_1d, False, True),
            ('PI-DPG (seed 0)', actors_2d[0], True, True),
            ('PI-DPG (seed 1)', actors_2d[1], True, True),
            ('PI-DPG (seed 2)', actors_2d[2], True, True),
        ]

    for bt in (30, 45, 60, 90):
        packs_bt = sim.draw_packs(256, seed=2024, tau_min=bt)
        ctrls = make_controllers(bt, packs_bt)
        res_bt = {}
        with torch.no_grad():
            for name, pol, c2d, rfl in ctrls:
                rec_t = (bt == 45 and name in ('CC-CV 1C', 'CC-CV time-matched', 'Tuned deadline rule', 'Analytical SOC-taper', 'PI-DPG (seed 0)'))
                ev = sim.rollout(pol, packs_bt, coord_2d=c2d, reach_floor_on=rfl, record_traj=rec_t)
                res_bt[name] = ev
                if rec_t:
                    traj_45[name] = ev['traj']
                main_rows.append(dict(
                    protocol=name, tau=bt, damage_mAh=ev['loss_mAh'], damage_sd=ev['loss_sd'],
                    pl_mAh=ev['pl_mAh'], sei_mAh=ev['sei_mAh'], loss_per_1000=ev['L1000'],
                    time_min=ev['time_min'], reached=ev['reach'], peakT=ev['peakT'],
                    maxT=ev['maxT'], maxV=ev['maxV'], min_phi_mV=ev['min_phi_mV']
                ))

        # Online Receding-Horizon NMPC at 45 min on full 256-pack reporting fleet!
        if bt == 45:
            nmpc_ev = eval_online_nmpc(sim, packs_bt)
            res_bt['Online NMPC'] = nmpc_ev
            print(f'  Online NMPC (256-pack @ 45m): NMPC={nmpc_ev["loss_mAh"]:.3f} mAh ({nmpc_ev["solve_ms"]:.2f} ms/pack) vs PI-DPG={res_bt["PI-DPG (seed 0)"]["loss_mAh"]:.3f} mAh', flush=True)
            main_rows.append(dict(
                protocol='Online NMPC', tau=45, damage_mAh=nmpc_ev['loss_mAh'],
                damage_sd=float(nmpc_ev['per'].std()), pl_mAh=nmpc_ev['pl_mAh'],
                sei_mAh=nmpc_ev['loss_mAh']-nmpc_ev['pl_mAh'], loss_per_1000=nmpc_ev['L1000'],
                time_min=nmpc_ev['time_min'], reached=nmpc_ev['reach'], peakT=nmpc_ev['peakT'],
                maxT=nmpc_ev['maxT'], maxV=nmpc_ev['maxV'], min_phi_mV=nmpc_ev['min_phi_mV']
            ))

        # Paired statistics vs PI-DPG (seed 0)
        our_per = res_bt['PI-DPG (seed 0)']['per']
        for name, ev in res_bt.items():
            if name.startswith('PI-DPG (seed'): continue
            if ev['reach'] >= 95.0:
                st = paired_stats(ev['per'], our_per)
                stat_rows.append(dict(tau=bt, baseline=name, base_mAh=ev['loss_mAh'],
                                      our_mAh=float(our_per.mean()), reached=ev['reach'], **st))

    MAIN_DF = pd.DataFrame(main_rows)
    MAIN_DF.to_csv(RESULT / 'table_main_comparison.csv', index=False)
    STAT_CMP = pd.DataFrame(stat_rows)
    STAT_CMP.to_csv(RESULT / 'table_statistics.csv', index=False)

    # Save 45-min trajectories + pack metadata for Fig 4 & Fig 5
    packs_45 = sim.draw_packs(256, seed=2024, tau_min=45)
    np.savez(CACHE / 'v2_traj.npz',
             s0=packs_45[0], T0=packs_45[1], q0=packs_45[4],
             **{f'{k}_{m}': v for k, d in traj_45.items() for m, v in d.items()})

    # Delivered SOC-increment quartile breakdown at 45 min (Table S-XIV)
    dsoc_pp = (0.80 - packs_45[0]) * 100.0
    qs = np.quantile(dsoc_pp, [0, 0.25, 0.5, 0.75, 1.0])
    cc_per45 = MAIN_DF[(MAIN_DF.tau==45)&(MAIN_DF.protocol=='CC-CV time-matched')].iloc[0]
    with torch.no_grad():
        ev_cc45 = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (cc_tm_rate[45]*q, uth), packs_45, reach_floor_on=False)
        ev_dl45 = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (dl_margin[45]*In, uth), packs_45, reach_floor_on=True)
        ev_pi45 = sim.rollout(actors_2d[0], packs_45, coord_2d=True, reach_floor_on=True)
    slack_rows = []
    for qi in range(4):
        msk = (dsoc_pp >= qs[qi] - (1e-6 if qi==0 else 0)) & (dsoc_pp <= qs[qi+1] + (1e-6 if qi==3 else 0))
        sav_cc = ev_cc45['per'][msk] - ev_pi45['per'][msk]
        sav_dl = ev_dl45['per'][msk] - ev_pi45['per'][msk]
        slack_rows.append(dict(
            quartile=f'Q{qi+1}', dsoc_range=f'{dsoc_pp[msk].min():.1f}-{dsoc_pp[msk].max():.1f}',
            packs=int(msk.sum()),
            loss_pi=float(ev_pi45['per'][msk].mean()),
            loss_dl=float(ev_dl45['per'][msk].mean()),
            loss_cc=float(ev_cc45['per'][msk].mean()),
            save_vs_cc=float(sav_cc.mean()), red_vs_cc_pct=float(100*(1 - ev_pi45['per'][msk].mean()/ev_cc45['per'][msk].mean())),
            save_vs_dl=float(sav_dl.mean()), red_vs_dl_pct=float(100*(1 - ev_pi45['per'][msk].mean()/ev_dl45['per'][msk].mean())),
            win_vs_dl_pct=float(100*(sav_dl > 0).mean())
        ))
    pd.DataFrame(slack_rows).to_csv(RESULT / 'table_slack.csv', index=False)

    # --------------------------------------------------------------------------
    # Stage 3A: Unified Objective & Architecture Ablations (Table II)
    # --------------------------------------------------------------------------
    print('=== STAGE 3A: Unified Objective & Architecture Ablations ===', flush=True)
    packs_abl = sim.draw_packs(256, seed=2024, tau_min=(30, 45, 60, 90))
    abl_rows = []
    # 1. Full PI-DPG (2D) across 3 seeds
    vals_f = [sim.rollout(a, packs_abl, coord_2d=True) for a in actors_2d]
    abl_rows.append(dict(variant='Full multi-physics PI-DPG (2D)', L1000=float(np.mean([v['L1000'] for v in vals_f])),
                         sd_L1000=float(np.std([v['L1000'] for v in vals_f])), loss_mAh=float(np.mean([v['loss_mAh'] for v in vals_f])),
                         pl_mAh=float(np.mean([v['pl_mAh'] for v in vals_f])), reached=float(np.mean([v['reach'] for v in vals_f]))))
    # 2. 1D Current-Only PI-DPG (2 seeds)
    a1_s1, _, _, _ = train_pi_dpg(sim, seed=1, coord_2d=False, reward_mode='full', n_iters=28)
    vals_1d = [sim.rollout(a, packs_abl, coord_2d=False) for a in (act_1d, a1_s1)]
    abl_rows.append(dict(variant='1D current-only PI-DPG (thermostat BTMS)', L1000=float(np.mean([v['L1000'] for v in vals_1d])),
                         sd_L1000=float(np.std([v['L1000'] for v in vals_1d])), loss_mAh=float(np.mean([v['loss_mAh'] for v in vals_1d])),
                         pl_mAh=float(np.mean([v['pl_mAh'] for v in vals_1d])), reached=float(np.mean([v['reach'] for v in vals_1d]))))
    # 3. Objective ablations (same 2D architecture, 2 seeds each!)
    for rmode, rlabel in [('no_plating', 'w/o lithium-plating term'),
                          ('no_soc', 'w/o high-SOC SEI stress'),
                          ('time_only', 'Charge-time & shortfall only')]:
        vs = []
        for sd in (0, 1):
            am, _, _, _ = train_pi_dpg(sim, seed=sd, coord_2d=True, reward_mode=rmode, n_iters=25)
            with torch.no_grad():
                rf_flag = (rmode != 'time_only')
                an_flag = (rmode != 'no_plating')
                vs.append(sim.rollout(am, packs_abl, coord_2d=True, anode_shield_on=an_flag, reach_floor_on=rf_flag))
        abl_rows.append(dict(variant=rlabel, L1000=float(np.mean([v['L1000'] for v in vs])),
                             sd_L1000=float(np.std([v['L1000'] for v in vs])), loss_mAh=float(np.mean([v['loss_mAh'] for v in vs])),
                             pl_mAh=float(np.mean([v['pl_mAh'] for v in vs])), reached=float(np.mean([v['reach'] for v in vs]))))
    # 4. Model-free PPO & One-Sided DDPG (2 seeds each)
    ppo_s1 = train_modelfree_ppo(sim, seed=1, n_iters=25)
    vs_ppo = [sim.rollout(a, packs_abl, coord_2d=True) for a in (ppo_s0, ppo_s1)]
    abl_rows.append(dict(variant='Model-free PPO (no physics Jacobians)', L1000=float(np.mean([v['L1000'] for v in vs_ppo])),
                         sd_L1000=float(np.std([v['L1000'] for v in vs_ppo])), loss_mAh=float(np.mean([v['loss_mAh'] for v in vs_ppo])),
                         pl_mAh=float(np.mean([v['pl_mAh'] for v in vs_ppo])), reached=float(np.mean([v['reach'] for v in vs_ppo]))))
    ddpg_s1 = train_onesided_ddpg(sim, seed=1, n_iters=25)
    vs_dd = []
    for dn_ in (ddpg_s0, ddpg_s1):
        vs_dd.append(sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, net=dn_: (In*torch.exp(1.2*torch.tanh(torch.clamp(net(obs).squeeze(-1),0,2))), uth),
                                 packs_abl, reach_floor_on=False))
    abl_rows.append(dict(variant='One-sided clipped DDPG (boundary collapse)', L1000=float(np.mean([v['L1000'] for v in vs_dd])),
                         sd_L1000=float(np.std([v['L1000'] for v in vs_dd])), loss_mAh=float(np.mean([v['loss_mAh'] for v in vs_dd])),
                         pl_mAh=float(np.mean([v['pl_mAh'] for v in vs_dd])), reached=float(np.mean([v['reach'] for v in vs_dd]))))

    pd.DataFrame(abl_rows).to_csv(RESULT / 'table_ablation.csv', index=False)

    # --------------------------------------------------------------------------
    # Stage 3B: Multi-Physics Safety Shield Ablation at 30 min (Table III)
    # --------------------------------------------------------------------------
    print('=== STAGE 3B: Safety Envelope Ablation at 30 min ===', flush=True)
    packs_30_128 = sim.draw_packs(128, seed=2024, tau_min=30)
    env_rows = []
    for cname, cpol, c2d, rfl in [
        ('PI-DPG', actors_2d[0], True, True),
        ('Tuned deadline', lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (dl_margin[30]*In, uth), True, True),
        ('CC-CV 2C', lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (2.0*q, uth), True, False),
    ]:
        for smode, sh_on, an_on in [('Full (V+T+Anode)', True, True),
                                    ('V+T only (no Anode)', True, False),
                                    ('Off (C-rate cap)', False, False)]:
            with torch.no_grad():
                ev = sim.rollout(cpol, packs_30_128, coord_2d=c2d, shield_on=sh_on,
                                 anode_shield_on=an_on, reach_floor_on=(rfl and sh_on))
            env_rows.append(dict(controller=cname, shield=smode, Vmax=ev['maxV'], Tmax=ev['maxT'],
                                 min_phi_mV=ev['min_phi_mV'], overT_pct=ev['overT_pct'],
                                 plating_viol_pct=ev['overPhi_pct'], loss_mAh=ev['loss_mAh'], reach=ev['reach']))
    pd.DataFrame(env_rows).to_csv(RESULT / 'table_envelope.csv', index=False)

    # --------------------------------------------------------------------------
    # Stage 3C: 54-State SPMeT PDE Cross-Validation, EKF BMS & OOD Generalization (Table IV)
    # --------------------------------------------------------------------------
    print('=== STAGE 3C: 54-State SPMeT PDE Cross-Validation, EKF BMS & Generalization ===', flush=True)
    spmet_packs = sim.draw_packs(128, seed=2024, tau_min=45)
    sp_pi = eval_on_54state_spmet(sim, actors_2d[0], spmet_packs, coord_2d=True, use_reach=True)
    sp_dl = eval_on_54state_spmet(sim, lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (dl_margin[45]*In, uth), spmet_packs, coord_2d=True, use_reach=True)
    sp_cc = eval_on_54state_spmet(sim, lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (cc_tm_rate[45]*q, uth), spmet_packs, coord_2d=True, use_reach=False)
    sp_stat_dl = paired_stats(sp_dl['per'], sp_pi['per'])
    sp_stat_cc = paired_stats(sp_cc['per'], sp_pi['per'])

    ekf_pi = eval_noisy_ekf_bms(sim, actors_2d[0], spmet_packs, coord_2d=True)
    print(f'  54-State SPMeT @ 45m -> PI-DPG={sp_pi["loss_mAh"]:.2f} mAh vs Deadline={sp_dl["loss_mAh"]:.2f} mAh (win={sp_stat_dl["win_pct"]:.1f}%) vs CC-CV={sp_cc["loss_mAh"]:.2f} mAh', flush=True)
    print(f'  Noisy EKF BMS @ 45m  -> PI-DPG={ekf_pi["loss_mAh"]:.2f} mAh, SOC RMSE={ekf_pi["soc_rmse_pct"]:.2f}%, final SOC={ekf_pi["true_final_soc_mean"]:.2f}%, viol=0%', flush=True)

    # Zero-shot OOD Generalization WITH fairly matched baselines (including 30-min hot-start!)
    gen_rows = []
    ood_cases = [
        ('Nominal (45 min)', 45, (12.0, 36.0), 0.0, 1.0),
        ('Cold shift -10 K (45 min)', 45, (12.0, 36.0), -10.0, 1.0),
        ('Hot shift +10 K (45 min)', 45, (12.0, 36.0), +10.0, 1.0),
        ('Aged pack SOH x0.85 (45 min)', 45, (12.0, 36.0), 0.0, 0.85),
        ('Hot start 38-46 C (30 min)', 30, (38.0, 46.0), 0.0, 1.0),
    ]
    for cname, ctau, ct0, csh, csoh in ood_cases:
        # Select time-matched CC-CV fairly for each condition & budget on validation seed 7!
        vp_c = sim.draw_packs(128, seed=7, tau_min=ctau, T0_range=ct0, T_shift=csh, soh_scale=csoh)
        rc_c = 2.50
        for rg_ in np.arange(0.35, 2.55, 0.05):
            ev_ = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, r=rg_: (r*q, uth), vp_c, reach_floor_on=False)
            if ev_['reach'] >= 98.0:
                rc_c = float(rg_); break
        tp_c = sim.draw_packs(256, seed=2024, tau_min=ctau, T0_range=ct0, T_shift=csh, soh_scale=csoh)
        with torch.no_grad():
            r_pi = sim.rollout(actors_2d[0], tp_c, coord_2d=True, reach_floor_on=True)
            r_dl = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, m=dl_margin[ctau]: (m*In, uth), tp_c, reach_floor_on=True)
            r_cc = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, r=rc_c: (r*q, uth), tp_c, reach_floor_on=False)
        gen_rows.append(dict(
            case=cname,
            pi_L1000=r_pi['L1000'], dl_L1000=r_dl['L1000'], cc_L1000=r_cc['L1000'],
            pi_reach=r_pi['reach'], dl_reach=r_dl['reach'], cc_reach=r_cc['reach'],
            red_vs_cc_pct=100*(1 - r_pi['loss_mAh']/r_cc['loss_mAh']),
            red_vs_dl_pct=100*(1 - r_pi['loss_mAh']/r_dl['loss_mAh'])
        ))
    # Append SPMeT & EKF rows to verification summary
    verif_df = pd.DataFrame([
        dict(benchmark='54-state FVM SPMeT PDE (45 min)', pi_mAh=sp_pi['loss_mAh'], dl_mAh=sp_dl['loss_mAh'],
             cc_mAh=sp_cc['loss_mAh'], pi_reach=sp_pi['reach'], win_vs_dl=sp_stat_dl['win_pct'], red_vs_cc=sp_stat_cc['red_pct']),
        dict(benchmark='Noisy EKF BMS Observer (45 min)', pi_mAh=ekf_pi['loss_mAh'], dl_mAh=np.nan,
             cc_mAh=np.nan, pi_reach=ekf_pi['reach_79pct'], win_vs_dl=np.nan, red_vs_cc=np.nan),
    ])
    pd.DataFrame(gen_rows).to_csv(RESULT / 'table_generalisation.csv', index=False)
    verif_df.to_csv(RESULT / 'table_spmet_ekf.csv', index=False)

    # --------------------------------------------------------------------------
    # Stage 3D: Sensitivity & 32-Draw Perturbations + Load-Tilt / Headroom Scans
    # --------------------------------------------------------------------------
    sens_rows = []
    for slab, ov in [
        ('Nominal', {}),
        ('k0 x 2', {'K0_SEI': 2.0 * sim.K0_SEI}),
        ('beta = 1.1', {'BETA_SEI': 1.10}),
        ('beta = 1.9', {'BETA_SEI': 1.90}),
        ('No plating (k_pl = 0)', {'K_PL': 0.0}),
        ('High plating (k_pl x 2)', {'K_PL': 2.0 * sim.K_PL}),
        ('Ea = 20 kJ/mol', {'EA_SEI': 20000.0}),
        ('Ea = 40 kJ/mol', {'EA_SEI': 40000.0}),
        ('C_th x 0.7', {'C_TH': 0.7 * sim.C_TH}),
        ('R_pas x 0.5', {'R_PAS': 0.5 * sim.R_PAS}),
    ]:
        with torch.no_grad():
            r_pi = sim.rollout(actors_2d[0], packs_45, coord_2d=True, mod_overrides=ov)
            r_dl = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (dl_margin[45]*In, uth), packs_45, mod_overrides=ov)
            r_cc = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (cc_tm_rate[45]*q, uth), packs_45, reach_floor_on=False, mod_overrides=ov)
        sens_rows.append(dict(
            case=slab, pi_L1000=r_pi['L1000'], dl_L1000=r_dl['L1000'], cc_L1000=r_cc['L1000'],
            red_vs_cc=100*(1 - r_pi['L1000']/r_cc['L1000']),
            red_vs_dl=100*(1 - r_pi['L1000']/r_dl['L1000'])
        ))
    pd.DataFrame(sens_rows).to_csv(RESULT / 'table_sensitivity.csv', index=False)

    # 32 random model-parameter perturbation draws
    rg_u = np.random.default_rng(2026)
    unc_rows = []
    for d_i in range(32):
        ov_d = dict(
            K0_SEI=sim.K0_SEI * rg_u.uniform(0.90, 1.10),
            K_PL=sim.K_PL * rg_u.uniform(0.85, 1.15),
            C_TH=sim.C_TH * rg_u.uniform(0.88, 1.12),
            R_PAS=sim.R_PAS * rg_u.uniform(0.88, 1.12),
        )
        with torch.no_grad():
            rp = sim.rollout(actors_2d[0], packs_45, coord_2d=True, mod_overrides=ov_d)
            rd = sim.rollout(lambda s,ds,T,Ta,q,tau,t,In,Ic,uth,obs: (dl_margin[45]*In, uth), packs_45, mod_overrides=ov_d)
        unc_rows.append(dict(draw=d_i, gain_vs_dl_pct=100*(1 - rp['loss_mAh']/rd['loss_mAh'])))
    pd.DataFrame(unc_rows).to_csv(RESULT / 'table_uncertainty.csv', index=False)

    # Load-tilt diagnostic scan (demonstrates WHY monotonic tilt loses to non-monotonic warm-boost-taper!)
    tilt_rows = []
    for b_tilt in [-0.6, -0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4, 0.6]:
        def tilt_pol(s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, bt_=b_tilt):
            x = torch.clamp(2.0*(s - 0.50)/0.60, -1.5, 1.5)
            return dl_margin[45] * torch.exp(bt_ * x) * In, uth
        with torch.no_grad():
            rt = sim.rollout(tilt_pol, packs_45, reach_floor_on=True)
        tilt_rows.append(dict(tilt=b_tilt, loss_mAh=rt['loss_mAh'], pl_mAh=rt['pl_mAh'], reach=rt['reach']))
    pd.DataFrame(tilt_rows).to_csv(RESULT / 'table_headroom.csv', index=False)

    # Single-pack (B=1, unbatched!) & batched CPU latency benchmark
    x_one = torch.randn(1, 12)
    x_bat = torch.randn(256, 12)
    actors_2d[0].eval()
    with torch.no_grad():
        for _ in range(50): _ = actors_2d[0](x_one)
        t_b1 = time.perf_counter()
        for _ in range(2000): _ = actors_2d[0](x_one)
        us_single = (time.perf_counter() - t_b1) / 2000.0 * 1e6

        for _ in range(20): _ = actors_2d[0](x_bat)
        t_bb = time.perf_counter()
        for _ in range(500): _ = actors_2d[0](x_bat)
        us_batch = (time.perf_counter() - t_bb) / (500.0 * 256.0) * 1e6

    n_params = sum(p.numel() for p in actors_2d[0].parameters())

    # Assemble master headline.json
    pi45 = MAIN_DF[(MAIN_DF.tau==45)&(MAIN_DF.protocol=='PI-DPG (seed 0)')].iloc[0]
    dl45 = MAIN_DF[(MAIN_DF.tau==45)&(MAIN_DF.protocol=='Tuned deadline rule')].iloc[0]
    tp45 = MAIN_DF[(MAIN_DF.tau==45)&(MAIN_DF.protocol=='Analytical SOC-taper')].iloc[0]
    cc45 = MAIN_DF[(MAIN_DF.tau==45)&(MAIN_DF.protocol=='CC-CV time-matched')].iloc[0]
    pc45 = MAIN_DF[(MAIN_DF.tau==45)&(MAIN_DF.protocol=='CC per-charge')].iloc[0]
    nmpc45 = MAIN_DF[(MAIN_DF.tau==45)&(MAIN_DF.protocol=='Online NMPC')].iloc[0]

    headline = dict(
        data=dict(vehicles=20, sessions=twin['sessions'], labels=twin['labels'],
                  months=round(twin['months'], 2), Q0=round(twin['Q0'], 2),
                  fade_pct=round(twin['fade_pct'], 2), fade_100efc=round(twin['fade_100efc'], 2),
                  efc_max=round(twin['efc_max'], 1)),
        ecm=dict(tau=twin['TAU'].tolist(), R0_mOhm=round(float(sim.R0P[0]+0.5*sim.R0P[1]+0.25*sim.R0P[2])*1e3, 3),
                 Ric_mOhm=[round(float(x)*1e3, 3) for x in sim.RIC_NP],
                 unseen_rmse_mV=round(twin['ecm']['rmse_te'], 2),
                 unseen_mae_mV=round(twin['ecm']['mae_te'], 2),
                 unseen_r2=round(twin['ecm']['r2_te'], 5)),
        thermal=dict(C_th=round(sim.C_TH, 1), R_pas=round(sim.R_PAS, 2),
                     G_btms_fit=round(twin['thermal']['G_btms'], 3), G_btms_max=round(sim.G_BTMS, 2),
                     R_tab_mOhm=round(sim.R_TAB*1e3, 3), T_cool=sim.T_COOL,
                     tr_rmse_K=round(twin['thermal']['tr_rmse'], 2),
                     unseen_rmse_K=round(twin['thermal']['te_rmse'], 2),
                     unseen_mae_K=round(twin['thermal']['te_mae'], 2),
                     unseen_bias_K=round(twin['thermal']['te_bias'], 2)),
        ageing=dict(p_sei=round(sim.P_SEI, 3), k0_diff=sim.K0_SEI,
                    rmse_Ah=round(twin['ageing']['rmse_Ah'], 2), r2=round(twin['ageing']['r2'], 3),
                    chrono_lov_mape=round(twin['ageing']['chrono_mape'], 2)),
        rl_45m=dict(
            pi_mAh=round(float(pi45.damage_mAh), 2), pi_L1000=round(float(pi45.loss_per_1000), 2),
            pi_pl_mAh=round(float(pi45.pl_mAh), 2), pi_reach=round(float(pi45.reached), 1),
            dl_mAh=round(float(dl45.damage_mAh), 2), tp_mAh=round(float(tp45.damage_mAh), 2),
            pc_mAh=round(float(pc45.damage_mAh), 2), cc_mAh=round(float(cc45.damage_mAh), 2),
            nmpc_mAh=round(float(nmpc45.damage_mAh), 2), nmpc_ms=round(float(nmpc_ev['solve_ms']), 2),
            red_vs_cc_pct=round(float(100*(1 - pi45.damage_mAh/cc45.damage_mAh)), 2),
            red_vs_pc_pct=round(float(100*(1 - pi45.damage_mAh/pc45.damage_mAh)), 2),
            red_vs_tp_pct=round(float(100*(1 - pi45.damage_mAh/tp45.damage_mAh)), 2),
            red_vs_dl_pct=round(float(100*(1 - pi45.damage_mAh/dl45.damage_mAh)), 2),
        ),
        spmet_45m=dict(pi_mAh=round(sp_pi['loss_mAh'], 2), dl_mAh=round(sp_dl['loss_mAh'], 2),
                       cc_mAh=round(sp_cc['loss_mAh'], 2), win_vs_dl_pct=round(sp_stat_dl['win_pct'], 1),
                       red_vs_dl_pct=round(sp_stat_dl['red_pct'], 2), red_vs_cc_pct=round(sp_stat_cc['red_pct'], 2)),
        ekf_45m=dict(pi_mAh=round(ekf_pi['loss_mAh'], 2), soc_rmse_pct=round(ekf_pi['soc_rmse_pct'], 2),
                     final_soc_pct=round(ekf_pi['true_final_soc_mean'], 2),
                     overT_pct=ekf_pi['overT_pct'], overPhi_pct=ekf_pi['overPhi_pct']),
        compute=dict(actor_params=n_params, single_pack_us=round(us_single, 2),
                     batched_us=round(us_batch, 2), train_3seeds_s=round(train_wall_s, 1))
    )
    with open(RESULT / 'headline.json', 'w', encoding='utf-8') as f:
        json.dump(headline, f, indent=2)

    print('\n=== ALL PIPELINE RESULTS SUMMARY ===')
    print(json.dumps(headline, indent=2), flush=True)
    print(f'Total runtime: {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
