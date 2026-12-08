# -*- coding: utf-8 -*-
"""Stage 2 & Stage 3: Physics-Informed Differentiable Policy Optimization (PI-DPG),
Baselines (Conventional, Tuned Rules, One-Sided DDPG, Model-Free PPO, Online NMPC),
Unified Ablations, 54-State Spatial FVM SPMeT PDE Cross-Validation, and EKF BMS Bench.
"""
import math, time, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from pirl_twin_and_sim import R_GAS, F_CONST, T_REF, DT_CTRL, u_anode_np, u_anode_torch

torch.set_num_threads(1)

X_AN_0, X_AN_100 = 0.03, 0.84
TAU_DIFF_REF = 165.0
EA_DIFF = 36000.0
KAPPA_DIFF = 0.075
EA_CT = 50000.0
R_AN_REF = 0.31e-3
EA_FILM = 25000.0
PHI_MIN = 0.005  # +5 mV vs Li/Li+ safety barrier

class MultiPhysicsSimulator:
    """Holds calibrated twin parameters and provides both differentiable PyTorch & NumPy kernels."""
    def __init__(self, twin_dict):
        self.Q0 = float(twin_dict['Q0'])
        self.I_1C = self.Q0
        self.I0_AN = 0.70 * self.I_1C
        self.KN_NP = np.asarray(twin_dict['KN'], dtype=np.float64)
        self.OCV_NP = np.asarray(twin_dict['OCV_KN'], dtype=np.float64)
        self.R0P = np.asarray(twin_dict['R0P'], dtype=np.float64)
        self.TAU_NP = np.asarray(twin_dict['TAU'], dtype=np.float64)
        self.RIC_NP = np.asarray(twin_dict['RIC'], dtype=np.float64)
        self.RICT_NP = np.asarray(twin_dict['RICT'], dtype=np.float64)

        th = twin_dict['thermal']
        self.C_TH = float(th['C_th'])
        self.R_PAS = float(th['R_pas'])
        self.G_BTMS = max(float(th['G_btms']) * 1.8, 1.05)  # full fast-charge chiller authority [W/K]
        self.T_COOL = float(th['T_cool'])
        self.R_TAB = float(th['R_tab'])

        ag = twin_dict['ageing']
        self.K0_SEI = float(ag['k0_diff'])
        self.P_SEI = float(ag['p_sei'])
        self.EA_SEI = 30000.0
        self.BETA_SEI = 1.45
        self.GAMMA_SEI = 4.0
        self.W_CAL = 0.35
        self.K_PL = 3.6e-4
        self.PHI_ONSET = 0.042
        self.V_TAFEL = 0.011

        self.KN_T = torch.tensor(self.KN_NP, dtype=torch.float32)
        self.OCV_T = torch.tensor(self.OCV_NP, dtype=torch.float32)
        self.TAU_T = torch.tensor(self.TAU_NP, dtype=torch.float32)
        self.RIC_T = torch.tensor(self.RIC_NP, dtype=torch.float32)
        self.RICT_T = torch.tensor(self.RICT_NP, dtype=torch.float32)

    def draw_packs(self, B=256, seed=2024, tau_min=45, T0_range=(12.0, 36.0), T_shift=0.0, soh_scale=1.0):
        rg = np.random.default_rng(seed)
        s0 = rg.uniform(0.15, 0.30, B).astype(np.float32)
        T0 = (rg.uniform(*T0_range, B) + T_shift).astype(np.float32)
        Ta0 = np.clip(T0 - rg.uniform(0.0, 4.0, B), -15.0, 50.0).astype(np.float32)
        if isinstance(tau_min, (tuple, list)):
            tau0 = (np.resize(tau_min, B) * 60.0).astype(np.float32)
        else:
            tau0 = np.full(B, float(tau_min) * 60.0, np.float32)
        q0 = (self.Q0 * rg.uniform(0.85, 1.00, B) * soh_scale).astype(np.float32)
        soh = q0 / self.Q0
        rs0 = ((1.0 + 0.70 * np.maximum(1.0 - soh, 0.0)) * np.exp(rg.normal(0.0, 0.10, B))).astype(np.float32)
        rth0 = np.exp(rg.normal(0.0, 0.10, B)).astype(np.float32)
        rk0 = np.exp(rg.normal(0.0, 0.15, B)).astype(np.float32)
        return (s0, T0, Ta0, tau0, q0, rs0, rth0, rk0)

    def interp_ocv_t(self, s):
        sc = torch.clamp(s, 0.0, 1.0) * 12.0
        idx = torch.clamp(sc.long(), 0, 11)
        w = sc - idx.float()
        return self.OCV_T[idx] * (1.0 - w) + self.OCV_T[idx + 1] * w

    def anode_pot_t(self, s, ds, T_c, I_amp, rs):
        T_K = T_c + 273.15
        x_s = torch.clamp(X_AN_0 + s * (X_AN_100 - X_AN_0) + ds, 0.02, 0.98)
        U_an = u_anode_torch(x_s)
        i0 = self.I0_AN * torch.sqrt(torch.clamp(4.0 * x_s * (1.0 - x_s), 1e-4, 1.0)) * torch.exp(
            -EA_CT / R_GAS * (1.0 / T_K - 1.0 / T_REF)
        )
        Ip = torch.clamp(I_amp, min=0.0)
        eta = (2.0 * R_GAS * T_K / F_CONST) * torch.asinh(Ip / torch.clamp(2.0 * i0, min=1e-6))
        rf = R_AN_REF * rs * torch.exp(-EA_FILM / R_GAS * (1.0 / T_REF - 1.0 / T_K))
        return U_an - eta - rf * Ip

    def safe_anode_current_t(self, s, ds, T_c, rs, I_upper):
        with torch.no_grad():
            T_K = T_c + 273.15
            x_s = torch.clamp(X_AN_0 + s * (X_AN_100 - X_AN_0) + ds, 0.02, 0.98)
            head = torch.clamp(u_anode_torch(x_s) - PHI_MIN, min=0.0)
            i0 = self.I0_AN * torch.sqrt(torch.clamp(4.0 * x_s * (1.0 - x_s), 1e-4, 1.0)) * torch.exp(
                -EA_CT / R_GAS * (1.0 / T_K - 1.0 / T_REF)
            )
            rf = R_AN_REF * rs * torch.exp(-EA_FILM / R_GAS * (1.0 / T_REF - 1.0 / T_K))
            kbv = 2.0 * R_GAS * T_K / F_CONST
            I_est = torch.minimum(I_upper, head / (rf + 0.5 * kbv / i0))
            for _ in range(3):
                fv = head - kbv * torch.asinh(I_est / (2.0 * i0)) - rf * I_est
                dfv = -0.5 * kbv / torch.sqrt(i0**2 + 0.25 * I_est**2) - rf
                I_est = torch.clamp(I_est - fv / dfv, min=0.0)
            return torch.minimum(I_upper, I_est)

    def rollout(self, policy, packs, coord_2d=True, shield_on=True, anode_shield_on=True,
                reach_floor_on=True, reward_mode='full', record_traj=False, mod_overrides=None):
        ov = mod_overrides or {}
        k0_sei = ov.get('K0_SEI', self.K0_SEI)
        beta_sei = ov.get('BETA_SEI', self.BETA_SEI)
        ea_sei = ov.get('EA_SEI', self.EA_SEI)
        k_pl = ov.get('K_PL', self.K_PL)
        c_th = ov.get('C_TH', self.C_TH)
        r_pas = ov.get('R_PAS', self.R_PAS)

        s0, T0, Ta0, tau0, q0, rs0, rth0, rk0 = packs
        B = len(s0)
        s = torch.tensor(s0); T = torch.tensor(T0); Ta = torch.tensor(Ta0)
        tau = torch.tensor(tau0); qcap = torch.tensor(q0)
        rs = torch.tensor(rs0); rth = torch.tensor(rth0); rk = torch.tensor(rk0)
        u = torch.zeros((B, 3)); ds = torch.zeros(B)
        I_prev = torch.zeros(B); t = torch.zeros(B)
        dt = DT_CTRL; soc_tgt = 0.80

        loss_mAh = torch.zeros(B); pl_mAh = torch.zeros(B); sei_mAh = torch.zeros(B)
        train_obj = torch.zeros(B)
        peakT = T.clone(); peakV = torch.zeros(B); min_phi = torch.ones(B)
        t_fin = torch.zeros(B)
        overT = torch.zeros(B, dtype=torch.bool); overPhi = torch.zeros(B, dtype=torch.bool)

        tr_rec = dict(s=[], I=[], u_cool=[], T=[], phi=[], loss=[]) if record_traj else None
        max_steps = int(tau0.max() / dt)

        for _ in range(max_steps):
            rem_soc = soc_tgt - s
            rem_time = tau - t
            act_m = (rem_soc > 1e-6) & (rem_time > 1e-6)
            if not bool(act_m.any()):
                break
            act_f = act_m.float()

            ocv = self.interp_ocv_t(s)
            r0 = torch.clamp((self.R0P[0]+self.R0P[1]*s+self.R0P[2]*s**2)*(1.0+self.R0P[3]*(T-25.0)), 5e-5, 5e-3)*rs
            I_V = torch.clamp(4.15 - ocv - u.sum(dim=1), min=0.0) / r0
            I_C = 2.5 * qcap
            I_T = torch.clamp((55.0 - T) / 2.0, 0.0, 1.0) * I_C
            if shield_on:
                I_ceil = torch.minimum(torch.minimum(I_V, I_C), I_T)
                if anode_shield_on:
                    I_ceil = self.safe_anode_current_t(s, ds, T, rs, I_ceil)
            else:
                I_ceil = I_C

            rem_As = torch.clamp(rem_soc, min=0.0) * qcap * 3600.0
            t_rem = torch.clamp(rem_time, min=dt)
            I_need = rem_As / t_rem
            I_tar = rem_As / dt
            t_after = torch.clamp(rem_time - dt, min=0.0)
            I_floor = torch.minimum(torch.clamp((rem_As - 0.94 * I_ceil * t_after) / dt, min=0.0), I_ceil)

            phi_ref = self.anode_pot_t(s, ds, T, torch.minimum(I_need, I_ceil), rs)
            a_need = torch.clamp(I_need / torch.clamp(I_ceil, min=1.0), 0.0, 3.0)
            obs = torch.stack([
                s, 20.0*u[:,0], 20.0*u[:,1], 20.0*u[:,2],
                (T - 25.0)/15.0, 8.0*ds, 10.0*phi_ref,
                torch.clamp(1.0 - t/tau, 0.0, 1.0), tau/3600.0,
                qcap/self.Q0, I_prev/self.I_1C, a_need
            ], dim=1)

            u_therm = torch.clamp((T - self.T_COOL) / 4.0, 0.0, 1.0)
            if callable(policy) and not isinstance(policy, nn.Module):
                I_req, u_cool = policy(s, ds, T, Ta, qcap, tau, t, I_need, I_ceil, u_therm, obs)
            else:
                z = policy(obs)
                m = 1.05 * torch.exp(0.55 * z[:, 0])
                I_req = m * I_need
                if coord_2d and z.shape[1] >= 2:
                    u_cool = torch.clamp(u_therm + 0.90 * z[:, 1], 0.0, 1.0)
                else:
                    u_cool = u_therm

            upper = torch.minimum(I_ceil, I_tar)
            lower = torch.minimum(I_floor, upper) if (shield_on and reach_floor_on) else torch.zeros_like(upper)
            I_cmd = torch.clamp(I_req, lower, upper)
            I_act = torch.where(act_m, I_cmd, torch.zeros_like(I_cmd))
            u_cool_safe = torch.maximum(u_cool, torch.clamp((T - 48.0)/3.0, 0.0, 1.0)) if shield_on else u_cool

            a_rc = torch.exp(-dt / self.TAU_T)
            rj = torch.clamp(self.RIC_T[None, :] + self.RICT_T[None, :]*(T[:, None] - 25.0), 5e-5, 2e-2) * rs[:, None]
            u = torch.where(act_m[:, None], a_rc[None, :] * u + (1.0 - a_rc[None, :]) * rj * I_act[:, None], u)
            V_post = ocv + r0 * I_act + u.sum(dim=1)

            T_K = T + 273.15
            tau_d = TAU_DIFF_REF * torch.exp(EA_DIFF / R_GAS * (1.0/T_K - 1.0/T_REF))
            ad = torch.exp(-dt / tau_d)
            ds = torch.where(act_m, ad * ds + (1.0 - ad) * KAPPA_DIFF * (tau_d / TAU_DIFF_REF) * (I_act / self.I_1C), ds)

            q_gen = (I_act**2)*(r0 + self.R_TAB*rs) + ((u**2) / torch.clamp(rj, min=1e-6)).sum(dim=1)
            q_pas = (T - Ta) / (r_pas * rth)
            q_act = (self.G_BTMS / rth) * u_cool_safe * torch.clamp(T - 18.0, min=0.0)
            T = torch.where(act_m, T + (dt / (c_th * rth)) * (q_gen - q_pas - q_act), T)
            s = torch.where(act_m, s + I_act * dt / (3600.0 * qcap), s)

            T_Kn = T + 273.15
            fT = torch.exp(-ea_sei / R_GAS * (1.0/T_Kn - 1.0/T_REF))
            it = I_act / self.I_1C
            sig = torch.clamp((s - 0.50)/0.50, min=0.0) ** 2
            soh_def = torch.clamp(1.0 - qcap / self.Q0, 0.02, 0.35)
            f_pas = (soh_def / 0.08) ** ((self.P_SEI - 1.0) / self.P_SEI)

            d_sei = k0_sei * rk * f_pas * fT * (((it + 1e-6) / 0.42)**beta_sei) * (1.0 + self.GAMMA_SEI * sig) * (I_act * dt / 3600.0)
            d_cal = k0_sei * rk * f_pas * self.W_CAL * fT * (1.0 + 0.5 * sig) * (self.Q0 * dt / 86400.0)
            phi_an = self.anode_pot_t(s, ds, T, I_act, rs)
            overpot = (self.PHI_ONSET - phi_an) / self.V_TAFEL
            d_pl = k_pl * rk * (I_act * dt / 3600.0) * (F.softplus(overpot) ** 2)

            step_sei_mAh = act_f * (d_sei + d_cal) * 1000.0
            step_pl_mAh = act_f * d_pl * 1000.0
            step_tot_mAh = step_sei_mAh + step_pl_mAh
            loss_mAh = loss_mAh + step_tot_mAh
            pl_mAh = pl_mAh + step_pl_mAh
            sei_mAh = sei_mAh + step_sei_mAh

            if reward_mode == 'full':
                step_rew = step_tot_mAh + act_f * 0.002 * u_cool_safe
            elif reward_mode == 'no_plating':
                step_rew = step_sei_mAh + act_f * 0.002 * u_cool_safe
            elif reward_mode == 'no_soc':
                d_nosoc = k0_sei * rk * f_pas * fT * (((it + 1e-6) / 0.42)**beta_sei) * (I_act * dt / 3600.0)
                step_rew = act_f * (d_nosoc + d_cal + d_pl) * 1000.0 + act_f * 0.002 * u_cool_safe
            else:
                step_rew = 4.0 * act_f * ((soc_tgt - s) ** 2) + act_f * 0.002 * u_cool_safe

            train_obj = train_obj + step_rew
            peakT = torch.maximum(peakT, T.detach())
            peakV = torch.where(act_m, torch.maximum(peakV, V_post.detach()), peakV)
            min_phi = torch.where(act_m, torch.minimum(min_phi, phi_an.detach()), min_phi)
            overT = overT | (act_m & (T.detach() > 55.0))
            overPhi = overPhi | (act_m & (phi_an.detach() < 0.0))
            I_prev = I_act
            t = t + act_f * dt
            t_fin = torch.where(act_m, t, t_fin)

            if record_traj:
                tr_rec['s'].append(s.detach().numpy().copy())
                tr_rec['I'].append(I_act.detach().numpy().copy())
                tr_rec['u_cool'].append(u_cool_safe.detach().numpy().copy())
                tr_rec['T'].append(T.detach().numpy().copy())
                tr_rec['phi'].append((phi_an.detach().numpy() * 1000.0).copy())
                tr_rec['loss'].append(loss_mAh.detach().numpy().copy())

        miss = torch.clamp(soc_tgt - s, min=0.0)
        obj = (train_obj + 500.0 * miss).mean()
        lm = float(loss_mAh.detach().mean())
        out = dict(
            obj=obj,
            obj_vec=(train_obj + 500.0 * miss),
            loss_mAh=lm,
            loss_sd=float(loss_mAh.detach().std(correction=0)),
            L1000=100.0 * lm / self.Q0,
            pl_mAh=float(pl_mAh.detach().mean()),
            sei_mAh=float(sei_mAh.detach().mean()),
            reach=float(100.0 * (s.detach() >= soc_tgt - 1e-4).float().mean()),
            time_min=float(t_fin.detach().mean() / 60.0),
            peakT=float(peakT.mean()),
            maxT=float(peakT.max()),
            maxV=float(peakV.max()),
            min_phi_mV=float(min_phi.min() * 1000.0),
            overT_pct=float(100.0 * overT.float().mean()),
            overPhi_pct=float(100.0 * overPhi.float().mean()),
            per=loss_mAh.detach().numpy()
        )
        if record_traj:
            out['traj'] = {k: np.stack(v, axis=0) for k, v in tr_rec.items()}
        return out

class ResidualActor(nn.Module):
    """Lightweight 2-head smooth residual policy (~2,282 parameters, ~9.1 kB FP32)."""
    def __init__(self, obs_dim=12, act_dim=2, h=40):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, act_dim), nn.Tanh()
        )
        nn.init.uniform_(self.net[-2].weight, -5e-3, 5e-3)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, x):
        return self.net(x)

def train_pi_dpg(sim, seed=0, coord_2d=True, reward_mode='full', n_iters=50):
    torch.manual_seed(seed); np.random.seed(seed)
    actor = ResidualActor(12, 2 if coord_2d else 1, h=40)
    opt = torch.optim.Adam(actor.parameters(), lr=6e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=5e-4)
    val_sets = [sim.draw_packs(64, seed=99, tau_min=tm) for tm in (30, 45, 60, 90)]
    an_on = (reward_mode != 'no_plating')
    rf_on = (reward_mode != 'time_only')

    best_sc = 1e9; best_w = None; best_it = 0; hist = []
    for it in range(1, n_iters + 1):
        tr_packs = sim.draw_packs(64, seed=seed*1000 + it, tau_min=(30, 45, 60))
        out = sim.rollout(actor, tr_packs, coord_2d=coord_2d, anode_shield_on=an_on,
                          reach_floor_on=rf_on, reward_mode=reward_mode)
        opt.zero_grad()
        out['obj'].backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt.step()
        sched.step()

        if it == 1 or it % 5 == 0 or it == n_iters:
            actor.eval()
            with torch.no_grad():
                scs = []
                for vp in val_sets:
                    ev = sim.rollout(actor, vp, coord_2d=coord_2d, anode_shield_on=an_on,
                                     reach_floor_on=rf_on, reward_mode=reward_mode)
                    if reward_mode == 'full':
                        scs.append(ev['loss_mAh'] + 200.0 * (1.0 - ev['reach']/100.0))
                    else:
                        scs.append(float(ev['obj']))
                sc = float(np.mean(scs))
                hist.append(dict(seed=seed, iter=it, val_score=sc))
                if sc < best_sc - 1e-4 or best_w is None:
                    best_sc = sc; best_it = it
                    best_w = {k: v.clone() for k, v in actor.state_dict().items()}
            actor.train()

    actor.load_state_dict(best_w)
    actor.eval()
    return actor, hist, best_it, best_sc

def train_onesided_ddpg(sim, seed=0, n_iters=45):
    """Reproduces the one-sided hard-clipped DDPG baseline to demonstrate boundary collapse."""
    torch.manual_seed(seed); np.random.seed(seed)
    rg = np.random.default_rng(seed)
    actor = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    nn.init.zeros_(actor[-1].weight); nn.init.constant_(actor[-1].bias, 0.6)
    critic = nn.Sequential(nn.Linear(13, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    opt_a = torch.optim.Adam(actor.parameters(), lr=2e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=8e-4)
    val_sets = [sim.draw_packs(64, seed=99, tau_min=tm) for tm in (30, 45, 60, 90)]

    buf_x, buf_a, buf_r, buf_xn, buf_d = [], [], [], [], []
    best_sc = 1e9; best_w = None

    for it in range(1, n_iters + 1):
        packs = sim.draw_packs(32, seed=seed*2000 + it, tau_min=(30, 45, 60, 90))
        # Step manually to collect 1-step transitions with one-sided kappa in [0, 2]
        s0, T0, Ta0, tau0, q0, rs0, rth0, rk0 = packs
        s = torch.tensor(s0); T = torch.tensor(T0); Ta = torch.tensor(Ta0)
        tau = torch.tensor(tau0); qcap = torch.tensor(q0)
        rs = torch.tensor(rs0); rth = torch.tensor(rth0); rk = torch.tensor(rk0)
        u = torch.zeros((32, 3)); ds = torch.zeros(32); Ip = torch.zeros(32); t = torch.zeros(32)
        for _ in range(90):
            act_m = (0.80 - s > 1e-6) & (tau - t > 1e-6)
            if not bool(act_m.any()): break
            ocv = sim.interp_ocv_t(s)
            r0 = torch.clamp((sim.R0P[0]+sim.R0P[1]*s+sim.R0P[2]*s**2)*(1+sim.R0P[3]*(T-25)), 5e-5, 5e-3)*rs
            Ic = sim.safe_anode_current_t(s, ds, T, rs, torch.minimum(torch.minimum(torch.clamp(4.15-ocv-u.sum(dim=1),min=0.0)/r0, 2.5*qcap), torch.clamp((55-T)/2,0,1)*2.5*qcap))
            In = torch.clamp(0.80 - s, min=0.0)*qcap*3600.0 / torch.clamp(tau - t, min=20.0)
            Itar = torch.clamp(0.80 - s, min=0.0)*qcap*3600.0 / 20.0
            phi_r = sim.anode_pot_t(s, ds, T, torch.minimum(In, Ic), rs)
            obs = torch.stack([s,20*u[:,0],20*u[:,1],20*u[:,2],(T-25)/15,8*ds,10*phi_r,torch.clamp(1-t/tau,0,1),tau/3600,qcap/sim.Q0,Ip/sim.I_1C,torch.clamp(In/torch.clamp(Ic,min=1.0),0,3)], dim=1)
            with torch.no_grad():
                kap = torch.clamp(actor(obs).squeeze(-1) + torch.randn(32)*0.30, 0.0, 2.0)
                I_req = In * torch.exp(1.2 * torch.tanh(kap))
                I_act = torch.where(act_m, torch.minimum(I_req, torch.minimum(Ic, Itar)), torch.zeros(32))
                a_frac = torch.clamp(I_act / torch.clamp(Ic, min=1.0), 0.0, 1.0)
                # advance state
                arc = torch.exp(-20.0 / sim.TAU_T)
                rj = torch.clamp(sim.RIC_T[None,:]+sim.RICT_T[None,:]*(T[:,None]-25), 5e-5, 2e-2)*rs[:,None]
                u = torch.where(act_m[:,None], arc[None,:]*u + (1-arc[None,:])*rj*I_act[:,None], u)
                td = TAU_DIFF_REF*torch.exp(EA_DIFF/R_GAS*(1/(T+273.15)-1/T_REF))
                ad = torch.exp(-20.0/td)
                ds = torch.where(act_m, ad*ds + (1-ad)*KAPPA_DIFF*(td/TAU_DIFF_REF)*(I_act/sim.I_1C), ds)
                qg = (I_act**2)*(r0+sim.R_TAB*rs) + ((u**2)/torch.clamp(rj,min=1e-6)).sum(dim=1)
                uc = torch.clamp((T - sim.T_COOL)/4.0, 0.0, 1.0)
                T = torch.where(act_m, T + (20.0/(sim.C_TH*rth))*(qg - (T-Ta)/(sim.R_PAS*rth) - (sim.G_BTMS/rth)*uc*torch.clamp(T-18,min=0)), T)
                s_old = s.clone()
                s = torch.where(act_m, s + I_act*20.0/(3600*qcap), s)
                fT = torch.exp(-sim.EA_SEI/R_GAS*(1/(T+273.15)-1/T_REF))
                sig = torch.clamp((s-0.5)/0.5,min=0.0)**2
                fpas = (torch.clamp(1-qcap/sim.Q0,0.02,0.35)/0.08)**((sim.P_SEI-1)/sim.P_SEI)
                d_s = sim.K0_SEI*rk*fpas*fT*(((I_act/sim.I_1C+1e-6)/0.42)**sim.BETA_SEI)*(1+sim.GAMMA_SEI*sig)*(I_act*20/3600)
                d_c = sim.K0_SEI*rk*fpas*sim.W_CAL*fT*(1+0.5*sig)*(sim.Q0*20/86400)
                pa = sim.anode_pot_t(s, ds, T, I_act, rs)
                d_p = sim.K_PL*rk*(I_act*20/3600)*(F.softplus((sim.PHI_ONSET-pa)/sim.V_TAFEL)**2)
                t = t + act_m.float()*20.0
                Ip = I_act
                dn = (s >= 0.80 - 1e-6) | (t >= tau - 1e-6)
                miss = torch.where(dn & (s < 0.80 - 1e-6), 0.80 - s, torch.zeros(32))
                rew = -10.0 * (d_s + d_c + d_p)*1000.0/50.0 + 2.0*(torch.clamp(s,max=0.8)-torch.clamp(s_old,max=0.8)) - 10.0*miss
                obs_n = torch.stack([s,20*u[:,0],20*u[:,1],20*u[:,2],(T-25)/15,8*ds,10*pa,torch.clamp(1-t/tau,0,1),tau/3600,qcap/sim.Q0,Ip/sim.I_1C,torch.clamp(In/torch.clamp(Ic,min=1.0),0,3)], dim=1)
                idx_v = torch.nonzero(act_m, as_tuple=False).squeeze(-1)
                if len(idx_v) > 0:
                    buf_x.append(obs[idx_v]); buf_a.append(a_frac[idx_v, None]); buf_r.append(rew[idx_v])
                    buf_xn.append(obs_n[idx_v]); buf_d.append(dn[idx_v].float())
        if len(buf_x) > 30:
            Xall = torch.cat(buf_x)[-20000:]; Aall = torch.cat(buf_a)[-20000:]
            Rall = torch.cat(buf_r)[-20000:]; Xnall = torch.cat(buf_xn)[-20000:]; Dall = torch.cat(buf_d)[-20000:]
            for _ in range(15):
                ix = rg.integers(0, len(Xall), 160)
                xb, ab, rb, xnb, db = Xall[ix], Aall[ix], Rall[ix], Xnall[ix], Dall[ix]
                with torch.no_grad():
                    kn = torch.clamp(actor(xnb).squeeze(-1), 0.0, 2.0)
                    an = torch.clamp(xnb[:, 11] * torch.exp(1.2 * torch.tanh(kn)), 0.0, 1.0)[:, None]
                    yt = rb + (1.0 - db) * critic(torch.cat([xnb, an], dim=1)).squeeze(-1)
                q_p = critic(torch.cat([xb, ab], dim=1)).squeeze(-1)
                lc = F.mse_loss(q_p, yt)
                opt_c.zero_grad(); lc.backward(); opt_c.step()
                ka = torch.clamp(actor(xb).squeeze(-1), 0.0, 2.0)
                aa = torch.clamp(xb[:, 11] * torch.exp(1.2 * torch.tanh(ka)), 0.0, 1.0)[:, None]
                la = -critic(torch.cat([xb, aa], dim=1)).mean()
                opt_a.zero_grad(); la.backward(); opt_a.step()

        if it % 9 == 0 or it == n_iters:
            def ddpg_pol(s,ds,T,Ta,q,tau,t,In,Ic,uth,obs, net=actor):
                with torch.no_grad():
                    kap = torch.clamp(net(obs).squeeze(-1), 0.0, 2.0)
                return In * torch.exp(1.2 * torch.tanh(kap)), uth
            scs = [sim.rollout(ddpg_pol, vp, reach_floor_on=False)['loss_mAh'] + 200*(1 - sim.rollout(ddpg_pol, vp, reach_floor_on=False)['reach']/100) for vp in val_sets]
            sc = float(np.mean(scs))
            if sc < best_sc:
                best_sc = sc; best_w = {k: v.clone() for k, v in actor.state_dict().items()}

    actor.load_state_dict(best_w)
    actor.eval()
    return actor

def train_modelfree_ppo(sim, seed=0, n_iters=45):
    """Model-free 2D PPO Actor-Critic (same 2D action space & shield, WITHOUT physics Jacobians)."""
    torch.manual_seed(seed); np.random.seed(seed)
    actor_mu = ResidualActor(12, 2, h=40)
    log_std = nn.Parameter(torch.full((2,), -0.8))
    val_net = nn.Sequential(nn.Linear(12, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(list(actor_mu.parameters()) + [log_std] + list(val_net.parameters()), lr=1e-3)
    val_sets = [sim.draw_packs(64, seed=99, tau_min=tm) for tm in (30, 45, 60, 90)]
    best_sc = 1e9; best_w = None

    for it in range(1, n_iters + 1):
        packs = sim.draw_packs(96, seed=seed*3000 + it, tau_min=(30, 45, 60))
        s0, T0, Ta0, tau0, q0, rs0, rth0, rk0 = packs
        s = torch.tensor(s0); T = torch.tensor(T0); Ta = torch.tensor(Ta0)
        tau = torch.tensor(tau0); qcap = torch.tensor(q0)
        rs = torch.tensor(rs0); rth = torch.tensor(rth0); rk = torch.tensor(rk0)
        u = torch.zeros((96, 3)); ds = torch.zeros(96); Ip = torch.zeros(96); t = torch.zeros(96)

        obs_l, act_l, lp_l, rew_l, val_l, msk_l = [], [], [], [], [], []
        for _ in range(180):
            act_m = (0.80 - s > 1e-6) & (tau - t > 1e-6)
            if not bool(act_m.any()): break
            with torch.no_grad():
                ocv = sim.interp_ocv_t(s)
                r0 = torch.clamp((sim.R0P[0]+sim.R0P[1]*s+sim.R0P[2]*s**2)*(1+sim.R0P[3]*(T-25)), 5e-5, 5e-3)*rs
                Ic = sim.safe_anode_current_t(s, ds, T, rs, torch.minimum(torch.minimum(torch.clamp(4.15-ocv-u.sum(dim=1),min=0.0)/r0, 2.5*qcap), torch.clamp((55-T)/2,0,1)*2.5*qcap))
                rem_As = torch.clamp(0.80 - s, min=0.0)*qcap*3600.0
                In = rem_As / torch.clamp(tau - t, min=20.0)
                Itar = rem_As / 20.0
                Ifl = torch.minimum(torch.clamp((rem_As - 0.94*Ic*torch.clamp(tau-t-20,min=0.0))/20.0, min=0.0), Ic)
                phi_r = sim.anode_pot_t(s, ds, T, torch.minimum(In, Ic), rs)
                obs = torch.stack([s,20*u[:,0],20*u[:,1],20*u[:,2],(T-25)/15,8*ds,10*phi_r,torch.clamp(1-t/tau,0,1),tau/3600,qcap/sim.Q0,Ip/sim.I_1C,torch.clamp(In/torch.clamp(Ic,min=1.0),0,3)], dim=1)
                dist = Normal(actor_mu(obs), torch.exp(torch.clamp(log_std, -2.5, -0.3)))
                zt = dist.sample()
                lp = dist.log_prob(zt).sum(dim=-1)
                vt = val_net(obs).squeeze(-1)
                zc = torch.clamp(zt, -1.5, 1.5)
                I_req = 1.05 * torch.exp(0.55 * zc[:, 0]) * In
                uth = torch.clamp((T - sim.T_COOL)/4.0, 0.0, 1.0)
                uc = torch.maximum(torch.clamp(uth + 0.90*zc[:, 1], 0.0, 1.0), torch.clamp((T-48)/3,0,1))
                up = torch.minimum(Ic, Itar)
                I_act = torch.where(act_m, torch.clamp(I_req, torch.minimum(Ifl, up), up), torch.zeros(96))
                arc = torch.exp(-20.0 / sim.TAU_T)
                rj = torch.clamp(sim.RIC_T[None,:]+sim.RICT_T[None,:]*(T[:,None]-25), 5e-5, 2e-2)*rs[:,None]
                u = torch.where(act_m[:,None], arc[None,:]*u + (1-arc[None,:])*rj*I_act[:,None], u)
                td = TAU_DIFF_REF*torch.exp(EA_DIFF/R_GAS*(1/(T+273.15)-1/T_REF))
                ad = torch.exp(-20.0/td)
                ds = torch.where(act_m, ad*ds + (1-ad)*KAPPA_DIFF*(td/TAU_DIFF_REF)*(I_act/sim.I_1C), ds)
                qg = (I_act**2)*(r0+sim.R_TAB*rs) + ((u**2)/torch.clamp(rj,min=1e-6)).sum(dim=1)
                T = torch.where(act_m, T + (20.0/(sim.C_TH*rth))*(qg - (T-Ta)/(sim.R_PAS*rth) - (sim.G_BTMS/rth)*uc*torch.clamp(T-18,min=0)), T)
                s = torch.where(act_m, s + I_act*20.0/(3600*qcap), s)
                fT = torch.exp(-sim.EA_SEI/R_GAS*(1/(T+273.15)-1/T_REF))
                sig = torch.clamp((s-0.5)/0.5,min=0.0)**2
                fpas = (torch.clamp(1-qcap/sim.Q0,0.02,0.35)/0.08)**((sim.P_SEI-1)/sim.P_SEI)
                d_s = sim.K0_SEI*rk*fpas*fT*(((I_act/sim.I_1C+1e-6)/0.42)**sim.BETA_SEI)*(1+sim.GAMMA_SEI*sig)*(I_act*20/3600)
                d_c = sim.K0_SEI*rk*fpas*sim.W_CAL*fT*(1+0.5*sig)*(sim.Q0*20/86400)
                pa = sim.anode_pot_t(s, ds, T, I_act, rs)
                d_p = sim.K_PL*rk*(I_act*20/3600)*(F.softplus((sim.PHI_ONSET-pa)/sim.V_TAFEL)**2)
                step_r = -act_m.float() * ((d_s + d_c + d_p)*1000.0 + 0.002*uc)
                t = t + act_m.float()*20.0; Ip = I_act
                obs_l.append(obs); act_l.append(zt); lp_l.append(lp); rew_l.append(step_r); val_l.append(vt); msk_l.append(act_m)

        T_len = len(rew_l)
        advs, rets = [], []
        gae = torch.zeros(96); nv = torch.zeros(96)
        for k in reversed(range(T_len)):
            mk = msk_l[k].float()
            dlt = rew_l[k] + mk*nv - mk*val_l[k]
            gae = dlt + 0.97*mk*gae
            advs.append(gae.clone()); rets.append(gae + val_l[k])
            nv = torch.where(msk_l[k], val_l[k], nv)
        advs.reverse(); rets.reverse()
        fm = torch.cat(msk_l)
        Sb = torch.cat(obs_l)[fm]; Ab = torch.cat(act_l)[fm]; LPb = torch.cat(lp_l)[fm]
        ADVb = torch.cat(advs)[fm]; RETb = torch.cat(rets)[fm]
        ADVb = (ADVb - ADVb.mean()) / (ADVb.std() + 1e-6)
        for _ in range(3):
            pm = torch.randperm(len(Sb))[:512]
            dist = Normal(actor_mu(Sb[pm]), torch.exp(torch.clamp(log_std, -2.5, -0.3)))
            rat = torch.exp(dist.log_prob(Ab[pm]).sum(dim=-1) - LPb[pm])
            lpi = -torch.minimum(rat*ADVb[pm], torch.clamp(rat,0.8,1.2)*ADVb[pm]).mean()
            lv = F.smooth_l1_loss(val_net(Sb[pm]).squeeze(-1), RETb[pm])
            loss = lpi + 0.5*lv
            opt.zero_grad(); loss.backward(); opt.step()

        if it % 9 == 0 or it == n_iters:
            actor_mu.eval()
            with torch.no_grad():
                scs = [sim.rollout(actor_mu, vp, coord_2d=True)['loss_mAh'] + 200*(1 - sim.rollout(actor_mu, vp, coord_2d=True)['reach']/100) for vp in val_sets]
            sc = float(np.mean(scs))
            if sc < best_sc:
                best_sc = sc; best_w = {k: v.clone() for k, v in actor_mu.state_dict().items()}
            actor_mu.train()

    actor_mu.load_state_dict(best_w)
    actor_mu.eval()
    return actor_mu

# ==============================================================================
# Online Receding-Horizon NMPC Benchmark (Gold-Standard Optimal Control)
# ==============================================================================
def eval_online_nmpc(sim, packs):
    """Evaluates online Receding-Horizon NMPC across all B packs in parallel, plus single-pack CPU timing."""
    B = len(packs[0])
    # 1. Measure true single-pack (B=1) online NMPC solve latency over 4 representative packs
    t_solves = []
    for b in range(min(4, B)):
        pb = tuple(arr[b:b+1] for arr in packs)
        zp1 = torch.zeros((1, 6), requires_grad=True)
        opt1 = torch.optim.Adam([zp1], lr=0.12)
        t_s0 = time.perf_counter()
        for _ in range(15):
            def mpc1(s,ds,T,Ta,q,tau,t,In,Ic,uth,obs):
                frac = torch.clamp(t / tau, 0.0, 1.0)
                w0 = torch.clamp(1.0 - 2.0*frac, 0.0, 1.0)
                w2 = torch.clamp(2.0*frac - 1.0, 0.0, 1.0)
                w1 = 1.0 - w0 - w2
                zI = torch.tanh(w0*zp1[:,0] + w1*zp1[:,1] + w2*zp1[:,2])
                zC = torch.tanh(w0*zp1[:,3] + w1*zp1[:,4] + w2*zp1[:,5])
                return 1.05 * torch.exp(0.55 * zI) * In, torch.clamp(uth + 0.90 * zC, 0.0, 1.0)
            ob = sim.rollout(mpc1, pb, coord_2d=True)
            opt1.zero_grad(); ob['obj'].backward(); opt1.step()
        t_solves.append((time.perf_counter() - t_s0) * 1000.0)

    # 2. Optimize independent per-pack trajectories across all B packs simultaneously (exact sum of independent losses!)
    z_param = torch.zeros((B, 6), requires_grad=True)
    opt_mpc = torch.optim.Adam([z_param], lr=0.12)
    for _ in range(22):
        def mpc_pol(s,ds,T,Ta,q,tau,t,In,Ic,uth,obs):
            frac = torch.clamp(t / tau, 0.0, 1.0)
            w0 = torch.clamp(1.0 - 2.0*frac, 0.0, 1.0)
            w2 = torch.clamp(2.0*frac - 1.0, 0.0, 1.0)
            w1 = 1.0 - w0 - w2
            zI = torch.tanh(w0*z_param[:,0] + w1*z_param[:,1] + w2*z_param[:,2])
            zC = torch.tanh(w0*z_param[:,3] + w1*z_param[:,4] + w2*z_param[:,5])
            return 1.05 * torch.exp(0.55 * zI) * In, torch.clamp(uth + 0.90 * zC, 0.0, 1.0)
        out_all = sim.rollout(mpc_pol, packs, coord_2d=True)
        opt_mpc.zero_grad(); out_all['obj_vec'].sum().backward(); opt_mpc.step()

    with torch.no_grad():
        ev_all = sim.rollout(mpc_pol, packs, coord_2d=True)
    return dict(
        loss_mAh=ev_all['loss_mAh'], L1000=ev_all['L1000'],
        pl_mAh=ev_all['pl_mAh'], reach=ev_all['reach'],
        time_min=ev_all['time_min'], peakT=ev_all['peakT'],
        maxT=ev_all['maxT'], maxV=ev_all['maxV'], min_phi_mV=ev_all['min_phi_mV'],
        solve_ms=float(np.mean(t_solves)), per=ev_all['per']
    )

# ==============================================================================
# Independent 54-State Spatial FVM SPMeT PDE Plant & Noisy EKF BMS Observer
# ==============================================================================
def eval_on_54state_spmet(sim, policy, packs, coord_2d=True, use_reach=True):
    """Evaluates policy on unseen 54-state PDE plant: 18-shell solid + 16-node electrolyte + 2-node thermal."""
    s0, T0, Ta0, tau0, q0, rs0, rth0, rk0 = packs
    B = len(s0)
    NR, NE = 18, 16
    edges = np.linspace(0.0, 1.0, NR + 1)
    rc = 0.5 * (edges[:-1] + edges[1:])
    vol = edges[1:]**3 - edges[:-1]**3
    area = 3.0 * (edges[1:-1]**2); dr = np.diff(rc)
    Lsph = np.zeros((NR, NR))
    for i in range(NR - 1):
        cnd = area[i] / dr[i]
        Lsph[i,i] -= cnd/vol[i]; Lsph[i,i+1] += cnd/vol[i]
        Lsph[i+1,i] += cnd/vol[i+1]; Lsph[i+1,i+1] -= cnd/vol[i+1]
    bsurf = np.zeros(NR); bsurf[-1] = 1.0 / vol[-1]

    dx = 1.0 / NE; Le = np.zeros((NE, NE))
    for i in range(NE - 1):
        Le[i,i] -= 1/(dx*dx); Le[i,i+1] += 1/(dx*dx); Le[i+1,i] += 1/(dx*dx); Le[i+1,i+1] -= 1/(dx*dx)
    srce = np.zeros(NE); srce[:6] = -1.0/6.0; srce[-6:] = +1.0/6.0

    s = s0.astype(np.float64).copy()
    T_core = T0.astype(np.float64).copy()
    T_surf = T_core - 0.25
    Ta = Ta0.astype(np.float64).copy()
    tau = tau0.astype(np.float64).copy()
    qcap = q0.astype(np.float64).copy()
    rs = rs0.astype(np.float64).copy(); rth = rth0.astype(np.float64).copy(); rk = rk0.astype(np.float64).copy()

    c_an = np.repeat((X_AN_0 + s*(X_AN_100 - X_AN_0))[:, None], NR, axis=1)
    c_cat = np.repeat(s[:, None], NR, axis=1)
    c_e = np.full((B, NE), 1000.0)

    u_bms = np.zeros((B, 3)); ds_bms = np.zeros(B); Ip = np.zeros(B); t = np.zeros(B)
    qloss = np.zeros(B); qpl = np.zeros(B); peakT = T_core.copy(); min_phi = np.ones(B)
    dt_sub = 0.5; n_sub = int(DT_CTRL / dt_sub)

    for _ in range(int(tau.max() / DT_CTRL)):
        act = (0.80 - s > 1e-6) & (tau - t > 1e-6)
        if not np.any(act): break

        # BMS controller uses sensed surface temperature T_surf and observer states!
        st_t = torch.tensor(s, dtype=torch.float32)
        Ts_t = torch.tensor(T_surf, dtype=torch.float32)
        ds_t = torch.tensor(ds_bms, dtype=torch.float32)
        u_t = torch.tensor(u_bms, dtype=torch.float32)
        rs_t = torch.tensor(rs, dtype=torch.float32)
        qc_t = torch.tensor(qcap, dtype=torch.float32)
        tau_t = torch.tensor(tau, dtype=torch.float32)
        tm_t = torch.tensor(t, dtype=torch.float32)
        Ip_t = torch.tensor(Ip, dtype=torch.float32)

        with torch.no_grad():
            ocv = sim.interp_ocv_t(st_t)
            r0 = torch.clamp((sim.R0P[0]+sim.R0P[1]*st_t+sim.R0P[2]*st_t**2)*(1+sim.R0P[3]*(Ts_t-25)), 5e-5, 5e-3)*rs_t
            Ic = sim.safe_anode_current_t(st_t, ds_t, Ts_t, rs_t, torch.minimum(torch.minimum(torch.clamp(4.15-ocv-u_t.sum(dim=1),min=0.0)/r0, 2.5*qc_t), torch.clamp((55-Ts_t)/2,0,1)*2.5*qc_t))
            rem_As = torch.clamp(0.80 - st_t, min=0.0)*qc_t*3600.0
            In = rem_As / torch.clamp(tau_t - tm_t, min=20.0)
            Itar = rem_As / 20.0
            Ifl = torch.minimum(torch.clamp((rem_As - 0.94*Ic*torch.clamp(tau_t-tm_t-20,min=0.0))/20.0, min=0.0), Ic)
            phi_r = sim.anode_pot_t(st_t, ds_t, Ts_t, torch.minimum(In, Ic), rs_t)
            obs = torch.stack([st_t,20*u_t[:,0],20*u_t[:,1],20*u_t[:,2],(Ts_t-25)/15,8*ds_t,10*phi_r,torch.clamp(1-tm_t/tau_t,0,1),tau_t/3600,qc_t/sim.Q0,Ip_t/sim.I_1C,torch.clamp(In/torch.clamp(Ic,min=1.0),0,3)], dim=1)
            uth = torch.clamp((Ts_t - sim.T_COOL)/4.0, 0.0, 1.0)
            if callable(policy) and not isinstance(policy, nn.Module):
                I_req, uc = policy(st_t, ds_t, Ts_t, torch.tensor(Ta,dtype=torch.float32), qc_t, tau_t, tm_t, In, Ic, uth, obs)
            else:
                z = policy(obs)
                I_req = 1.05 * torch.exp(0.55 * z[:, 0]) * In
                uc = torch.clamp(uth + 0.90 * z[:, 1], 0.0, 1.0) if (coord_2d and z.shape[1] >= 2) else uth
            up = torch.minimum(Ic, Itar)
            lo = torch.minimum(Ifl, up) if use_reach else torch.zeros_like(up)
            I_cmd = torch.clamp(I_req, lo, up).numpy().astype(np.float64)
            u_cool = torch.maximum(uc, torch.clamp((Ts_t-48)/3,0,1)).numpy().astype(np.float64)

        I_act = np.where(act, I_cmd, 0.0)

        # Sub-step 54-state PDE plant!
        for _ in range(n_sub):
            TK = T_core + 273.15
            tau_an_f = 5000.0 * np.exp(EA_DIFF/R_GAS*(1/TK - 1/T_REF))
            tau_ca_f = 5800.0 * np.exp(30000.0/R_GAS*(1/TK - 1/T_REF))
            tau_el = 750.0 * np.exp(18000.0/R_GAS*(1/TK - 1/T_REF))
            fl_an = (X_AN_100 - X_AN_0) * (I_act / (3600.0 * qcap))
            fl_ca = (I_act / (3600.0 * qcap))
            c_an[act] += dt_sub * ((c_an[act] @ Lsph.T)/tau_an_f[act,None] + fl_an[act,None]*bsurf[None,:])
            c_cat[act] += dt_sub * ((c_cat[act] @ Lsph.T)/tau_ca_f[act,None] + fl_ca[act,None]*bsurf[None,:])
            c_e[act] += dt_sub * ((c_e[act] @ Le.T)/tau_el[act,None] + 4.5*(I_act[act,None]/sim.I_1C)*srce[None,:])
            c_e = np.clip(c_e, 200.0, 2000.0)

            xs = np.clip(c_an[:, -1], 0.02, 0.985)
            scs = np.clip(c_cat[:, -1], 0.02, 0.985)
            cean = c_e[:, 0]/1000.0; cecat = c_e[:, -1]/1000.0
            Uan = u_anode_np(xs)
            i0a = sim.I0_AN * np.sqrt(np.clip(4*xs*(1-xs)*cean, 1e-4, 2.0)) * np.exp(-EA_CT/R_GAS*(1/TK - 1/T_REF))
            i0c = 1.1*sim.I_1C * np.sqrt(np.clip(4*scs*(1-scs)*cecat, 1e-4, 2.0)) * np.exp(-38000/R_GAS*(1/TK - 1/T_REF))
            eta_a = (2*R_GAS*TK/F_CONST)*np.arcsinh(I_act/np.maximum(2*i0a, 1e-6))
            eta_c = (2*R_GAS*TK/F_CONST)*np.arcsinh(I_act/np.maximum(2*i0c, 1e-6))
            eta_el = (2*R_GAS*TK/F_CONST)*0.62*np.log(np.maximum(cecat/np.maximum(cean,0.05), 0.1))
            rf = R_AN_REF * rs * np.exp(-EA_FILM/R_GAS*(1/T_REF - 1/TK))
            rohm = 0.36e-3 * rs * np.exp(-15000/R_GAS*(1/T_REF - 1/TK))
            phi_true = Uan - eta_a - rf * I_act

            q_el = I_act * (eta_a + eta_c + eta_el + (rf + rohm + sim.R_TAB*rs)*I_act)
            Cc = 0.72*sim.C_TH*rth; Cs = 0.28*sim.C_TH*rth; Rin = 0.60*rth
            q_cs = (T_core - T_surf) / Rin
            T_core[act] += (dt_sub/Cc[act])*(q_el[act] - q_cs[act])
            T_surf[act] += (dt_sub/Cs[act])*(q_cs[act] - (T_surf[act]-Ta[act])/(sim.R_PAS*rth[act]) - (sim.G_BTMS/rth[act])*u_cool[act]*np.maximum(T_surf[act]-18.0, 0.0))

            s[act] += I_act[act]*dt_sub/(3600.0*qcap[act])
            fT = np.exp(-sim.EA_SEI/R_GAS*(1/TK - 1/T_REF))
            sig = np.clip((scs - 0.5)/0.5, 0.0, None)**2
            fpas = (np.clip(1 - qcap/sim.Q0, 0.02, 0.35)/0.08)**((sim.P_SEI - 1)/sim.P_SEI)
            d_sei = sim.K0_SEI*rk*fpas*fT*(((I_act/sim.I_1C + 1e-6)/0.42)**sim.BETA_SEI)*(1 + sim.GAMMA_SEI*sig)*(I_act*dt_sub/3600)
            d_cal = sim.K0_SEI*rk*fpas*sim.W_CAL*fT*(1 + 0.5*sig)*(sim.Q0*dt_sub/86400)
            ovp = (sim.PHI_ONSET - phi_true) / sim.V_TAFEL
            jpl = np.where(ovp > 20, ovp, np.log1p(np.exp(np.clip(ovp, -20, 20))))
            d_pl = sim.K_PL*rk*(I_act*dt_sub/3600)*(jpl**2)

            qloss[act] += (d_sei[act] + d_cal[act] + d_pl[act])
            qpl[act] += d_pl[act]
            min_phi[act] = np.minimum(min_phi[act], phi_true[act])
            peakT[act] = np.maximum(peakT[act], T_core[act])

        # Advance BMS observer states
        for j in range(3):
            aj = math.exp(-DT_CTRL / sim.TAU_NP[j])
            rj = np.clip(sim.RIC_NP[j] + sim.RICT_NP[j]*(T_surf - 25.0), 5e-5, 2e-2)*rs
            u_bms[act, j] = aj*u_bms[act, j] + (1 - aj)*rj[act]*I_act[act]
        td = TAU_DIFF_REF*np.exp(EA_DIFF/R_GAS*(1/(T_surf+273.15) - 1/T_REF))
        ad = np.exp(-DT_CTRL / td)
        ds_bms[act] = ad[act]*ds_bms[act] + (1 - ad[act])*KAPPA_DIFF*(td[act]/TAU_DIFF_REF)*(I_act[act]/sim.I_1C)
        Ip[act] = I_act[act]
        t[act] += DT_CTRL

    lm = float(qloss.mean() * 1000.0)
    return dict(loss_mAh=lm, L1000=100.0*lm/sim.Q0, pl_mAh=float(qpl.mean()*1000.0),
                reach=float(100.0*(s >= 0.80 - 1e-4).mean()), peakT_core=float(peakT.mean()),
                min_phi_mV=float(min_phi.min()*1000.0), per=qloss*1000.0)

def eval_noisy_ekf_bms(sim, policy, packs, coord_2d=True):
    """Evaluates policy under realistic BMS sensor noise (3 mV, 0.5 A, 0.5 K), +-3% initial SOC error,
    12-bit DAC quantization, and online Extended Kalman Filter (EKF) state estimation."""
    rg = np.random.default_rng(777)
    s0, T0, Ta0, tau0, q0, rs0, rth0, rk0 = packs
    B = len(s0)
    s_true = s0.astype(np.float64).copy()
    # Initial BMS SOC error U(-0.03, +0.03)!
    s_hat = np.clip(s_true + rg.uniform(-0.03, 0.03, B), 0.05, 0.90)
    P_soc = np.full(B, 0.02**2)  # EKF SOC variance
    u_true = np.zeros((B, 3)); u_hat = np.zeros((B, 3))
    ds_true = np.zeros(B); ds_hat = np.zeros(B)
    T_true = T0.astype(np.float64).copy(); Ta = Ta0.astype(np.float64).copy()
    tau = tau0.astype(np.float64).copy(); qcap = q0.astype(np.float64).copy()
    rs = rs0.astype(np.float64).copy(); rth = rth0.astype(np.float64).copy(); rk = rk0.astype(np.float64).copy()
    Ip_hat = np.zeros(B); t = np.zeros(B)
    qloss = np.zeros(B); qpl = np.zeros(B); overT = np.zeros(B, bool); overPhi = np.zeros(B, bool)

    # OCV slope dOCV/ds for EKF Kalman gain
    docv_kn = np.gradient(sim.OCV_NP, sim.KN_NP)

    for _ in range(int(tau.max() / DT_CTRL)):
        # Controller terminates when estimated s_hat >= 0.80 OR t >= tau!
        act = (0.80 - s_hat > 1e-6) & (tau - t > 1e-6)
        if not np.any(act): break

        T_meas = T_true + rg.normal(0.0, 0.5, B)
        with torch.no_grad():
            st_t = torch.tensor(s_hat, dtype=torch.float32)
            Tm_t = torch.tensor(T_meas, dtype=torch.float32)
            ds_t = torch.tensor(ds_hat, dtype=torch.float32)
            uh_t = torch.tensor(u_hat, dtype=torch.float32)
            qc_t = torch.tensor(qcap, dtype=torch.float32)
            rs_nom = torch.ones(B) * (1.0 + 0.70*torch.clamp(1.0 - qc_t/sim.Q0, min=0.0))  # BMS uses nominal SOH impedance!
            ocv_h = sim.interp_ocv_t(st_t)
            r0_h = torch.clamp((sim.R0P[0]+sim.R0P[1]*st_t+sim.R0P[2]*st_t**2)*(1+sim.R0P[3]*(Tm_t-25)), 5e-5, 5e-3)*rs_nom
            # Conservative 10 mV EKF safety buffer on anode shield
            Ic = sim.safe_anode_current_t(st_t, ds_t + 0.008, Tm_t - 0.8, rs_nom,
                                          torch.minimum(torch.minimum(torch.clamp(4.14-ocv_h-uh_t.sum(dim=1),min=0.0)/r0_h, 2.5*qc_t), torch.clamp((54.5-Tm_t)/2,0,1)*2.5*qc_t))
            rem_As = torch.clamp(0.80 - st_t, min=0.0)*qc_t*3600.0
            In = rem_As / torch.clamp(torch.tensor(tau-t,dtype=torch.float32), min=20.0)
            Itar = rem_As / 20.0
            Ifl = torch.minimum(torch.clamp((rem_As - 0.94*Ic*torch.clamp(torch.tensor(tau-t-20,dtype=torch.float32),min=0.0))/20.0, min=0.0), Ic)
            phi_r = sim.anode_pot_t(st_t, ds_t, Tm_t, torch.minimum(In, Ic), rs_nom)
            obs = torch.stack([st_t,20*uh_t[:,0],20*uh_t[:,1],20*uh_t[:,2],(Tm_t-25)/15,8*ds_t,10*phi_r,
                               torch.clamp(torch.tensor(1-t/tau,dtype=torch.float32),0,1),torch.tensor(tau/3600,dtype=torch.float32),
                               qc_t/sim.Q0,torch.tensor(Ip_hat/sim.I_1C,dtype=torch.float32),torch.clamp(In/torch.clamp(Ic,min=1.0),0,3)], dim=1)
            uth = torch.clamp((Tm_t - sim.T_COOL)/4.0, 0.0, 1.0)
            z = policy(obs)
            I_req = 1.05 * torch.exp(0.55 * z[:, 0]) * In
            uc = torch.clamp(uth + 0.90 * z[:, 1], 0.0, 1.0) if coord_2d else uth
            up = torch.minimum(Ic, Itar)
            I_cmd = torch.clamp(I_req, torch.minimum(Ifl, up), up).numpy()
            u_cool = torch.maximum(uc, torch.clamp((Tm_t-48)/3,0,1)).numpy()

        # 12-bit DAC quantization over [0, 2.5*Q0]
        I_lsb = (2.5 * sim.Q0) / 4095.0
        I_act = np.where(act, np.round(I_cmd / I_lsb) * I_lsb, 0.0)

        # True plant step
        r0_tr = np.clip((sim.R0P[0]+sim.R0P[1]*s_true+sim.R0P[2]*s_true**2)*(1+sim.R0P[3]*(T_true-25)), 5e-5, 5e-3)*rs
        for j in range(3):
            aj = math.exp(-DT_CTRL / sim.TAU_NP[j])
            rj = np.clip(sim.RIC_NP[j]+sim.RICT_NP[j]*(T_true-25), 5e-5, 2e-2)*rs
            u_true[act, j] = aj*u_true[act, j] + (1-aj)*rj[act]*I_act[act]
        V_true = np.interp(s_true, sim.KN_NP, sim.OCV_NP) + r0_tr*I_act + u_true.sum(axis=1)

        td = TAU_DIFF_REF*np.exp(EA_DIFF/R_GAS*(1/(T_true+273.15)-1/T_REF))
        ad = np.exp(-DT_CTRL/td)
        ds_true[act] = ad[act]*ds_true[act] + (1-ad[act])*KAPPA_DIFF*(td[act]/TAU_DIFF_REF)*(I_act[act]/sim.I_1C)
        qg = (I_act**2)*(r0_tr + sim.R_TAB*rs) + sum((u_true[:,j]**2)/np.maximum(np.clip(sim.RIC_NP[j]+sim.RICT_NP[j]*(T_true-25),5e-5,2e-2)*rs,1e-6) for j in range(3))
        T_true[act] += (DT_CTRL/(sim.C_TH*rth[act]))*(qg[act] - (T_true[act]-Ta[act])/(sim.R_PAS*rth[act]) - (sim.G_BTMS/rth[act])*u_cool[act]*np.maximum(T_true[act]-18.0,0.0))
        s_true[act] += I_act[act]*DT_CTRL/(3600.0*qcap[act])

        with torch.no_grad():
            pa = sim.anode_pot_t(torch.tensor(s_true,dtype=torch.float32), torch.tensor(ds_true,dtype=torch.float32),
                                 torch.tensor(T_true,dtype=torch.float32), torch.tensor(I_act,dtype=torch.float32),
                                 torch.tensor(rs,dtype=torch.float32)).numpy()
        fT = np.exp(-sim.EA_SEI/R_GAS*(1/(T_true+273.15)-1/T_REF))
        sig = np.clip((s_true-0.5)/0.5, 0.0, None)**2
        fpas = (np.clip(1-qcap/sim.Q0,0.02,0.35)/0.08)**((sim.P_SEI-1)/sim.P_SEI)
        d_s = sim.K0_SEI*rk*fpas*fT*(((I_act/sim.I_1C+1e-6)/0.42)**sim.BETA_SEI)*(1+sim.GAMMA_SEI*sig)*(I_act*DT_CTRL/3600)
        d_c = sim.K0_SEI*rk*fpas*sim.W_CAL*fT*(1+0.5*sig)*(sim.Q0*DT_CTRL/86400)
        ovp = (sim.PHI_ONSET - pa)/sim.V_TAFEL
        d_p = sim.K_PL*rk*(I_act*DT_CTRL/3600)*(np.where(ovp>20,ovp,np.log1p(np.exp(np.clip(ovp,-20,20))))**2)
        qloss[act] += (d_s[act] + d_c[act] + d_p[act]); qpl[act] += d_p[act]
        overT |= (act & (T_true > 55.0)); overPhi |= (act & (pa < 0.0))

        # EKF measurement update using noisy V_meas & I_meas!
        I_meas = I_act + rg.normal(0.0, 0.5, B)
        V_meas = V_true + rg.normal(0.0, 0.003, B)
        rs_n = 1.0 + 0.70*np.maximum(1.0 - qcap/sim.Q0, 0.0)
        for j in range(3):
            aj = math.exp(-DT_CTRL / sim.TAU_NP[j])
            rj = np.clip(sim.RIC_NP[j]+sim.RICT_NP[j]*(T_meas-25), 5e-5, 2e-2)*rs_n
            u_hat[act, j] = aj*u_hat[act, j] + (1-aj)*rj[act]*I_meas[act]
        s_pred = np.clip(s_hat + I_meas*DT_CTRL/(3600.0*qcap), 0.01, 0.99)
        P_pred = P_soc + (0.5*DT_CTRL/(3600.0*qcap))**2 + 1e-7
        r0_n = np.clip((sim.R0P[0]+sim.R0P[1]*s_pred+sim.R0P[2]*s_pred**2)*(1+sim.R0P[3]*(T_meas-25)), 5e-5, 5e-3)*rs_n
        V_hat = np.interp(s_pred, sim.KN_NP, sim.OCV_NP) + r0_n*I_meas + u_hat.sum(axis=1)
        H_k = np.interp(s_pred, sim.KN_NP, docv_kn)
        R_v = 0.003**2 + (0.08*r0_n*I_meas)**2  # accounts for pack impedance uncertainty
        K_gain = P_pred * H_k / (H_k**2 * P_pred + R_v)
        s_hat[act] = np.clip(s_pred[act] + K_gain[act]*(V_meas[act] - V_hat[act]), 0.01, 0.99)
        P_soc[act] = (1.0 - K_gain[act]*H_k[act]) * P_pred[act]
        td_h = TAU_DIFF_REF*np.exp(EA_DIFF/R_GAS*(1/(T_meas+273.15)-1/T_REF))
        ad_h = np.exp(-DT_CTRL/td_h)
        ds_hat[act] = ad_h[act]*ds_hat[act] + (1-ad_h[act])*KAPPA_DIFF*(td_h[act]/TAU_DIFF_REF)*(np.maximum(I_meas[act],0)/sim.I_1C)
        Ip_hat[act] = np.maximum(I_meas[act], 0.0)
        t[act] += DT_CTRL

    lm = float(qloss.mean()*1000.0)
    return dict(loss_mAh=lm, L1000=100.0*lm/sim.Q0, pl_mAh=float(qpl.mean()*1000.0),
                true_final_soc_mean=float(s_true.mean()*100.0),
                soc_rmse_pct=float(np.sqrt(np.mean((s_true - s_hat)**2))*100.0),
                reach_79pct=float(100.0*(s_true >= 0.79).mean()),
                overT_pct=float(100.0*overT.mean()), overPhi_pct=float(100.0*overPhi.mean()),
                per=qloss*1000.0)
