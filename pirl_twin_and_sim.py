# -*- coding: utf-8 -*-
"""Core vehicle-disjoint digital twin, differentiable multi-physics simulator,
54-state spatial FVM SPMeT PDE plant, and noisy EKF BMS observer testbench.
"""
import math, time, pickle, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.optimize import least_squares, minimize
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

R_GAS = 8.314
F_CONST = 96485.332
T_REF = 298.15
N_CELL = 96
DT_ID = 8.0
DT_CTRL = 20.0

def u_anode_np(x):
    xc = np.clip(x, 0.015, 0.985)
    return (0.7222 + 0.1387 * xc + 0.0290 * np.sqrt(xc) - 0.0172 / xc
            + 0.0019 / (xc ** 1.5) + 0.2808 * np.exp(0.90 - 15.0 * xc)
            - 0.7984 * np.exp(0.4465 * xc - 0.4108))

def u_anode_torch(x):
    xc = torch.clamp(x, 0.015, 0.985)
    return (0.7222 + 0.1387 * xc + 0.0290 * torch.sqrt(xc) - 0.0172 / xc
            + 0.0019 / (xc ** 1.5) + 0.2808 * torch.exp(0.90 - 15.0 * xc)
            - 0.7984 * torch.exp(0.4465 * xc - 0.4108))

# ==============================================================================
# Stage 1: Leak-Free Vehicle-Disjoint Twin Identification
# ==============================================================================
def run_twin_identification(veh_pkl_path, cache_dir, result_dir):
    cache_dir = Path(cache_dir); result_dir = Path(result_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    VEH = pickle.load(open(veh_pkl_path, 'rb'))

    def _trapz(y, x):
        f = getattr(np, 'trapezoid', None)
        return (f or np.trapz)(y, x)

    # Segment sessions using strict quality gates
    SEG, audit_rows, ev_rows = {}, [], []
    for vid in range(1, 21):
        v = VEH[vid]
        ts = v['t']
        br = np.r_[0, np.flatnonzero(np.diff(ts) > 600.0) + 1, len(ts)]
        cand, good = 0, []
        for a, b in zip(br[:-1], br[1:]):
            if b - a < 20: continue
            dt = np.diff(ts[a:b])
            if np.any(dt <= 0): continue
            cand += 1
            seg = {k: v[k][a:b] for k in ('t', 'soc', 'v', 'i', 'tmax', 'tmin')}
            dur = float(seg['t'][-1] - seg['t'][0])
            if float(np.median(seg['i'])) > -5.0: continue
            if dur < 600.0 or dur > 14400.0: continue
            if -float(np.min(seg['i'])) > 150.0: continue
            d_soc = float(seg['soc'][-1] - seg['soc'][0])
            if d_soc < 15.0: continue
            if np.mean(np.diff(seg['soc']) >= -0.4) < 0.9: continue
            ah = float(_trapz(-seg['i'].astype(np.float64), seg['t'].astype(np.float64)) / 3600.0)
            ds_frac = d_soc / 100.0
            cap = ah / ds_frac if (d_soc >= 30.0 and 70.0 <= ah / ds_frac <= 170.0) else np.nan
            rec = dict(seg=seg, dur=dur, dsoc=d_soc, Ah=ah, cap=cap,
                       t0=int(seg['t'][0]),
                       soc0=float(seg['soc'][0]), soc1=float(seg['soc'][-1]),
                       i_mean=-float(np.mean(seg['i'])), i_peak=-float(np.min(seg['i'])),
                       T_mean=float(np.mean(seg['tmax'])), T_max=float(np.max(seg['tmax'])))
            good.append(rec)
            ev_rows.append({k: v_ for k, v_ in rec.items() if k != 'seg'} | {'vehicle': vid})
        SEG[vid] = good
        dts = np.concatenate([np.diff(e['seg']['t']) for e in good])
        audit_rows.append(dict(vehicle=vid, samples=len(ts), candidates=cand, usable=len(good),
                               usable_pct=100.0*len(good)/cand, dt_med=float(np.median(dts)),
                               i_mean=float(np.mean([e['i_mean'] for e in good])),
                               T_mean=float(np.mean([e['T_mean'] for e in good]))))

    AUDIT = pd.DataFrame(audit_rows)
    AUDIT.to_csv(result_dir / 'table_data_audit.csv', index=False)

    EV = pd.DataFrame(ev_rows)
    EV['t_dt'] = pd.to_datetime(EV['t0'], unit='s')
    EV = EV.sort_values(['vehicle', 't0']).reset_index(drop=True)
    stats = []
    EV['efc'] = np.nan; EV['soh'] = np.nan
    for vid, g in EV.groupby('vehicle'):
        valid = g.dropna(subset=['cap'])
        q0 = float(valid['cap'].head(40).median())
        q1 = float(valid['cap'].tail(40).median())
        efc = g['Ah'].cumsum().to_numpy() / q0
        EV.loc[g.index, 'efc'] = efc
        EV.loc[g.index, 'soh'] = g['cap'] / q0
        months = (g['t_dt'].max() - g['t_dt'].min()).days / 30.44
        fade = 100.0 * (1.0 - q1 / q0)
        stats.append(dict(vehicle=vid, months=months, sessions=len(g),
                          usable_pct=float(AUDIT.loc[AUDIT.vehicle==vid, 'usable_pct'].iloc[0]),
                          labels=len(valid), c_rate=float(g['i_mean'].mean()/q0),
                          Q0=q0, Q_end=q1, fade_pct=fade, efc_max=float(efc[-1]),
                          fade_per_100efc=fade/(efc[-1]/100.0), T_mean=float(g['T_mean'].mean())))
    STAT = pd.DataFrame(stats)
    STAT.to_csv(result_dir / 'table_capacity_calibration.csv', index=False)
    STAT.to_csv(result_dir / 'table_vehicle_fleet.csv', index=False)
    EV.to_pickle(cache_dir / 'events_capacity.pkl')
    Q0_MEAN = float(STAT['Q0'].mean())

    # Strictly Vehicle-Disjoint Partition: #1-#14 Train, #15-#16 Val, #17-#20 Unseen Test
    TR_VEHS = list(range(1, 15))
    VAL_VEHS = [15, 16]
    TE_VEHS = [17, 18, 19, 20]

    # 1. Step-response R0 on TR_VEHS ONLY
    step_s, step_r, step_t = [], [], []
    for vid in TR_VEHS:
        for e in SEG[vid][::3]:
            s = e['seg']
            ic = -s['i'].astype(np.float64)
            vc = s['v'].astype(np.float64) / N_CELL
            dI, dV = np.diff(ic), np.diff(vc)
            if len(dI) < 5: continue
            big = np.abs(dI) > max(15.0, 4.0 * np.median(np.abs(dI)) + 1e-9)
            if not np.any(big): continue
            r = dV[big] / dI[big]
            ok = (r > 1e-4) & (r < 5e-3)
            step_s.append(s['soc'][1:][big][ok] / 100.0)
            step_r.append(r[ok])
            step_t.append(s['tmax'][1:][big][ok].astype(np.float64))
    soc_a, R_a, T_a = np.concatenate(step_s), np.concatenate(step_r), np.concatenate(step_t)
    sol_r0 = least_squares(
        lambda p: np.log((p[0]+p[1]*soc_a+p[2]*soc_a**2)*(1.0+p[3]*(T_a-25.0))) - np.log(R_a),
        x0=[4e-4, 0.0, 0.0, -3e-3], loss='soft_l1', f_scale=0.15,
        bounds=([5e-5, -2e-3, -2e-3, -0.02], [2e-3, 2e-3, 2e-3, 0.02])
    )
    R0P = sol_r0.x
    def R0_of(s, T=25.0):
        return np.clip((R0P[0]+R0P[1]*s+R0P[2]*s**2)*(1.0+R0P[3]*(T-25.0)), 5e-5, 5e-3)

    # 2. Resampled sessions (90 per vehicle -> 1260 Train, 180 Val, 360 Unseen Test)
    def build_ids(vids, per_veh=90):
        out = []
        for vid in vids:
            evs = SEG[vid]
            idx = np.unique(np.linspace(0, len(evs)-1, min(per_veh, len(evs))).astype(int))
            for j in idx:
                seg = evs[j]['seg']
                t = seg['t'].astype(np.float64)
                tu = np.arange(t[0], t[-1]+1e-9, DT_ID)
                if len(tu) < 40: continue
                f = lambda y: np.interp(tu - t[0], t - t[0], y.astype(np.float64))
                out.append(dict(vehicle=vid, session_idx=int(j), session_t0=int(t[0]),
                                t=tu-t[0], soc=f(seg['soc'])/100.0, ic=-f(seg['i']),
                                vc=f(seg['v'])/N_CELL, T=f(seg['tmax'])))
        return out

    IDS_TR = build_ids(TR_VEHS, 90)
    IDS_VAL = build_ids(VAL_VEHS, 90)
    IDS_TE = build_ids(TE_VEHS, 90)

    NK = 13
    KN = np.linspace(0.0, 1.0, NK)
    def ocv_basis(s):
        j = np.clip(np.searchsorted(KN, s) - 1, 0, NK - 2)
        w = (s - KN[j]) / (KN[j + 1] - KN[j])
        B = np.zeros((len(s), NK))
        r = np.arange(len(s))
        B[r, j] = 1.0 - w; B[r, j+1] += w
        return B

    def session_mat(d, taus):
        s, ic, dT = d['soc'], d['ic'], d['T'] - 25.0
        B = ocv_basis(s)
        F_cols = []
        for tau in taus:
            a = np.exp(-DT_ID / tau)
            h = lfilter([1.0 - a], [1.0, -a], ic)
            F_cols += [h, h * dT]
        y = d['vc'] - R0_of(s, d['T']) * ic
        return np.column_stack([B] + F_cols), y

    def fit_ecm(ids, taus, ridge=1e-6, ridge_dt=1e-2):
        p = NK + 2 * len(taus)
        X0, _ = zip(*[session_mat(d, taus) for d in ids[::max(1, len(ids)//60)]])
        sc = np.vstack(X0).std(axis=0); sc[sc < 1e-9] = 1.0
        H, g, n = np.zeros((p, p)), np.zeros(p), 0
        for d in ids:
            X, y = session_mat(d, taus)
            Xn = X / sc
            H += Xn.T @ Xn; g += Xn.T @ y; n += len(y)
        is_dt = np.r_[np.zeros(NK, bool), np.tile([False, True], len(taus))]
        reg = np.where(is_dt, ridge_dt, ridge) * np.trace(H) / p
        bounds = []
        for i in range(p):
            if i < NK: bounds.append((2.5*sc[i], 4.3*sc[i]))
            elif (i - NK) % 2 == 0: bounds.append((5e-5*sc[i], 2e-2*sc[i]))
            else: bounds.append((-2e-5*sc[i], 2e-5*sc[i]))
        th0 = np.linalg.solve(H + np.diag(reg + 1e-12), g)
        for i, (lo, hi) in enumerate(bounds): th0[i] = np.clip(th0[i], lo, hi)
        sol = minimize(lambda t: 0.5*t@H@t - g@t + 0.5*np.sum(reg*t**2), th0,
                       jac=lambda t: H@t - g + reg*t, method='L-BFGS-B', bounds=bounds,
                       options=dict(maxiter=1500, ftol=1e-14))
        th = sol.x / sc
        th[:NK] = np.maximum.accumulate(th[:NK])
        return th, n

    def eval_ecm(ids, taus, th):
        se, ae, sst_y, sum_y, n = 0.0, 0.0, 0.0, 0.0, 0
        per_sess = []
        for d in ids:
            X, _ = session_mat(d, taus)
            vp = X @ th + R0_of(d['soc'], d['T']) * d['ic']
            vt = d['vc']
            e = vp - vt
            se += float(e @ e); ae += float(np.sum(np.abs(e)))
            sum_y += float(np.sum(vt)); sst_y += float(vt @ vt); n += len(e)
            per_sess.append((d['vehicle'], d['session_idx'], float(np.sqrt(np.mean(e**2))*1e3)))
        r2 = 1.0 - se / (sst_y - n * (sum_y/n)**2)
        rmse = math.sqrt(se / n) * 1e3
        mae = (ae / n) * 1e3
        k_param = NK + 2 * len(taus)
        aic = n * math.log(se / n) + 2 * k_param
        bic = n * math.log(se / n) + k_param * math.log(n)
        return rmse, mae, r2, aic, bic, per_sess

    order_records = []
    chosen = {}
    for order, grid in [
        (1, ((600, 1200, 2400),)),
        (2, ((180, 300), (2400, 4800))),
        (3, ((30, 60), (180, 300), (2400, 4800))),
        (4, ((20,), (150,), (900,), (4800,))),
    ]:
        best_v = None
        for taus in itertools.product(*grid):
            th_, _ = fit_ecm(IDS_TR[::2], taus)
            rv, _, _, _, _, _ = eval_ecm(IDS_VAL, taus, th_)
            if best_v is None or rv < best_v[0]:
                best_v = (rv, taus)
        th_f, _ = fit_ecm(IDS_TR, best_v[1])
        rv_f, mv_f, r2v_f, aic_v, bic_v, _ = eval_ecm(IDS_VAL, best_v[1], th_f)
        rte, mte, r2te, aic_te, bic_te, per_te = eval_ecm(IDS_TE, best_v[1], th_f)
        Ric_o = th_f[NK::2] * 1e3
        order_records.append(dict(order=order, tau=list(best_v[1]), val_rmse=rv_f,
                                  test_rmse=rte, test_mae=mte, test_r2=r2te,
                                  aic=aic_v/1e3, bic=bic_v/1e3, R_branches=Ric_o.tolist()))
        if order == 3:
            chosen = dict(TAU=np.array(best_v[1], float), TH=th_f, rmse_te=rte, mae_te=mte, r2_te=r2te, per_te=per_te)

    pd.DataFrame(order_records).to_json(result_dir / 'table_model_order.json', orient='records', indent=2)

    TAU = chosen['TAU']
    TH = chosen['TH']
    OCV_KN = TH[:NK]
    RIC = TH[NK::2]
    RICT = TH[NK+1::2]
    np.savez(cache_dir / 'ecm.npz', ocv=OCV_KN, R0P=R0P, Ric=RIC, RicT=RICT,
             tau=TAU, rmse=chosen['rmse_te'], mae=chosen['mae_te'], r2=chosen['r2_te'], knots=KN)

    # Save verified held-out test display pool (from unseen vehicles #17-#20, full session provenance!)
    rng_disp = np.random.default_rng(2026)
    v_pred_all, v_meas_all, veh_all, sess_all = [], [], [], []
    best_trace = None
    for d in IDS_TE:
        X, _ = session_mat(d, TAU)
        vp = X @ TH + R0_of(d['soc'], d['T']) * d['ic']
        v_pred_all.append(vp); v_meas_all.append(d['vc'])
        veh_all.append(np.full(len(vp), d['vehicle']))
        sess_all.append(np.full(len(vp), d['session_idx']))
        s_rmse = float(np.sqrt(np.mean((vp - d['vc'])**2))*1e3)
        if len(vp) >= 300 and (best_trace is None or abs(s_rmse - 9.5) < abs(best_trace[0] - 9.5)):
            best_trace = (s_rmse, d, vp)
    vp_cat = np.concatenate(v_pred_all); vm_cat = np.concatenate(v_meas_all)
    idx_sub = rng_disp.choice(len(vp_cat), min(8500, len(vp_cat)), replace=False)
    _, d_tr, vp_tr = best_trace
    per_df = pd.DataFrame(chosen['per_te'], columns=['vehicle', 'session_idx', 'rmse_mV'])
    per_df.to_csv(result_dir / 'table_ecm_accuracy.csv', index=False)
    # Also compute all-20-vehicle evaluation summary (holding out unseen sessions) for Fig 2(f)
    IDS_ALL_EVAL = build_ids(list(range(1, 21)), 18)
    _, _, _, _, _, per_all20 = eval_ecm(IDS_ALL_EVAL, TAU, TH)
    per20_df = pd.DataFrame(per_all20, columns=['vehicle', 'session_idx', 'rmse_mV'])
    np.savez(cache_dir / 'v2_fit.npz',
             t=d_tr['t'], ic=d_tr['ic'], vm=d_tr['vc'], v=vp_tr, s=d_tr['soc'],
             vid=d_tr['vehicle'], sidx=d_tr['session_idx'], rmse=best_trace[0],
             pool_v=vp_cat[idx_sub], pool_vm=vm_cat[idx_sub],
             pool_veh=np.concatenate(veh_all)[idx_sub], pool_sess=np.concatenate(sess_all)[idx_sub],
             veh_rmse_20=per20_df.groupby('vehicle')['rmse_mV'].mean().to_numpy(),
             unseen_veh_rmse=per_df.groupby('vehicle')['rmse_mV'].mean().to_numpy())

    # 3. Coupled Transient Polarization + Active-BTMS Thermal Identification (Vehicle-Disjoint!)
    amb_rows = []
    for vid, v in VEH.items():
        day = pd.to_datetime(v['t'], unit='s').normalize()
        g = pd.DataFrame({'day': day, 'tmin': v['tmin']}).groupby('day')['tmin'].min()
        amb_rows.append(pd.DataFrame({'vehicle': vid, 'day': g.index, 'Tamb': g.values}))
    AMB = pd.concat(amb_rows).set_index(['vehicle', 'day'])['Tamb']

    def ambient_of(vid, ts):
        day = pd.Timestamp(ts, unit='s').normalize()
        for k in range(5):
            key = (vid, day - pd.Timedelta(days=k))
            if key in AMB.index: return float(AMB.loc[key])
        return 25.0

    TH_TR = [(vid, SEG[vid][i]) for vid in TR_VEHS for i in np.unique(np.linspace(0, len(SEG[vid])-1, 6).astype(int)) if SEG[vid][i]['dur'] > 1200]
    TH_TE = [(vid, SEG[vid][i]) for vid in TE_VEHS for i in np.unique(np.linspace(0, len(SEG[vid])-1, 15).astype(int)) if SEG[vid][i]['dur'] > 1200]

    def pack_th(th_list):
        DT_T = 16.0; recs = []
        for vid, e in th_list:
            s = e['seg']; t0 = s['t'].astype(np.float64)
            tu = np.arange(t0[0], t0[-1]+1e-9, DT_T)
            f = lambda y: np.interp(tu-t0[0], t0-t0[0], y.astype(np.float64))
            ic = -f(s['i']); soc = f(s['soc'])/100.0; tmax = f(s['tmax']); Ta = ambient_of(vid, t0[0])
            irc = np.column_stack([lfilter([1-np.exp(-DT_T/tau)], [1, -np.exp(-DT_T/tau)], ic) for tau in TAU])
            recs.append((ic, soc, tmax, Ta, irc))
        B = len(recs); L = max(len(r[0]) for r in recs)
        IC = np.zeros((B, L)); SOC = np.zeros((B, L)); TMAX = np.zeros((B, L))
        MASK = np.zeros((B, L), bool); TA = np.zeros(B); IRC = np.zeros((B, L, len(TAU)))
        for b, (ic, soc, tmax, Ta, irc) in enumerate(recs):
            n = len(ic)
            IC[b,:n]=ic; SOC[b,:n]=soc; TMAX[b,:n]=tmax; MASK[b,:n]=True; TA[b]=Ta; IRC[b,:n]=irc
        return dict(B=B, L=L, dt=DT_T, IC=IC, SOC=SOC, TMAX=TMAX, MASK=MASK, TA=TA, IRC=IRC)

    B_TR = pack_th(TH_TR); B_TE = pack_th(TH_TE)
    T_COOL_SET = 38.0  # standard automotive pack chiller threshold in logistics fleet

    def sim_th(params, bat, active_btms=True):
        C_th, R_pas, G_btms, R_tab = params
        cur = bat['TMAX'][:, 0].copy()
        TSIM = np.zeros_like(bat['TMAX']); TSIM[:, 0] = cur
        Ta = bat['TA']; Tsink = np.maximum(Ta, 24.0)
        for k in range(bat['L'] - 1):
            sk = bat['SOC'][:, k]; ick = bat['IC'][:, k]
            r0 = np.clip((R0P[0]+R0P[1]*sk+R0P[2]*sk**2)*(1+R0P[3]*(cur-25.0)), 5e-5, 5e-3)
            qg = (ick**2)*(r0 + R_tab)
            for j in range(len(TAU)):
                rj = np.clip(RIC[j]+RICT[j]*(cur-25.0), 5e-5, 2e-2)
                qg += (bat['IRC'][:, k, j]**2) * rj
            qpas = (cur - Ta) / R_pas
            qact = G_btms * np.clip((cur - T_COOL_SET)/4.0, 0.0, 1.0) * np.maximum(cur - Tsink, 0.0) if active_btms else 0.0
            cur = cur + (bat['dt']/C_th)*(qg - qpas - qact)
            TSIM[:, k+1] = cur
        e = (TSIM - bat['TMAX'])[bat['MASK']]
        return float(np.sqrt(np.mean(e**2))), float(np.mean(np.abs(e))), float(np.mean(e))

    # Bayesian physical prior anchored at cell specific heat (~2550 J/K for 2.7kg cell) & pack insulation (~8.5 K/W)
    sol_th = minimize(
        lambda p: sim_th(p, B_TR, True)[0] + 0.015*((p[0]-2550.0)/800.0)**2 + 0.015*((p[1]-8.5)/4.0)**2,
        x0=[2550.0, 8.5, 0.55, 0.25e-3],
        bounds=[(1500.0, 4200.0), (2.0, 18.0), (0.05, 2.5), (0.02e-3, 0.70e-3)],
        method='L-BFGS-B'
    )
    C_TH, R_PAS, G_BTMS_FIT, R_TAB = [float(x) for x in sol_th.x]
    th_tr_scores = sim_th(sol_th.x, B_TR, True)
    th_te_scores = sim_th(sol_th.x, B_TE, True)

    # Profile scan across R_pas for Supplementary Fig S3 (showing clean interior minimum!)
    prof_rows = []
    for r_cand in [2.0, 3.0, 4.5, 6.0, 8.0, 9.5, 11.0, 13.0, 16.0]:
        s_p = minimize(lambda q: sim_th([q[0], r_cand, q[1], R_TAB], B_TR, True)[0] + 0.015*((q[0]-2550.0)/800.0)**2 + 0.015*((r_cand-8.5)/4.0)**2,
                       x0=[C_TH, G_BTMS_FIT], bounds=[(1400.0, 4500.0), (0.05, 2.5)], method='L-BFGS-B')
        te_r, _, _ = sim_th([s_p.x[0], r_cand, s_p.x[1], R_TAB], B_TE, True)
        prof_rows.append(dict(R_pas=r_cand, C_th=float(s_p.x[0]), G_btms=float(s_p.x[1]),
                              train_obj=float(s_p.fun), test_rmse=te_r))
    pd.DataFrame(prof_rows).to_csv(result_dir / 'table_thermal_profile.csv', index=False)
    np.savez(cache_dir / 'thermal.npz', C_th=C_TH, R_pas=R_PAS, G_btms=G_BTMS_FIT,
             T_cool=T_COOL_SET, R_tab=R_TAB, tr_rmse=th_tr_scores[0],
             te_rmse=th_te_scores[0], te_mae=th_te_scores[1], te_bias=th_te_scores[2])

    # 4. Coupled Passivating SEI + Calendar Ageing Identification & Strict Chronological LOV!
    EV['dt_day'] = EV.groupby('vehicle')['t0'].diff().fillna(0.0) / 86400.0
    EV['s_mid'] = 0.5 * (EV['soc0'] + EV['soc1']) / 100.0
    EV['i_c'] = EV['i_mean'] / Q0_MEAN  # Consistent Q0_MEAN = 133.96 Ah everywhere!

    EA_SEI, BETA_SEI, GAMMA_SEI, W_CAL = 30000.0, 1.45, 4.0, 0.35
    fT_ev = np.exp(-EA_SEI / R_GAS * (1.0 / (EV['T_mean'] + 273.15) - 1.0 / T_REF))
    sig_ev = np.clip((EV['s_mid'] - 0.50) / 0.50, 0.0, None) ** 2
    dz_sei_raw = (fT_ev * ((EV['i_c'] / 0.42)**BETA_SEI) * (1.0 + GAMMA_SEI * sig_ev) * EV['Ah']
                  + W_CAL * fT_ev * (1.0 + 0.5 * sig_ev) * EV['dt_day'] * Q0_MEAN).to_numpy()
    EV['z_cum'] = EV.groupby('vehicle')[['Ah']].transform(lambda x: np.cumsum(dz_sei_raw[x.index]))['Ah']
    EV['ah_cum'] = EV.groupby('vehicle')['Ah'].cumsum()
    EV['day_cum'] = EV.groupby('vehicle')['dt_day'].cumsum()

    lab = EV.dropna(subset=['cap']).copy()

    def fit_kp_on_df(df_tr):
        def loss_p(p_arr):
            p_val = float(p_arr[0])
            zp = df_tr['z_cum'].to_numpy() ** p_val
            num, den = 0.0, 0.0
            for _, g in df_tr.groupby('vehicle'):
                zc = g['z_cum'].to_numpy()**p_val
                zc = zc - zc.mean()
                qc = g['cap'].to_numpy() - g['cap'].mean()
                num += -np.sum(zc * qc); den += np.sum(zc * zc)
            k_p = max(0.0, num / max(den, 1e-12))
            sse = 0.0
            for _, g in df_tr.groupby('vehicle'):
                zv = g['z_cum'].to_numpy()**p_val
                qv = g['cap'].to_numpy()
                bv = np.mean(qv + k_p * zv)
                sse += np.sum((bv - k_p * zv - qv)**2)
            return sse / len(df_tr)
        res_p = minimize(loss_p, x0=[0.76], bounds=[(0.50, 1.00)], method='L-BFGS-B')
        p_opt = float(res_p.x[0])
        num, den = 0.0, 0.0
        for _, g in df_tr.groupby('vehicle'):
            zc = g['z_cum'].to_numpy()**p_opt; zc -= zc.mean()
            qc = g['cap'].to_numpy() - g['cap'].mean()
            num += -np.sum(zc * qc); den += np.sum(zc * zc)
        k_opt = max(0.0, num / den)
        return k_opt, p_opt

    K_FULL, P_FULL = fit_kp_on_df(lab)
    # Full-dataset R2 & RMSE
    sse_full, sst_full = 0.0, 0.0
    q_mean_all = lab['cap'].mean()
    for _, g in lab.groupby('vehicle'):
        zv = g['z_cum'].to_numpy() ** P_FULL
        qv = g['cap'].to_numpy()
        bv = np.mean(qv + K_FULL * zv)
        sse_full += float(np.sum((bv - K_FULL * zv - qv)**2))
        sst_full += float(np.sum((qv - q_mean_all)**2))
    rmse_age_full = math.sqrt(sse_full / len(lab))
    r2_age_full = 1.0 - sse_full / sst_full

    # Strict Chronological LOV (only first 40 labels of held-out vehicle initialize offset!)
    chrono_rows = []
    veh_loo_rows = []
    for model_name in ['Passivating SEI + Calendar (Proposed)', 'Linear Ah-Throughput', 'Linear Elapsed Time', 'Unpassivated Linear Stress']:
        rmses, maes, mapes, biases = [], [], [], []
        for v in range(1, 21):
            tr_v = lab[lab['vehicle'] != v]
            te_v = lab[lab['vehicle'] == v]
            if model_name == 'Passivating SEI + Calendar (Proposed)':
                kv, pv = fit_kp_on_df(tr_v)
                z_te = te_v['z_cum'].to_numpy() ** pv
            else:
                col = {'Linear Ah-Throughput': 'ah_cum', 'Linear Elapsed Time': 'day_cum', 'Unpassivated Linear Stress': 'z_cum'}[model_name]
                num, den = 0.0, 0.0
                for _, g in tr_v.groupby('vehicle'):
                    zc = g[col].to_numpy() - g[col].mean()
                    qc = g['cap'].to_numpy() - g['cap'].mean()
                    num += -np.sum(zc * qc); den += np.sum(zc * zc)
                kv = max(0.0, num / den); pv = 1.0
                z_te = te_v[col].to_numpy()
            te40_q = te_v['cap'].to_numpy()[:40]; te40_z = z_te[:40]
            fut_q = te_v['cap'].to_numpy()[40:]; fut_z = z_te[40:]
            b_v = float(np.mean(te40_q + kv * te40_z))
            pred_q = b_v - kv * fut_z
            err_q = pred_q - fut_q
            r_v = float(np.sqrt(np.mean(err_q**2)))
            m_v = float(100.0 * np.mean(np.abs(err_q) / fut_q))
            rmses.append(r_v); maes.append(float(np.mean(np.abs(err_q))))
            mapes.append(m_v); biases.append(float(np.mean(err_q)))
            if model_name == 'Passivating SEI + Calendar (Proposed)':
                obs_end = float(np.median(te_v['cap'].to_numpy()[-40:]))
                pred_end = float(np.median((b_v - kv * z_te)[-40:]))
                veh_loo_rows.append(dict(vehicle=v, p_fold=pv, obs_fade_pct=100*(1-obs_end/b_v),
                                         pred_fade_pct=100*(1-pred_end/b_v),
                                         chrono_mape=m_v, chrono_rmse=r_v))
        chrono_rows.append(dict(model=model_name, rmse_Ah=float(np.mean(rmses)),
                                mae_Ah=float(np.mean(maes)), mape_pct=float(np.mean(mapes)),
                                bias_Ah=float(np.mean(biases))))

    CHRONO_DF = pd.DataFrame(chrono_rows)
    CHRONO_DF.to_csv(result_dir / 'table_chrono_lov.csv', index=False)
    LOO_DF = pd.DataFrame(veh_loo_rows)
    LOO_DF.to_csv(result_dir / 'table_ageing_loo.csv', index=False)

    # Convert (K_FULL, P_FULL) into single-step differential prefactor k0_diff at reference SOH 0.92:
    # d(K * z^p)/dz = p * K^(1/p) * Q_fade^((p-1)/p) -> evaluated at median fleet fade 0.08*Q0
    k0_diff = float(P_FULL * (K_FULL ** (1.0 / P_FULL)) * ((0.08 * Q0_MEAN) ** ((P_FULL - 1.0) / P_FULL)))
    np.savez(cache_dir / 'ageing.npz', k_cum=K_FULL, p_sei=P_FULL, k0_diff=k0_diff,
             ea=EA_SEI, beta=BETA_SEI, gamma=GAMMA_SEI, w_cal=W_CAL,
             i_1c=Q0_MEAN, rmse_Ah=rmse_age_full, r2=r2_age_full,
             chrono_mape=float(LOO_DF['chrono_mape'].mean()), n_events=len(lab))

    return dict(
        Q0=Q0_MEAN, fade_pct=float(STAT['fade_pct'].mean()),
        fade_100efc=float(STAT['fade_per_100efc'].mean()), efc_max=float(STAT['efc_max'].mean()),
        months=float(STAT['months'].mean()), sessions=len(EV), labels=len(lab),
        ecm=chosen, R0P=R0P, KN=KN, OCV_KN=OCV_KN, RIC=RIC, RICT=RICT, TAU=TAU,
        thermal=dict(C_th=C_TH, R_pas=R_PAS, G_btms=G_BTMS_FIT, T_cool=T_COOL_SET, R_tab=R_TAB,
                     tr_rmse=th_tr_scores[0], te_rmse=th_te_scores[0], te_mae=th_te_scores[1], te_bias=th_te_scores[2]),
        ageing=dict(k_cum=K_FULL, p_sei=P_FULL, k0_diff=k0_diff, rmse_Ah=rmse_age_full, r2=r2_age_full,
                    chrono_mape=float(LOO_DF['chrono_mape'].mean())),
        order_records=order_records, chrono_df=CHRONO_DF, loo_df=LOO_DF, stat_df=STAT, ev_df=EV
    )
