# -*- coding: utf-8 -*-
"""Fig. 2 -- the ageing law the reward is built from."""
import os, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import figstyle as fs
from figstyle import C, INK, SUB, MUTED, LIGHT

R = os.path.dirname(os.path.abspath(__file__))
fs.setup()

ev = pickle.load(open(os.path.join(R, 'cache/events_capacity.pkl'), 'rb'))
ag = np.load(os.path.join(R, 'cache/ageing.npz'))

ev = ev[ev['cap'].notna()].copy()
ev['soh'] = ev['cap'] / 134.0
ev = ev[(ev['soh'] > 0.70) & (ev['soh'] < 1.10)]

# ----------------------------------------------------------------- fig 07
k0, ea, beta, gamma, s0 = (float(ag[k]) for k in ('k0', 'ea', 'beta', 'gamma', 's0'))
ea = ea / 1000.0 if ea > 1000 else ea
RG, TREF = 8.314, 298.15

T = np.linspace(15, 50, 240)
It = np.linspace(0.2, 2.6, 240)
TT, II = np.meshgrid(T, It)
F = np.exp(-ea * 1000 / RG * (1 / (TT + 273.15) - 1 / TREF)) * II ** beta

fig = plt.figure(figsize=(fs.FIG_W, 2.24), layout='constrained')
gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.05, 0.62])

axA = fig.add_subplot(gs[0])
levels = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
axA.contourf(TT, II, F, levels=np.r_[0, levels, 12], cmap='BuPu', alpha=0.82, extend='max')
cl_hi = axA.contour(TT, II, F, levels=[2.0, 3.0, 4.0, 6.0], colors='white',
                    linewidths=0.55, alpha=0.95)
cl_lo = axA.contour(TT, II, F, levels=[1.0, 1.5], colors='#2F2A3A',
                    linewidths=0.5, alpha=0.55)
axA.clabel(cl_hi, fmt=lambda v: f'{v:g}×', fontsize=5.4, inline_spacing=2)
axA.clabel(cl_lo, fmt=lambda v: f'{v:g}×', fontsize=5.4, inline_spacing=2)
axA.add_patch(Rectangle((30, 0.30), 10, 0.22, fill=False, ec=INK, lw=0.6,
                        hatch='////', zorder=5))
axA.annotate('fleet', xy=(40.3, 0.42), xytext=(44.0, 0.42), fontsize=6.0, color=INK,
             ha='left', va='center',
             arrowprops=dict(arrowstyle='-', lw=0.5, color=INK, shrinkA=2, shrinkB=1))
axA.set_xlabel('pack temperature (°C)')
axA.set_ylabel(r'charge rate  $\tilde{I}$  (1C)')
axA.set_xlim(15, 50)
axA.set_ylim(0.2, 2.6)
fs.panel(axA, 'a')

axB = fig.add_subplot(gs[1])
ramp = plt.cm.BuPu(np.linspace(0.45, 0.95, 6))
for col, Tk in zip(ramp, [20, 25, 30, 35, 40, 45]):
    f = np.exp(-ea * 1000 / RG * (1 / (Tk + 273.15) - 1 / TREF)) * It ** beta
    axB.plot(It, f, color=col, lw=1.0, zorder=3)
    axB.text(2.66, f[-1], f'{Tk}', color=col, fontsize=5.9, va='center', ha='left')
axB.axhline(1.0, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=1)
axB.axvspan(0.30, 0.52, color=INK, alpha=0.07, lw=0, zorder=0)
axB.set_xlabel(r'charge rate  $\tilde{I}$  (1C)')
axB.set_ylabel('relative ageing rate  (–)')
axB.set_xlim(0.2, 3.15)
axB.set_ylim(0, 10.4)
axB.set_yticks([0, 2, 4, 6, 8])
fs.panel(axB, 'b')
axB.text(0.41, 10.25, 'fleet', fontsize=5.8, color=SUB, ha='center', va='top')
axB.text(2.66, 10.25, 'T (°C)', fontsize=5.8, color=SUB, ha='left', va='top')

axC = fig.add_subplot(gs[2])
s_lo, s_hi = ev['soc0'].values / 100.0, ev['soc1'].values / 100.0
sig = np.array([np.mean(np.clip((np.linspace(a, b, 24) - s0) / (1 - s0), 0, None) ** 2)
                for a, b in zip(s_lo, s_hi)])
rate = np.exp(-ea * 1000 / RG * (1 / (ev['T_mean'].values + 273.15) - 1 / TREF)) \
       * (ev['i_mean'].values / 134.0) ** beta * (1 + gamma * sig)
axC.hist(np.log10(rate), bins=42, color=LIGHT, edgecolor='white', lw=0.4, zorder=2)
axC.axvline(0, color=C['ours'], lw=0.7, ls=(0, (4, 2)), zorder=3)
axC.set_xlabel(r'log$_{10}$ relative rate')
axC.set_ylabel('sessions (–)')
axC.set_xlim(-0.9, 0.55)
fs.panel(axC, 'c')
axC.text(0.05, 0.95, f'median {10**np.median(np.log10(rate)):.2f}×',
         transform=axC.transAxes, fontsize=6.0, color=SUB, va='top')
fig.savefig(os.path.join(R, 'results/figures_v2/fig07_ageing.png'), dpi=600)
print('fig07 ok   median rate factor %.2f' % 10 ** np.median(np.log10(rate)))
