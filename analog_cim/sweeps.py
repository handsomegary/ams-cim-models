"""Sweeps for the analog CIM model. Writes results.json and PNGs.
Run from this folder:  python3 sweeps.py   (about 1 minute)"""
import json
import time
from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import (CIMParams, mac_snr, quantization_snr_theory, mismatch_error_var_charge,
                   mismatch_error_var_current, ktc_sigma_counts, energy_per_mac, make_dataset,
                   train_mlp, mlp_float_acc, quantize_mlp, cim_infer, cim_accuracy)

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 110})
t0 = time.time()
P = CIMParams()
res = {"defaults": {k: getattr(P, k) for k in P.__dataclass_fields__}}
BITS = np.arange(1, 11)

# 1) MAC SNR vs ADC bits (charge domain) ---------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.2))
out1 = {}
CAP = 60.0          # plotted value for "every sample read exactly"
lines = [(64, 0.0, 1.0, "N=64, σC=0 (kT/C only)"), (64, 0.01, 1.0, "N=64, σC=1%"),
         (64, 0.05, 1.0, "N=64, σC=5%"), (64, 0.01, 0.5, "N=64, σC=1%, ADC clip 0.5·N"),
         (256, 0.01, 1.0, "N=256, σC=1%")]
for i, (N, sc, cl, lab) in enumerate(lines):
    y = np.array([mac_snr(N, replace(P, sigma_c=sc, adc_bits=int(b), clip=cl), seed=1) for b in BITS])
    yp = np.where(np.isinf(y), CAP, y)
    ax.plot(BITS, yp, "o-", ms=4, color=C[i], label=lab)
    out1[lab] = [("exact" if np.isinf(v) else round(float(v), 2)) for v in y]
for N, ls in ((64, "--"), (256, ":")):
    ax.plot(BITS, quantization_snr_theory(N, BITS), ls, color=INK2, lw=1.2,
            label=f"Δ²/12 (N={N}); at Δ=1 count true error = 0")
    ax.axvline(np.log2(N + 1), color=INK2, lw=0.8, ls=ls)
ax.text(np.log2(65) + 0.1, -8, "2^B = N+1", fontsize=8, color=INK2)
ax.axhline(CAP, color=INK2, lw=0.8)
ax.text(10, CAP + 1, "exact readout (no error in 256k samples)", ha="right", fontsize=8, color=INK2)
ax.set(xlabel="ADC bits B", ylabel="MAC SNR after ADC [dB]",
       title="Binary column MAC, charge domain (x, w ~ Bernoulli 0.5)", ylim=(-10, 66))
ax.legend(fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig("fig1_mac_snr_vs_bits.png")
plt.close(fig)
res["mac_snr_vs_bits"] = {"bits": BITS.tolist(), **out1,
                          "ktc_sigma_counts_N64": ktc_sigma_counts(64, P),
                          "ktc_sigma_counts_N256": ktc_sigma_counts(256, P)}

# 2) MAC SNR vs mismatch (no quantization limit) ----------------------------------------
sig = np.logspace(-3, np.log10(0.3), 12)
N = 64
q = 0.25
sv = N * q * (1 - q)
sc_ = [mac_snr(N, replace(P, domain="charge", sigma_c=s, noise=False), seed=2, pre_adc=True) for s in sig]
cu_ = [mac_snr(N, replace(P, domain="current", sigma_i=s, alpha=0.0, noise=False), seed=2, pre_adc=True)
       for s in sig]
cuA = [mac_snr(N, replace(P, domain="current", sigma_i=s, alpha=0.1, noise=False), seed=2, pre_adc=True)
       for s in sig]
# after an 8-b ADC: integer rounding absorbs small analog errors
sc8 = np.array([mac_snr(N, replace(P, domain="charge", sigma_c=s, noise=False, adc_bits=8), seed=2) for s in sig])
cuAc = np.array([mac_snr(N, replace(P, domain="current", sigma_i=s, alpha=0.1, noise=False, cal_nl=True,
                                    adc_bits=8), seed=2) for s in sig])
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.semilogx(sig * 100, sc_, "o", ms=5, color=C[0], label="charge sharing (sim)")
ax.semilogx(sig * 100, 10 * np.log10(sv / mismatch_error_var_charge(N, sig)), "-", color=C[0], lw=1.2,
            label="charge theory σ²E[k−k²/N]")
ax.semilogx(sig * 100, cu_, "s", ms=5, color=C[1], label="current summing, α=0 (sim)")
ax.semilogx(sig * 100, 10 * np.log10(sv / mismatch_error_var_current(N, sig)), "-", color=C[1], lw=1.2,
            label="current theory σ²Nq")
ax.semilogx(sig * 100, cuA, "^-", ms=5, color=C[2], label="current, α=0.1 compression")
ax.semilogx(sig * 100, np.where(np.isinf(cuAc), 70, cuAc), "v--", ms=5, color=C[3],
            label="current, α=0.1, inverse-NL cal., after 8-b ADC")
ax.semilogx(sig * 100, np.where(np.isinf(sc8), 70, sc8), "D--", ms=4, color=C[6],
            label="charge, after 8-b ADC (70 = exact)")
ax.set(xlabel="unit mismatch σ [%] (cap or cell current)", ylabel="MAC SNR [dB]",
       title="Mismatch and compression, N=64 (solid: analog value; dashed: after 8-b ADC)", ylim=(5, 75))
ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.tight_layout()
fig.savefig("fig2_mac_snr_vs_mismatch.png")
plt.close(fig)
res["mac_snr_vs_mismatch"] = {"sigma_pct": (sig * 100).round(3).tolist(), "charge": np.round(sc_, 2).tolist(),
                              "current_alpha0": np.round(cu_, 2).tolist(),
                              "current_alpha0.1": np.round(cuA, 2).tolist(),
                              "current_alpha0.1_cal_after_8b_adc": [("exact" if np.isinf(v) else round(float(v), 2)) for v in cuAc],
                              "charge_after_8b_adc": [("exact" if np.isinf(v) else round(float(v), 2)) for v in sc8]}

# 3) tiny network ---------------------------------------------------------------------------
Xtr, ytr, Xte, yte = make_dataset()
m = train_mlp(Xtr, ytr)
qn = quantize_mlp(m, Xtr)
acc_float = mlp_float_acc(m, Xte, yte)
acc_q = float((cim_infer(qn, Xte, P, ideal=True) == yte).mean())
res["network"] = {"dataset": "synthetic 8x8, 10 classes, 8000 train / 2000 test", "mlp": "64-32-10 ReLU",
                  "float_test_acc": acc_float, "int4_digital_test_acc": acc_q}
cfgs = {"charge σC=1%, full-range ADC": replace(P, domain="charge"),
        "charge σC=1%, ADC clip 0.25·N": replace(P, domain="charge", clip=0.25),
        "current σI=10%, α=0.1, full-range": replace(P, domain="current"),
        "current σI=10%, α=0.1, clip 0.25·N": replace(P, domain="current", clip=0.25)}
acc3 = {}
fig, ax = plt.subplots(figsize=(7, 4.2))
for i, (lab, pp) in enumerate(cfgs.items()):
    a = [cim_accuracy(qn, Xte, yte, replace(pp, adc_bits=int(b))) for b in BITS[1:]]
    acc3[lab] = [[round(x, 4) for x in t] for t in a]
    mean = np.array([t[0] for t in a])
    ax.plot(BITS[1:], mean * 100, "o-", ms=4, color=C[i], label=lab)
    ax.fill_between(BITS[1:], [t[1] * 100 for t in a], [t[2] * 100 for t in a], color=C[i], alpha=0.15, lw=0)
ax.axhline(acc_float * 100, color=INK2, lw=1, ls=":", label=f"float ({acc_float*100:.1f}%)")
ax.axhline(acc_q * 100, color=INK2, lw=1, ls="--", label=f"4-b digital ({acc_q*100:.1f}%)")
ax.set(xlabel="column ADC bits B", ylabel="test accuracy [%] (mean, band = 3 chips)",
       title="64-32-10 MLP (4-b weights, 4-b bit-serial inputs) on the CIM model", ylim=(0, 100))
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig("fig3_accuracy_vs_bits.png")
plt.close(fig)
res["accuracy_vs_bits"] = {"bits": BITS[1:].tolist(), "mean_min_max": acc3}

# 4) accuracy vs mismatch and vs compression ---------------------------------------------------
sg = np.array([0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
al = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5])
base = replace(P, domain="current", adc_bits=6, clip=0.25)
a_sig = [cim_accuracy(qn, Xte, yte, replace(base, sigma_i=s, alpha=0.0), chips=5) for s in sg]
a_sigc = [cim_accuracy(qn, Xte, yte, replace(P, domain="charge", adc_bits=6, clip=0.25, sigma_c=s), chips=5)
          for s in sg]
a_al = [cim_accuracy(qn, Xte, yte, replace(base, alpha=a)) for a in al]
a_alc = [cim_accuracy(qn, Xte, yte, replace(base, alpha=a, cal_nl=True)) for a in al]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
ax[0].plot(sg * 100, [t[0] * 100 for t in a_sig], "o-", ms=4, color=C[1], label="current domain (α=0)")
ax[0].fill_between(sg * 100, [t[1] * 100 for t in a_sig], [t[2] * 100 for t in a_sig], color=C[1], alpha=0.15, lw=0)
ax[0].plot(sg * 100, [t[0] * 100 for t in a_sigc], "s-", ms=4, color=C[0], label="charge domain")
ax[0].fill_between(sg * 100, [t[1] * 100 for t in a_sigc], [t[2] * 100 for t in a_sigc], color=C[0], alpha=0.15, lw=0)
ax[0].axhline(acc_q * 100, color=INK2, lw=1, ls="--")
ax[0].set(xlabel="unit mismatch σ [%]", ylabel="test accuracy [%] (band = 5 chips)",
          title="Accuracy vs mismatch (6-b ADC, clip 0.25·N)", ylim=(60, 100))
ax[0].legend(fontsize=8, loc="lower left")
ax[1].plot(al, [t[0] * 100 for t in a_al], "o-", ms=4, color=C[2], label="uncalibrated")
ax[1].plot(al, [t[0] * 100 for t in a_alc], "s--", ms=4, color=C[3], label="global inverse-NL calibration")
ax[1].axhline(acc_q * 100, color=INK2, lw=1, ls="--")
ax[1].set(xlabel="bit-line compression α (gain loss at full scale)", ylabel="test accuracy [%]",
          title="Current domain: IR-drop / headroom nonlinearity (σI=10%)", ylim=(80, 100))
ax[1].legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig("fig4_accuracy_vs_nonideal.png")
plt.close(fig)
res["accuracy_vs_mismatch"] = {"sigma_pct": (sg * 100).tolist(),
                               "current_alpha0": [round(t[0], 4) for t in a_sig],
                               "current_min": [round(t[1], 4) for t in a_sig],
                               "charge": [round(t[0], 4) for t in a_sigc]}
acc_cur_ideal = cim_accuracy(qn, Xte, yte, replace(base, sigma_i=0.0, alpha=0.0, sigma_n=0.0))
res["current_domain_noise_check"] = {"sigma_i0_alpha0_sigman0": acc_cur_ideal,
                                     "sigma_i0_alpha0_sigman0.2": a_sig[0]}
res["accuracy_vs_alpha"] = {"alpha": al.tolist(), "uncal": [round(t[0], 4) for t in a_al],
                            "cal": [round(t[0], 4) for t in a_alc]}

# 5) energy proxy ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
etot, earr, eadc = zip(*[energy_per_mac(64, replace(P, adc_bits=int(b))) for b in BITS])
ax[0].semilogy(BITS, np.array(etot) * 1e15, "o-", ms=4, color=C[0], label="total")
ax[0].semilogy(BITS, np.array(eadc) * 1e15, "s--", ms=4, color=C[1], label="ADC share")
ax[0].semilogy(BITS, np.array(earr) * 1e15, "^:", ms=4, color=C[2], label="bit-line share")
ax[0].set(xlabel="column ADC bits B", ylabel="energy per 4b×4b MAC [fJ]",
          title="Energy proxy (N=64, charge domain)")
ax[0].legend(fontsize=8)
accs = [t[0] for t in acc3["charge σC=1%, ADC clip 0.25·N"]]
eb = np.array(etot[1:]) * 1e15
tops_w = 2 / (np.array(etot[1:])) / 1e12          # 2 ops per MAC -> TOPS/W
ax[1].semilogx(eb, np.array(accs) * 100, "o-", ms=5, color=C[0])
for b, x, yv in zip(BITS[1:], eb, accs):
    ax[1].annotate(f"{b}b", (x, yv * 100), (4, -10), textcoords="offset points", fontsize=8, color=INK2)
ax[1].axhline(acc_q * 100, color=INK2, lw=1, ls="--")
ax[1].set(xlabel="energy per 4b×4b MAC [fJ]", ylabel="test accuracy [%]",
          title="Accuracy vs energy (charge, clip 0.25·N)", ylim=(50, 100))
fig.tight_layout()
fig.savefig("fig5_energy.png")
plt.close(fig)
res["energy"] = {"bits": BITS.tolist(), "E_total_fJ_per_MAC": (np.array(etot) * 1e15).round(3).tolist(),
                 "E_adc_fJ_per_MAC": (np.array(eadc) * 1e15).round(3).tolist(),
                 "E_array_fJ_per_MAC": (np.array(earr) * 1e15).round(3).tolist(),
                 "TOPS_per_W": (2 / np.array(etot) / 1e12).round(1).tolist()}
res["runtime_s"] = round(time.time() - t0, 1)
with open("results.json", "w") as f:
    json.dump(res, f, indent=1, default=float)
for k in ("mac_snr_vs_bits", "mac_snr_vs_mismatch", "network", "accuracy_vs_bits", "accuracy_vs_mismatch",
          "accuracy_vs_alpha", "current_domain_noise_check", "energy", "runtime_s"):
    print(k, json.dumps(res[k], default=float))
