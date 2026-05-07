#!/usr/bin/env python3
"""Extra scans: A_hyst vs gamma_s, and C_MS/Phi_MS vs lambda_fb."""
import os
from dataclasses import asdict
import numpy as np
import matplotlib.pyplot as plt
from numba import set_num_threads, get_num_threads
from active_bloch_model import ModelParams, ActiveBlochModel, scan_hysteresis_area_vs_gamma_s, scan_self_perception_coupling

plt.rcParams.update({"text.usetex": True,"font.family": "serif","font.serif": ["Computer Modern"],"font.size": 11,"axes.labelsize": 12,"legend.fontsize": 10,"xtick.labelsize": 10,"ytick.labelsize": 10,"axes.linewidth": 0.8,"lines.linewidth": 1.5})

def main():
    outdir = "analysis_scan_results"
    os.makedirs(outdir, exist_ok=True)
    set_num_threads(8)
    print("Numba threads:", get_num_threads())

    params = ModelParams(N=400, n=4, J=3.0)
    model = ActiveBlochModel(params)
    lambda_hyst = np.geomspace(1e-4, 1.0, 30)
    gamma_s_values = np.geomspace(1e-4, 1.0, 10)

    area_scan = scan_hysteresis_area_vs_gamma_s(params, gamma_s_values, lambda_hyst, T_relax=200.0, T_avg=50.0)
    np.savez_compressed(os.path.join(outdir, "hysteresis_area_vs_gamma_s.npz"), gamma_s_values=area_scan["gamma_s_values"], A_hyst=area_scan["A_hyst"], params=asdict(params))

    plt.figure(figsize=(6.2, 4.2))
    plt.plot(gamma_s_values, area_scan["A_hyst"], "o-", lw=2, ms=5)
    plt.xscale("log")
    plt.xlabel(r"Self-relaxation rate $\gamma_s$")
    plt.ylabel(r"Hysteresis area $\mathcal{A}_{\mathrm{hyst}}$")
    plt.title(r"Memory-controlled hysteresis area")
    plt.tight_layout()
    fig_path = os.path.join(outdir, "A_hyst_vs_gamma_s.pdf")
    plt.savefig(fig_path)   
    print("Saved figure:", fig_path)
    plt.show()

    lambda_cp = np.geomspace(1e-4, 1e-2, 30)
    cp = scan_self_perception_coupling(model, lambda_cp, T=300.0, discard_fraction=0.5)
    np.savez_compressed(os.path.join(outdir, "self_perception_coupling_vs_lambda.npz"), **cp, params=asdict(params))

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    axes[0].plot(lambda_cp, cp["C_MS"], "o-", lw=2, ms=4)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"Feedback strength $\lambda_{\mathrm{fb}}$")
    axes[0].set_ylabel(r"Normalized covariance $C_{MS}$")
    axes[0].set_title(r"Self--perception covariance")
    axes[1].plot(lambda_cp, cp["Phi_MS"], "s-", lw=2, ms=4)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"Feedback strength $\lambda_{\mathrm{fb}}$")
    axes[1].set_ylabel(r"Phase lag $\Phi_{MS}$")
    axes[1].set_title(r"Self--perception phase lag")
    fig.tight_layout()
    fig_path = os.path.join(outdir, "C_MS_Phi_MS_vs_lambda.pdf")
    fig.savefig(fig_path)
    print("Saved figure:", fig_path)
    plt.show()

if __name__ == "__main__":
    main()
