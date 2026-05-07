#!/usr/bin/env python3
"""Forward/backward hysteresis scan using active_bloch_model.py."""
import os
from dataclasses import asdict
import numpy as np
import matplotlib.pyplot as plt
from numba import set_num_threads, get_num_threads
from active_bloch_model import ModelParams, ActiveBlochModel

plt.rcParams.update({"text.usetex": True,"font.family": "serif","font.serif": ["Computer Modern"],"font.size": 11,"axes.labelsize": 12,"legend.fontsize": 10,"xtick.labelsize": 10,"ytick.labelsize": 10,"axes.linewidth": 0.8,"lines.linewidth": 1.5})

def main():
    outdir = "hysteresis_results"
    os.makedirs(outdir, exist_ok=True)
    set_num_threads(8)
    print("Numba threads:", get_num_threads())

    params = ModelParams(N=400, n=4, J=3.0)

    model = ActiveBlochModel(params)
    lambda_values = np.geomspace(1e-4, 1e-2, 20)


    result = model.run_hysteresis(lambda_values=lambda_values, T_relax=500.0, T_avg=40.0, progress=True)
    print(f"A_hyst = {result['A_hyst']:.8f}")

    np.savez_compressed(os.path.join(outdir, "hysteresis_data.npz"), **result, params=asdict(params))

    plt.figure(figsize=(6.2, 4.2))
    plt.plot(lambda_values, result["M_fwd"], "o-", ms=4, label="Forward")
    plt.plot(lambda_values, result["M_bwd"], "s--", ms=4, label="Backward")
    plt.xscale("log")
    plt.xlabel(r"Feedback strength $\lambda_{\mathrm{fb}}$")
    plt.ylabel(r"Stationary order $M^\ast$")
    plt.title(r"Hysteresis in feedback-controlled order")
    plt.legend(frameon=True)
    plt.tight_layout()
    fig_path = os.path.join(outdir, "hysteresis_M_vs_lambda.pdf")
    plt.savefig(fig_path)
    print("Saved figure:", fig_path)
    plt.show()

    plt.figure(figsize=(5.2, 4.4))
    plt.plot(result["S_fwd"], result["M_fwd"], "o-", ms=4, label="Forward")
    plt.plot(result["S_bwd"], result["M_bwd"], "s--", ms=4, label="Backward")
    plt.xlabel(r"Stationary regulatory tone $S^\ast$")
    plt.ylabel(r"Stationary order $M^\ast$")
    plt.title(r"Loop in $(S^\ast,M^\ast)$ plane")
    plt.legend(frameon=True)
    plt.tight_layout()
    fig_path = os.path.join(outdir, "hysteresis_loop_S_M.pdf")
    plt.savefig(fig_path)
    print("Saved figure:", fig_path)
    plt.show()

if __name__ == "__main__":
    main()
