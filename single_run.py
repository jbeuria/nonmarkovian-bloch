#!/usr/bin/env python3
"""Run one fixed lambda_fb value using active_bloch_model.py."""
import os
from dataclasses import asdict
import numpy as np
import matplotlib.pyplot as plt
from numba import set_num_threads, get_num_threads
from active_bloch_model import ModelParams, ActiveBlochModel

plt.rcParams.update({"text.usetex": True,"font.family": "serif","font.serif": ["Computer Modern"],"font.size": 11,"axes.labelsize": 12,"legend.fontsize": 10,"xtick.labelsize": 10,"ytick.labelsize": 10,"axes.linewidth": 0.8,"lines.linewidth": 1.5})

def main():
    outdir = "single_run_results"
    os.makedirs(outdir, exist_ok=True)
    set_num_threads(8)
    print("Numba threads:", get_num_threads())

    params = ModelParams(N=400, n=6, J=3.0)
    model = ActiveBlochModel(params)
    lambda_fb = 0.01

    result = model.run_time_series(lambda_fb=lambda_fb, T=1000.0, save_every=5, progress=True)
    times, M, S, Z = result["times"], result["M"], result["S"], result["Z"]

    print(f"Final M={M[-1]:.6f}")
    print(f"Final S={S[-1]:.6f}")
    print(f"Final Z={Z[-1]:.6f}")

    safe = f"{lambda_fb:.4g}".replace(".", "p")
    np.savez_compressed(os.path.join(outdir, f"single_run_lambda_{safe}.npz"), times=times, M=M, S=S, Z=Z, lambda_fb=lambda_fb, params=asdict(params))

    plt.figure(figsize=(6, 4))
    plt.plot(times, M, lw=2, label=r"$M(t)$")
    plt.plot(times, S, lw=2, label=r"$S(t)$")
    plt.plot(times, Z, lw=2, label=r"$Z(t)=\langle m_z\rangle$")
    plt.xlabel(r"$t$")
    plt.ylabel(r"Observable")
    plt.title(rf"Single run at $\lambda_{{\mathrm{{fb}}}}={lambda_fb}$")
    plt.legend(frameon=True)
    plt.tight_layout()
    fig_path = os.path.join(outdir, f"single_run_lambda_{safe}.pdf")
    plt.savefig(fig_path)
    print("Saved figure:", fig_path)
    plt.show()

if __name__ == "__main__":
    main()
