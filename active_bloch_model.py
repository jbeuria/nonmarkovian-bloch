#!/usr/bin/env python3
"""
active_bloch_model.py

Reusable model module for active-agent Bloch dynamics with slow
self-regulatory feedback.

Provides:
    - ModelParams
    - ActiveBlochModel
    - compute_c_ms
    - compute_phi_ms
    - scan_self_perception_coupling
    - scan_hysteresis_area_vs_gamma_s

The expensive integration kernels use Numba.
"""

import time
import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.signal import hilbert
from numba import njit, prange


@dataclass
class ModelParams:
    N: int = 400
    n: int = 4
    L: float = 20.0
    v0: float = 1.0
    rho: float = 0.7
    tau_p: float = 0.25
    eps: float = 1e-10
    s_eq: float = 0.0
    h_ext: float = 0.0
    J: float = 3.0
    Gamma: float = 0.1
    T1: float = 20.0
    T2: float = 8.0
    kappa: float = 1.0
    beta: float = 6.0
    gamma_s: float = 0.001
    dt: float = 0.05
    seed: int = 1


def periodic_displacement_python(xj, xi, L):
    d = xj - xi
    d -= L * np.round(d / L)
    return d


def build_topological_neighbors_python(x, n, L):
    """Fixed topological neighbour graph from initial positions."""
    Nloc = x.shape[0]
    neighbours = np.zeros((Nloc, n), dtype=np.int64)
    for i in range(Nloc):
        d2 = np.empty(Nloc, dtype=np.float64)
        for j in range(Nloc):
            if i == j:
                d2[j] = np.inf
            else:
                d = periodic_displacement_python(x[j], x[i], L)
                d2[j] = d[0] * d[0] + d[1] * d[1]
        neighbours[i] = np.argsort(d2)[:n]
    return neighbours


@njit(inline="always")
def normalize2(x, y, eps):
    r = math.sqrt(x * x + y * y)
    if r > eps:
        return x / r, y / r
    return 1.0, 0.0


@njit(inline="always")
def wrap_periodic(a, L):
    return a - L * math.floor(a / L)


@njit(parallel=True, fastmath=True)
def compute_rhs(ms, svec, pvec, xpos, neighbors,
                lambda_fb,
                dms, ds, dp, dxdt,
                N, n,
                L, v0, eps,
                rho, tau_p,
                h_ext, J, Gamma, T1, T2,
                kappa, beta, gamma_s, s_eq):
    for i in prange(N):
        pix, piy = normalize2(pvec[i, 0], pvec[i, 1], eps)

        mean_mz = 0.0
        for a in range(n):
            mean_mz += ms[i, a, 2]
        mean_mz /= n

        si = svec[i]
        ds[i] = -gamma_s * (si - s_eq) + lambda_fb * (1.0 - si * si) * mean_mz

        ux = rho * pix
        uy = rho * piy

        for a in range(n):
            j = neighbors[i, a]
            pjx, pjy = normalize2(pvec[j, 0], pvec[j, 1], eps)
            dot_ij = pix * pjx + piy * pjy
            h_eff = h_ext + J * dot_ij + kappa * si

            mx = ms[i, a, 0]
            my = ms[i, a, 1]
            mz = ms[i, a, 2]

            dms[i, a, 0] = 2.0 * h_eff * my - mx / T2
            dms[i, a, 1] = -2.0 * h_eff * mx + 2.0 * Gamma * mz - my / T2
            dms[i, a, 2] = -2.0 * Gamma * my - (mz - math.tanh(beta * h_eff)) / T1

            weight = 0.5 * (1.0 + mz)
            if weight < 0.0:
                weight = 0.0
            elif weight > 1.0:
                weight = 1.0
            ux += (weight / n) * pjx
            uy += (weight / n) * pjy

        pdx, pdy = normalize2(ux, uy, eps)
        dp[i, 0] = (pdx - pix) / tau_p
        dp[i, 1] = (pdy - piy) / tau_p
        dxdt[i, 0] = v0 * pix
        dxdt[i, 1] = v0 * piy


@njit(parallel=True, fastmath=True)
def add_scaled_state(ms, svec, pvec, xpos,
                     kms, ks, kp, kx,
                     scale,
                     out_ms, out_s, out_p, out_x,
                     N, n, L, eps):
    for i in prange(N):
        out_s[i] = svec[i] + scale * ks[i]
        if out_s[i] > 1.0:
            out_s[i] = 1.0
        elif out_s[i] < -1.0:
            out_s[i] = -1.0

        px = pvec[i, 0] + scale * kp[i, 0]
        py = pvec[i, 1] + scale * kp[i, 1]
        px, py = normalize2(px, py, eps)
        out_p[i, 0] = px
        out_p[i, 1] = py

        out_x[i, 0] = wrap_periodic(xpos[i, 0] + scale * kx[i, 0], L)
        out_x[i, 1] = wrap_periodic(xpos[i, 1] + scale * kx[i, 1], L)

        for a in range(n):
            for c in range(3):
                val = ms[i, a, c] + scale * kms[i, a, c]
                if val > 1.0:
                    val = 1.0
                elif val < -1.0:
                    val = -1.0
                out_ms[i, a, c] = val


@njit(parallel=True, fastmath=True)
def rk4_combine(ms, svec, pvec, xpos,
                k1m, k1s, k1p, k1x,
                k2m, k2s, k2p, k2x,
                k3m, k3s, k3p, k3x,
                k4m, k4s, k4p, k4x,
                dt, N, n, L, eps):
    for i in prange(N):
        svec[i] += (dt / 6.0) * (k1s[i] + 2.0 * k2s[i] + 2.0 * k3s[i] + k4s[i])
        if svec[i] > 1.0:
            svec[i] = 1.0
        elif svec[i] < -1.0:
            svec[i] = -1.0

        px = pvec[i, 0] + (dt / 6.0) * (k1p[i, 0] + 2.0 * k2p[i, 0] + 2.0 * k3p[i, 0] + k4p[i, 0])
        py = pvec[i, 1] + (dt / 6.0) * (k1p[i, 1] + 2.0 * k2p[i, 1] + 2.0 * k3p[i, 1] + k4p[i, 1])
        px, py = normalize2(px, py, eps)
        pvec[i, 0] = px
        pvec[i, 1] = py

        xpos[i, 0] = wrap_periodic(xpos[i, 0] + (dt / 6.0) * (k1x[i, 0] + 2.0 * k2x[i, 0] + 2.0 * k3x[i, 0] + k4x[i, 0]), L)
        xpos[i, 1] = wrap_periodic(xpos[i, 1] + (dt / 6.0) * (k1x[i, 1] + 2.0 * k2x[i, 1] + 2.0 * k3x[i, 1] + k4x[i, 1]), L)

        for a in range(n):
            for c in range(3):
                val = ms[i, a, c] + (dt / 6.0) * (k1m[i, a, c] + 2.0 * k2m[i, a, c] + 2.0 * k3m[i, a, c] + k4m[i, a, c])
                if val > 1.0:
                    val = 1.0
                elif val < -1.0:
                    val = -1.0
                ms[i, a, c] = val


@njit(parallel=True, fastmath=True)
def compute_observables(ms, svec, pvec, N, n, eps):
    px_mean = 0.0
    py_mean = 0.0
    S = 0.0
    Z = 0.0
    for i in prange(N):
        px, py = normalize2(pvec[i, 0], pvec[i, 1], eps)
        px_mean += px
        py_mean += py
        S += svec[i]

        mz_i = 0.0
        for a in range(n):
            mz_i += ms[i, a, 2]
        Z += mz_i / n

    px_mean /= N
    py_mean /= N
    S /= N
    Z /= N
    M = math.sqrt(px_mean * px_mean + py_mean * py_mean)
    return M, S, Z


class ActiveBlochModel:
    def __init__(self, params: ModelParams):
        self.p = params
        self.rng = np.random.default_rng(params.seed)
        self.reset_initial_conditions()

    def reset_initial_conditions(self):
        p = self.p
        self.x0 = self.rng.uniform(0.0, p.L, size=(p.N, 2)).astype(np.float64)
        theta0 = self.rng.uniform(-np.pi, np.pi, size=p.N)
        self.p0 = np.column_stack([np.cos(theta0), np.sin(theta0)]).astype(np.float64)
        self.m0 = (0.01 * self.rng.normal(size=(p.N, p.n, 3))).astype(np.float64)
        self.s0 = np.zeros(p.N, dtype=np.float64)
        self.neighbors = build_topological_neighbors_python(self.x0, p.n, p.L)

    def initial_state(self):
        return self.m0.copy(), self.s0.copy(), self.p0.copy(), self.x0.copy()

    def allocate_arrays(self):
        ms, svec, pvec, xpos = self.m0, self.s0, self.p0, self.x0
        k1m = np.zeros_like(ms); k2m = np.zeros_like(ms); k3m = np.zeros_like(ms); k4m = np.zeros_like(ms)
        k1s = np.zeros_like(svec); k2s = np.zeros_like(svec); k3s = np.zeros_like(svec); k4s = np.zeros_like(svec)
        k1p = np.zeros_like(pvec); k2p = np.zeros_like(pvec); k3p = np.zeros_like(pvec); k4p = np.zeros_like(pvec)
        k1x = np.zeros_like(xpos); k2x = np.zeros_like(xpos); k3x = np.zeros_like(xpos); k4x = np.zeros_like(xpos)
        tmp_m = np.zeros_like(ms); tmp_s = np.zeros_like(svec); tmp_p = np.zeros_like(pvec); tmp_x = np.zeros_like(xpos)
        return (k1m, k2m, k3m, k4m, k1s, k2s, k3s, k4s,
                k1p, k2p, k3p, k4p, k1x, k2x, k3x, k4x,
                tmp_m, tmp_s, tmp_p, tmp_x)

    def rk4_step(self, ms, svec, pvec, xpos, lambda_fb, arrays):
        p = self.p
        (k1m, k2m, k3m, k4m, k1s, k2s, k3s, k4s,
         k1p, k2p, k3p, k4p, k1x, k2x, k3x, k4x,
         tmp_m, tmp_s, tmp_p, tmp_x) = arrays

        compute_rhs(ms, svec, pvec, xpos, self.neighbors, lambda_fb,
                    k1m, k1s, k1p, k1x, p.N, p.n, p.L, p.v0, p.eps,
                    p.rho, p.tau_p, p.h_ext, p.J, p.Gamma, p.T1, p.T2,
                    p.kappa, p.beta, p.gamma_s, p.s_eq)
        add_scaled_state(ms, svec, pvec, xpos, k1m, k1s, k1p, k1x,
                         0.5 * p.dt, tmp_m, tmp_s, tmp_p, tmp_x,
                         p.N, p.n, p.L, p.eps)
        compute_rhs(tmp_m, tmp_s, tmp_p, tmp_x, self.neighbors, lambda_fb,
                    k2m, k2s, k2p, k2x, p.N, p.n, p.L, p.v0, p.eps,
                    p.rho, p.tau_p, p.h_ext, p.J, p.Gamma, p.T1, p.T2,
                    p.kappa, p.beta, p.gamma_s, p.s_eq)
        add_scaled_state(ms, svec, pvec, xpos, k2m, k2s, k2p, k2x,
                         0.5 * p.dt, tmp_m, tmp_s, tmp_p, tmp_x,
                         p.N, p.n, p.L, p.eps)
        compute_rhs(tmp_m, tmp_s, tmp_p, tmp_x, self.neighbors, lambda_fb,
                    k3m, k3s, k3p, k3x, p.N, p.n, p.L, p.v0, p.eps,
                    p.rho, p.tau_p, p.h_ext, p.J, p.Gamma, p.T1, p.T2,
                    p.kappa, p.beta, p.gamma_s, p.s_eq)
        add_scaled_state(ms, svec, pvec, xpos, k3m, k3s, k3p, k3x,
                         p.dt, tmp_m, tmp_s, tmp_p, tmp_x,
                         p.N, p.n, p.L, p.eps)
        compute_rhs(tmp_m, tmp_s, tmp_p, tmp_x, self.neighbors, lambda_fb,
                    k4m, k4s, k4p, k4x, p.N, p.n, p.L, p.v0, p.eps,
                    p.rho, p.tau_p, p.h_ext, p.J, p.Gamma, p.T1, p.T2,
                    p.kappa, p.beta, p.gamma_s, p.s_eq)
        rk4_combine(ms, svec, pvec, xpos, k1m, k1s, k1p, k1x,
                    k2m, k2s, k2p, k2x, k3m, k3s, k3p, k3x,
                    k4m, k4s, k4p, k4x, p.dt, p.N, p.n, p.L, p.eps)

    def observables(self, ms, svec, pvec):
        p = self.p
        return compute_observables(ms, svec, pvec, p.N, p.n, p.eps)

    def run_time_series(self, lambda_fb, T=300.0, save_every=5, progress=True):
        p = self.p
        ms, svec, pvec, xpos = self.initial_state()
        arrays = self.allocate_arrays()
        nsteps = int(round(T / p.dt))
        nsave = nsteps // save_every + 1
        times = np.zeros(nsave); M_arr = np.zeros(nsave); S_arr = np.zeros(nsave); Z_arr = np.zeros(nsave)
        M0, S0, Z0 = self.observables(ms, svec, pvec)
        times[0] = 0.0; M_arr[0] = M0; S_arr[0] = S0; Z_arr[0] = Z0
        save_idx = 1; next_progress = 0; start = time.time()
        for step in range(1, nsteps + 1):
            self.rk4_step(ms, svec, pvec, xpos, lambda_fb, arrays)
            if step % save_every == 0:
                M, S, Z = self.observables(ms, svec, pvec)
                times[save_idx] = step * p.dt; M_arr[save_idx] = M; S_arr[save_idx] = S; Z_arr[save_idx] = Z
                save_idx += 1
            if progress:
                percent = int(100 * step / nsteps)
                if percent >= next_progress:
                    M_now, S_now, Z_now = self.observables(ms, svec, pvec)
                    elapsed = time.time() - start
                    print(f"  {percent:3d}% | t={step*p.dt:8.3f} | M={M_now:8.5f} | S={S_now:8.5f} | Z={Z_now:8.5f} | elapsed={elapsed:7.1f}s", flush=True)
                    next_progress += 10
        final_state = (ms.copy(), svec.copy(), pvec.copy(), xpos.copy())
        return dict(times=times, M=M_arr, S=S_arr, Z=Z_arr, final_state=final_state)

    def run_branch(self, lambda_array, T_relax, T_avg, initial_state=None, name="branch", progress=True):
        p = self.p
        if initial_state is None:
            ms, svec, pvec, xpos = self.initial_state()
        else:
            ms, svec, pvec, xpos = initial_state
        arrays = self.allocate_arrays()
        steps_relax = int(round(T_relax / p.dt)); steps_avg = int(round(T_avg / p.dt))
        M_star = np.zeros(len(lambda_array)); S_star = np.zeros(len(lambda_array)); Z_star = np.zeros(len(lambda_array))
        start_branch = time.time()
        for idx, lam in enumerate(lambda_array):
            print(f"\n{name} | {idx+1}/{len(lambda_array)} | lambda={lam:.8g}", flush=True)
            start_lam = time.time()
            for step in range(1, steps_relax + 1):
                self.rk4_step(ms, svec, pvec, xpos, lam, arrays)
                if progress and step % max(1, steps_relax // 4) == 0:
                    M_now, S_now, Z_now = self.observables(ms, svec, pvec)
                    print(f"  relax {100*step/steps_relax:5.1f}% | M={M_now:8.5f} | S={S_now:8.5f} | Z={Z_now:8.5f}", flush=True)
            M_acc = 0.0; S_acc = 0.0; Z_acc = 0.0
            for _ in range(steps_avg):
                self.rk4_step(ms, svec, pvec, xpos, lam, arrays)
                M_now, S_now, Z_now = self.observables(ms, svec, pvec)
                M_acc += M_now; S_acc += S_now; Z_acc += Z_now
            M_star[idx] = M_acc / steps_avg; S_star[idx] = S_acc / steps_avg; Z_star[idx] = Z_acc / steps_avg
            print(f"  done lambda={lam:.8g} | M*={M_star[idx]:.6f} | S*={S_star[idx]:.6f} | Z*={Z_star[idx]:.6f} | elapsed={time.time()-start_lam:.1f}s | total={time.time()-start_branch:.1f}s", flush=True)
        final_state = (ms.copy(), svec.copy(), pvec.copy(), xpos.copy())
        return M_star, S_star, Z_star, final_state

    def run_hysteresis(self, lambda_values, T_relax=150.0, T_avg=50.0, progress=True):
        M_fwd, S_fwd, Z_fwd, final_state = self.run_branch(lambda_values, T_relax, T_avg, initial_state=None, name="FORWARD", progress=progress)
        M_bwd_rev, S_bwd_rev, Z_bwd_rev, _ = self.run_branch(lambda_values[::-1], T_relax, T_avg, initial_state=final_state, name="BACKWARD", progress=progress)
        M_bwd = M_bwd_rev[::-1]; S_bwd = S_bwd_rev[::-1]; Z_bwd = Z_bwd_rev[::-1]
        A_hyst = np.trapezoid(np.abs(M_fwd - M_bwd), lambda_values)
        return dict(lambda_values=lambda_values, M_fwd=M_fwd, M_bwd=M_bwd, S_fwd=S_fwd, S_bwd=S_bwd, Z_fwd=Z_fwd, Z_bwd=Z_bwd, A_hyst=A_hyst)


def compute_c_ms(M, S):
    M0 = M - np.mean(M); S0 = S - np.mean(S)
    denom = np.std(M0) * np.std(S0)
    if denom < 1e-14:
        return np.nan
    return float(np.mean(M0 * S0) / denom)


def compute_phi_ms(M, S):
    M0 = M - np.mean(M); S0 = S - np.mean(S)
    if np.std(M0) < 1e-14 or np.std(S0) < 1e-14:
        return np.nan
    phase_M = np.unwrap(np.angle(hilbert(M0)))
    phase_S = np.unwrap(np.angle(hilbert(S0)))
    dphi = phase_M - phase_S
    return float(np.angle(np.mean(np.exp(1j * dphi))))


def scan_self_perception_coupling(model, lambda_values, T=300.0, discard_fraction=0.5):
    C_vals = np.zeros(len(lambda_values)); Phi_vals = np.zeros(len(lambda_values))
    M_tail = np.zeros(len(lambda_values)); S_tail = np.zeros(len(lambda_values))
    for idx, lam in enumerate(lambda_values):
        print(f"\nC/Phi scan {idx+1}/{len(lambda_values)} | lambda={lam:.8g}")
        out = model.run_time_series(lam, T=T, save_every=5, progress=False)
        M = out["M"]; S = out["S"]
        cut = int(discard_fraction * len(M)); M_post = M[cut:]; S_post = S[cut:]
        C_vals[idx] = compute_c_ms(M_post, S_post)
        Phi_vals[idx] = compute_phi_ms(M_post, S_post)
        M_tail[idx] = np.mean(M_post); S_tail[idx] = np.mean(S_post)
        print(f"  lambda={lam:.8g} | C_MS={C_vals[idx]: .5f} | Phi_MS={Phi_vals[idx]: .5f} | M_tail={M_tail[idx]:.5f} | S_tail={S_tail[idx]:.5f}")
    return dict(lambda_values=lambda_values, C_MS=C_vals, Phi_MS=Phi_vals, M_tail=M_tail, S_tail=S_tail)


def scan_hysteresis_area_vs_gamma_s(base_params, gamma_s_values, lambda_values, T_relax=150.0, T_avg=50.0):
    A_vals = np.zeros(len(gamma_s_values)); all_results = []
    for idx, gs in enumerate(gamma_s_values):
        print("\n" + "=" * 80)
        print(f"gamma_s scan {idx+1}/{len(gamma_s_values)} | gamma_s={gs:.8g}")
        print("=" * 80)
        params_dict = asdict(base_params); params_dict["gamma_s"] = float(gs)
        model = ActiveBlochModel(ModelParams(**params_dict))
        res = model.run_hysteresis(lambda_values, T_relax=T_relax, T_avg=T_avg)
        A_vals[idx] = res["A_hyst"]; all_results.append(res)
        print(f"gamma_s={gs:.8g} | A_hyst={A_vals[idx]:.8f}")
    return dict(gamma_s_values=gamma_s_values, A_hyst=A_vals, all_results=all_results)
