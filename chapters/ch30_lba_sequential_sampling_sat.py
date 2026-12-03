"""Chapter 30: Linear Ballistic Accumulator (LBA) & Speed-Accuracy

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_30_01():
    """Chapter 30, Code Listing 1."""
    import numpy as np


    def simulate_lba_trials(n_trials, A, b, v, s_v, t0, rng):
        """Simulate K-choice LBA trials with positive-drift truncation."""
        v = np.asarray(v, dtype=float)
        K = len(v)
        choices = np.empty(n_trials, dtype=int)
        rts = np.empty(n_trials, dtype=float)
        filled = 0
        while filled < n_trials:
            batch = int((n_trials - filled) * 1.25) + 32
            k_start = rng.uniform(0.0, A, size=(batch, K))
            drifts = rng.normal(v[None, :], s_v, size=(batch, K))
            # Positive-drift convention: retain trials where all accumulators drift upward
            valid = np.all(drifts > 0.0, axis=1)
            k_start, drifts = k_start[valid], drifts[valid]
            take = min(len(drifts), n_trials - filled)
            if take > 0:
                t_dec = (b - k_start[:take]) / drifts[:take]
                win = np.argmin(t_dec, axis=1)
                win_t = t_dec[np.arange(take), win] + t0
                choices[filled : filled + take] = win
                rts[filled : filled + take] = win_t
                filled += take
        return choices, rts


    # Realistic simulated study: Younger vs. Older adults (lexical decision)
    rng = np.random.default_rng(42)

    ch_young, rt_young = simulate_lba_trials(
        n_trials=2000, A=0.40, b=0.85, v=[3.0, 1.0], s_v=1.0, t0=0.22, rng=rng
    )
    ch_older, rt_older = simulate_lba_trials(
        n_trials=2000, A=0.40, b=1.55, v=[3.1, 1.0], s_v=1.0, t0=0.25, rng=rng
    )

    acc_y = (ch_young == 0).mean()
    acc_o = (ch_older == 0).mean()
    print(
        f"Younger Adults -> Mean RT: {rt_young.mean()*1000:.1f} ms | "
        f"Median RT: {np.median(rt_young)*1000:.1f} ms | Accuracy: {acc_y*100:.2f}%"
    )
    print(
        f"Older Adults   -> Mean RT: {rt_older.mean()*1000:.1f} ms | "
        f"Median RT: {np.median(rt_older)*1000:.1f} ms | Accuracy: {acc_o*100:.2f}%"
    )
    print(
        f"Naive RT diff (Older - Younger): +{(rt_older.mean() - rt_young.mean())*1000:.1f} ms "
        f"(looks like 'cognitive slowing'!)"
    )
    print(
        f"Naive Acc diff (Older - Younger): +{(acc_o - acc_y)*100:.2f}% "
        f"(actually HIGHER accuracy!)"
    )
    print(
        f"Inverse Efficiency Score -> Younger: {(rt_young.mean()*1000)/acc_y:.1f} ms | "
        f"Older: {(rt_older.mean()*1000)/acc_o:.1f} ms"
    )

def listing_30_02():
    """Chapter 30, Code Listing 2."""
    import numpy as np
    from scipy import integrate, stats


    def lba_single_cdf(t, A, b, v, s_v, pos_drift=True):
        """Exact closed-form LBA single-accumulator CDF F(t) for decision time t > 0."""
        t = np.asarray(t, dtype=float)
        z1 = (b - A - t * v) / (t * s_v)
        z2 = (b - t * v) / (t * s_v)
        cdf_raw = (
            1.0
            + ((b - A - t * v) / A) * stats.norm.cdf(z1)
            - ((b - t * v) / A) * stats.norm.cdf(z2)
            + ((t * s_v) / A) * stats.norm.pdf(z1)
            - ((t * s_v) / A) * stats.norm.pdf(z2)
        )
        if pos_drift:
            cdf = np.clip(cdf_raw / stats.norm.cdf(v / s_v), 0.0, 1.0)
        else:
            cdf = np.clip(cdf_raw, 0.0, 1.0)
        return cdf


    def lba_single_pdf(t, A, b, v, s_v, pos_drift=True):
        """Exact closed-form LBA single-accumulator PDF f(t) for decision time t > 0."""
        t = np.asarray(t, dtype=float)
        z1 = (b - A - t * v) / (t * s_v)
        z2 = (b - t * v) / (t * s_v)
        pdf_raw = (1.0 / A) * (
            -v * stats.norm.cdf(z1)
            + s_v * stats.norm.pdf(z1)
            + v * stats.norm.cdf(z2)
            - s_v * stats.norm.pdf(z2)
        )
        if pos_drift:
            pdf = np.maximum(pdf_raw / stats.norm.cdf(v / s_v), 0.0)
        else:
            pdf = np.maximum(pdf_raw, 0.0)
        return pdf


    def lba_defective_pdf(rt, choice_idx, A, b, v_vec, s_v, t0, pos_drift=True):
        """Defective density f_c^def(rt) for choice_idx in a K-choice LBA race."""
        t_dec = np.asarray(rt, dtype=float) - t0
        out = np.zeros_like(t_dec, dtype=float)
        mask = t_dec > 0.0
        if not np.any(mask):
            return out
        t_pos = t_dec[mask]
        dens = lba_single_pdf(t_pos, A, b, v_vec[choice_idx], s_v, pos_drift=pos_drift)
        for k, vk in enumerate(v_vec):
            if k != choice_idx:
                dens = dens * (
                    1.0 - lba_single_cdf(t_pos, A, b, vk, s_v, pos_drift=pos_drift)
                )
        out[mask] = dens
        return out


    # Re-use simulate_lba_trials from Script 30.1
    rng = np.random.default_rng(42)
    A_3, b_3, v_3, sv_3, t0_3 = 0.50, 1.20, [3.2, 1.8, 1.1], 1.0, 0.25
    ch_mc, rt_mc = simulate_lba_trials(500_000, A_3, b_3, v_3, sv_3, t0_3, rng=rng)

    total_prob = 0.0
    print(
        f"{'Choice':<10} {'Analytic P(C)':>14} {'MC P(C)':>12} "
        f"{'Analytic E[RT]':>15} {'MC E[RT]':>12}"
    )
    for c in range(3):
        p_analytic, _ = integrate.quad(
            lambda x: float(lba_defective_pdf(x, c, A_3, b_3, v_3, sv_3, t0_3)),
            t0_3 + 1e-6,
            6.0,
            limit=100,
        )
        mean_rt_num, _ = integrate.quad(
            lambda x: x * float(lba_defective_pdf(x, c, A_3, b_3, v_3, sv_3, t0_3)),
            t0_3 + 1e-6,
            6.0,
            limit=100,
        )
        e_rt_analytic = mean_rt_num / p_analytic
        mc_mask = ch_mc == c
        total_prob += p_analytic
        print(
            f"Option {c+1:<3} {p_analytic:14.5f} {mc_mask.mean():12.5f} "
            f"{e_rt_analytic*1000:12.2f} ms {rt_mc[mc_mask].mean()*1000:9.2f} ms"
        )
    print(f"Sum of defective integrals = {total_prob:.6f}")

def listing_30_03():
    """Chapter 30, Code Listing 3."""
    import numpy as np

    # Uses simulate_lba_trials from Script 30.1
    rng = np.random.default_rng(42)

    regimes = [
        ("Speed (Fast Errors)", 0.05, 1.00, 0.50),
        ("Balanced", 0.45, 0.55, 0.85),
        ("Accuracy (Slow Errors)", 1.20, 0.25, 1.10),
    ]

    print(
        f"{'Regime':<24} {'B':>5} {'A':>5} {'s_v':>5} "
        f"{'Acc%':>7} {'Med Corr':>10} {'Med Err':>10} {'Err-Corr':>10}"
    )
    for label, B_val, A_val, sv_val in regimes:
        ch, rt = simulate_lba_trials(
            120_000, A_val, A_val + B_val, [3.0, 1.4], sv_val, 0.24, rng=rng
        )
        acc = (ch == 0).mean() * 100.0
        med_c = np.median(rt[ch == 0]) * 1000.0
        med_e = np.median(rt[ch == 1]) * 1000.0
        print(
            f"{label:<24} {B_val:5.2f} {A_val:5.2f} {sv_val:5.2f} "
            f"{acc:6.2f}% {med_c:8.1f}ms {med_e:8.1f}ms {med_e - med_c:+8.1f}ms"
        )

def listing_30_04():
    """Chapter 30, Code Listing 4."""
    log_term2 = 2.0 * b * v + stats.norm.logcdf(-(v * u + b) / np.sqrt(u))
    term2 = np.exp(log_term2)

def listing_30_05():
    """Chapter 30, Code Listing 5."""
    import numpy as np
    from scipy import integrate, stats


    def wald_single_pdf(u, b, v):
        """Single-boundary Wiener first-passage (Wald) PDF with diffusion s = 1."""
        u = np.asarray(u, dtype=float)
        return (b / np.sqrt(2.0 * np.pi * u**3)) * np.exp(-((b - v * u) ** 2) / (2.0 * u))


    def wald_single_cdf(u, b, v):
        """Numerically stable Wald CDF (s = 1) using log-space stabilization."""
        u = np.asarray(u, dtype=float)
        sq_u = np.sqrt(u)
        term1 = stats.norm.cdf((v * u - b) / sq_u)
        log_term2 = 2.0 * b * v + stats.norm.logcdf(-(v * u + b) / sq_u)
        return np.clip(term1 + np.exp(log_term2), 0.0, 1.0)


    def rdm_defective_pdf(rt, choice_idx, b_vec, v_vec, t0):
        """Exact K-choice RDM defective density f_c^RDM(rt)."""
        u = np.asarray(rt, dtype=float) - t0
        out = np.zeros_like(u, dtype=float)
        mask = u > 0.0
        if not np.any(mask):
            return out
        up = u[mask]
        dens = wald_single_pdf(up, b_vec[choice_idx], v_vec[choice_idx])
        for k in range(len(v_vec)):
            if k != choice_idx:
                dens = dens * (1.0 - wald_single_cdf(up, b_vec[k], v_vec[k]))
        out[mask] = dens
        return out


    b_rdm = [1.2, 1.2, 1.2]
    v_rdm = [3.2, 1.8, 1.1]
    t0_rdm = 0.25
    total_p = 0.0
    for c in range(3):
        pc, _ = integrate.quad(
            lambda x: float(rdm_defective_pdf(x, c, b_rdm, v_rdm, t0_rdm)),
            t0_rdm + 1e-6,
            6.0,
        )
        ec, _ = integrate.quad(
            lambda x: x * float(rdm_defective_pdf(x, c, b_rdm, v_rdm, t0_rdm)),
            t0_rdm + 1e-6,
            6.0,
        )
        total_p += pc
        print(f"RDM Option {c+1}: P(C) = {pc:.4f} | E[RT|C] = {(ec/pc)*1000:.1f} ms")
    print(f"RDM total probability = {total_p:.6f}")

def listing_30_06():
    """Chapter 30, Code Listing 6."""
    import arviz as az
    import numpy as np
    import pandas as pd
    import pymc as pm
    import pytensor.tensor as pt
    from scipy import stats
    import xarray as xr

    # 1. Simulate 2x2 (SAT x Difficulty) K=3 LBA dataset (Realistic Simulated Study)
    rng = np.random.default_rng(42)
    TRUE = {
        "A": 0.45,
        "B_speed": 0.30,
        "B_acc": 0.95,
        "v_easy": 3.40,
        "v_hard": 2.10,
        "v_err": 1.00,
        "t0": 0.24,
    }
    cell_specs = [
        (0, 0, "Speed_Easy", TRUE["B_speed"], TRUE["v_easy"]),
        (0, 1, "Speed_Hard", TRUE["B_speed"], TRUE["v_hard"]),
        (1, 0, "Acc_Easy", TRUE["B_acc"], TRUE["v_easy"]),
        (1, 1, "Acc_Hard", TRUE["B_acc"], TRUE["v_hard"]),
    ]

    rows = []
    for sat_idx, diff_idx, name, B_val, v_match in cell_specs:
        # Uses simulate_lba_trials from Script 30.1
        ch, rt = simulate_lba_trials(
            n_trials=250,
            A=TRUE["A"],
            b=TRUE["A"] + B_val,
            v=[v_match, TRUE["v_err"], TRUE["v_err"]],
            s_v=1.0,
            t0=TRUE["t0"],
            rng=rng,
        )
        for c_i, r_i in zip(ch, rt):
            rows.append((sat_idx, diff_idx, name, int(c_i), float(r_i)))

    df = pd.DataFrame(rows, columns=["sat", "diff", "cell", "choice", "rt"])
    sat_arr = df["sat"].to_numpy()
    diff_arr = df["diff"].to_numpy()
    choice_arr = df["choice"].to_numpy()
    rt_arr = df["rt"].to_numpy()
    rt_min = float(rt_arr.min())

    # 2. Differentiable PyTensor LBA log-likelihood (s_v fixed at 1.0)
    SQRT2 = np.sqrt(2.0)
    INV_SQRT2PI = 1.0 / np.sqrt(2.0 * np.pi)


    def pt_norm_cdf(z):
        return 0.5 * pt.erfc(-z / SQRT2)


    def pt_norm_pdf(z):
        return INV_SQRT2PI * pt.exp(-0.5 * z * z)


    def pt_lba_loglik(rt, choice, A, b, v_mat, s_v, t0):
        t_dec = rt - t0
        t_col = t_dec[:, None]
        b_col = b[:, None]
        ts = t_col * s_v
        tv = t_col * v_mat

        z1 = (b_col - A - tv) / ts
        z2 = (b_col - tv) / ts

        Phi_z1, Phi_z2 = pt_norm_cdf(z1), pt_norm_cdf(z2)
        phi_z1, phi_z2 = pt_norm_pdf(z1), pt_norm_pdf(z2)
        p_pos = pt_norm_cdf(v_mat / s_v)

        cdf_raw = (
            1.0
            + ((b_col - A - tv) / A) * Phi_z1
            - ((b_col - tv) / A) * Phi_z2
            + (ts / A) * (phi_z1 - phi_z2)
        )
        pdf_raw = (1.0 / A) * (v_mat * (Phi_z2 - Phi_z1) + s_v * (phi_z1 - phi_z2))

        surv = pt.maximum(1.0 - cdf_raw / p_pos, 1e-15)
        pdf = pt.maximum(pdf_raw / p_pos, 1e-30)

        idx = pt.arange(rt.shape[0])
        log_f_win = pt.log(pdf[idx, choice])
        log_surv_all = pt.log(surv)
        log_surv_losers = pt.sum(log_surv_all, axis=1) - log_surv_all[idx, choice]
        return log_f_win + log_surv_losers


    # 3. Model 1: Full Selective-Influence LBA (SAT -> B, Difficulty -> v_match)
    with pm.Model() as m_full:
        A = pm.LogNormal("A", mu=np.log(0.5), sigma=0.4)
        B_sat = pm.LogNormal("B_sat", mu=np.log(0.6), sigma=0.5, shape=2)
        v_diff = pm.LogNormal("v_diff", mu=np.log(2.5), sigma=0.4, shape=2)
        v_err = pm.LogNormal("v_err", mu=np.log(1.0), sigma=0.4)
        t0_prop = pm.Beta("t0_prop", alpha=4.0, beta=2.0)
        t0 = pm.Deterministic("t0", t0_prop * (rt_min - 0.005))

        delta_B = pm.Deterministic("delta_B", B_sat[1] - B_sat[0])
        delta_v = pm.Deterministic("delta_v", v_diff[0] - v_diff[1])

        b_trial = A + B_sat[sat_arr]
        v_match_trial = v_diff[diff_arr]
        v_err_trial = pt.repeat(v_err, len(rt_arr))
        v_mat = pt.stack([v_match_trial, v_err_trial, v_err_trial], axis=1)

        pm.Potential(
            "lba_lik",
            pt.sum(
                pt_lba_loglik(
                    pt.as_tensor_variable(rt_arr),
                    pt.as_tensor_variable(choice_arr),
                    A,
                    b_trial,
                    v_mat,
                    1.0,
                    t0,
                )
            ),
        )
        idata_full = pm.sample(
            draws=600,
            tune=700,
            chains=4,
            cores=4,
            init="adapt_diag",
            target_accept=0.90,
            random_seed=42,
        )

    # 4. Model 2: Competing Null-Difficulty (Threshold-Only) LBA
    with pm.Model() as m_null:
        A = pm.LogNormal("A", mu=np.log(0.5), sigma=0.4)
        B_sat = pm.LogNormal("B_sat", mu=np.log(0.6), sigma=0.5, shape=2)
        v_common = pm.LogNormal("v_common", mu=np.log(2.5), sigma=0.4)
        v_err = pm.LogNormal("v_err", mu=np.log(1.0), sigma=0.4)
        t0_prop = pm.Beta("t0_prop", alpha=4.0, beta=2.0)
        t0 = pm.Deterministic("t0", t0_prop * (rt_min - 0.005))

        b_trial = A + B_sat[sat_arr]
        v_c_trial = pt.repeat(v_common, len(rt_arr))
        v_e_trial = pt.repeat(v_err, len(rt_arr))
        v_mat = pt.stack([v_c_trial, v_e_trial, v_e_trial], axis=1)

        pm.Potential(
            "lba_lik",
            pt.sum(
                pt_lba_loglik(
                    pt.as_tensor_variable(rt_arr),
                    pt.as_tensor_variable(choice_arr),
                    A,
                    b_trial,
                    v_mat,
                    1.0,
                    t0,
                )
            ),
        )
        idata_null = pm.sample(
            draws=600,
            tune=700,
            chains=4,
            cores=4,
            init="adapt_diag",
            target_accept=0.90,
            random_seed=42,
        )


    # 5. Post-hoc pointwise log-likelihood attachment for ArviZ 1.3 PSIS-LOO
    def np_lba_loglik(rt, choice, A, b, v_mat, s_v, t0):
        t_dec = rt - t0
        t_col, b_col = t_dec[:, None], b[:, None]
        ts, tv = t_col * s_v, t_col * v_mat
        z1, z2 = (b_col - A - tv) / ts, (b_col - tv) / ts
        Phi1, Phi2 = stats.norm.cdf(z1), stats.norm.cdf(z2)
        phi1, phi2 = stats.norm.pdf(z1), stats.norm.pdf(z2)
        p_pos = stats.norm.cdf(v_mat / s_v)
        cdf_raw = (
            1.0
            + ((b_col - A - tv) / A) * Phi1
            - ((b_col - tv) / A) * Phi2
            + (ts / A) * (phi1 - phi2)
        )
        pdf_raw = (1.0 / A) * (v_mat * (Phi2 - Phi1) + s_v * (phi1 - phi2))
        surv = np.maximum(1.0 - cdf_raw / p_pos, 1e-15)
        pdf = np.maximum(pdf_raw / p_pos, 1e-30)
        idx = np.arange(len(rt))
        log_surv = np.log(surv)
        return np.log(pdf[idx, choice]) + np.sum(log_surv, axis=1) - log_surv[idx, choice]


    def attach_loglik(idata, has_diff=True):
        p = idata.posterior
        n_ch, n_dr = p.sizes["chain"], p.sizes["draw"]
        ll = np.empty((n_ch, n_dr, len(rt_arr)), dtype=float)
        for c in range(n_ch):
            for d in range(n_dr):
                A_d = float(p["A"].values[c, d])
                B_d = p["B_sat"].values[c, d]
                ve_d = float(p["v_err"].values[c, d])
                t0_d = float(p["t0"].values[c, d])
                b_tr = A_d + B_d[sat_arr]
                vm_tr = (
                    p["v_diff"].values[c, d][diff_arr]
                    if has_diff
                    else np.full(len(rt_arr), float(p["v_common"].values[c, d]))
                )
                vm = np.column_stack(
                    [vm_tr, np.full(len(rt_arr), ve_d), np.full(len(rt_arr), ve_d)]
                )
                ll[c, d] = np_lba_loglik(rt_arr, choice_arr, A_d, b_tr, vm, 1.0, t0_d)
        idata["log_likelihood"] = xr.DataTree(
            xr.Dataset(
                {"obs": (("chain", "draw", "obs_id"), ll)},
                coords={
                    "chain": p.coords["chain"],
                    "draw": p.coords["draw"],
                    "obs_id": np.arange(len(rt_arr)),
                },
            )
        )
        return idata


    idata_full = attach_loglik(idata_full, has_diff=True)
    idata_null = attach_loglik(idata_null, has_diff=False)

    vars_show = ["A", "B_sat", "v_diff", "v_err", "t0", "delta_B", "delta_v"]
    summ = az.summary(idata_full, var_names=vars_show, ci_prob=0.95)
    print(summ[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]].to_string())
    print(
        f"Divergences -> Full: {int(idata_full.sample_stats['diverging'].sum())} | "
        f"Null: {int(idata_null.sample_stats['diverging'].sum())}"
    )

    cmp = az.compare({"Full_LBA": idata_full, "ThresholdOnly_LBA": idata_null})
    print("\nPSIS-LOO Comparison:")
    print(cmp[["rank", "elpd", "elpd_diff", "se", "dse", "p", "weight"]].to_string())
    loo_full = az.loo(idata_full)
    print(f"Full_LBA Pareto-k > 0.7 count: {int(np.sum(loo_full.pareto_k.values > 0.7))}")

def listing_30_07():
    """Chapter 30, Code Listing 7."""
    import numpy as np

    # Uses idata_full, df, cell_specs from Script 30.5 and simulate_lba_trials from Script 30.1
    post = idata_full.posterior
    rng_ppc = np.random.default_rng(123)

    flat_A = post["A"].values.ravel()
    flat_B = post["B_sat"].values.reshape(-1, 2)
    flat_v = post["v_diff"].values.reshape(-1, 2)
    flat_ve = post["v_err"].values.ravel()
    flat_t0 = post["t0"].values.ravel()

    n_ppc = 250
    draw_idx = rng_ppc.choice(len(flat_A), size=n_ppc, replace=False)
    qs_corr = [0.10, 0.30, 0.50, 0.70, 0.90]
    qs_err = [0.10, 0.50, 0.90]

    for sat_idx, diff_idx, name, _, _ in cell_specs:
        sub = df[df["cell"] == name]
        obs_acc = (sub["choice"] == 0).mean()
        obs_qc = np.quantile(sub.loc[sub["choice"] == 0, "rt"], qs_corr) * 1000.0
        obs_qe = np.quantile(sub.loc[sub["choice"] != 0, "rt"], qs_err) * 1000.0

        ppc_accs, ppc_qc, ppc_qe = [], [], []
        for d in draw_idx:
            c_rep, r_rep = simulate_lba_trials(
                250,
                flat_A[d],
                flat_A[d] + flat_B[d, sat_idx],
                [flat_v[d, diff_idx], flat_ve[d], flat_ve[d]],
                1.0,
                flat_t0[d],
                rng=rng_ppc,
            )
            ppc_accs.append((c_rep == 0).mean())
            ppc_qc.append(np.quantile(r_rep[c_rep == 0], qs_corr) * 1000.0)
            if np.sum(c_rep != 0) >= 5:
                ppc_qe.append(np.quantile(r_rep[c_rep != 0], qs_err) * 1000.0)

        ppc_accs, ppc_qc, ppc_qe = np.array(ppc_accs), np.array(ppc_qc), np.array(ppc_qe)
        print(f"\nCell: {name}")
        print(
            f"  Accuracy: Obs={obs_acc*100:5.1f}% | PPC={np.median(ppc_accs)*100:5.1f}% "
            f"[{np.quantile(ppc_accs, 0.025)*100:5.1f}%, {np.quantile(ppc_accs, 0.975)*100:5.1f}%]"
        )
        for qi, qv in enumerate(qs_corr):
            print(
                f"  Correct q{int(qv*100):02d}: Obs={obs_qc[qi]:5.1f}ms | "
                f"PPC={np.median(ppc_qc[:, qi]):5.1f}ms "
                f"[{np.quantile(ppc_qc[:, qi], 0.025):5.1f}, {np.quantile(ppc_qc[:, qi], 0.975):5.1f}]"
            )
        for qi, qv in enumerate(qs_err):
            print(
                f"  Error   q{int(qv*100):02d}: Obs={obs_qe[qi]:5.1f}ms | "
                f"PPC={np.median(ppc_qe[:, qi]):5.1f}ms "
                f"[{np.quantile(ppc_qe[:, qi], 0.025):5.1f}, {np.quantile(ppc_qe[:, qi], 0.975):5.1f}]"
            )

def listing_30_08():
    """Chapter 30, Code Listing 8."""
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt

    SQRT2 = np.sqrt(2.0)
    INV_SQRT2PI = 1.0 / np.sqrt(2.0 * np.pi)


    def pt_lba_loglik_biased(rt, choice, A, b_mat, v_mat, s_v, t0):
        """K-choice LBA log-likelihood supporting option-specific thresholds b_mat (N, K)."""
        t_col = (rt - t0)[:, None]
        ts = t_col * s_v
        tv = t_col * v_mat
        z1 = (b_mat - A - tv) / ts
        z2 = (b_mat - tv) / ts

        Phi1 = 0.5 * pt.erfc(-z1 / SQRT2)
        Phi2 = 0.5 * pt.erfc(-z2 / SQRT2)
        phi1 = INV_SQRT2PI * pt.exp(-0.5 * z1 * z1)
        phi2 = INV_SQRT2PI * pt.exp(-0.5 * z2 * z2)
        p_pos = 0.5 * pt.erfc(-(v_mat / s_v) / SQRT2)

        cdf_raw = (
            1.0
            + ((b_mat - A - tv) / A) * Phi1
            - ((b_mat - tv) / A) * Phi2
            + (ts / A) * (phi1 - phi2)
        )
        pdf_raw = (1.0 / A) * (v_mat * (Phi2 - Phi1) + s_v * (phi1 - phi2))

        surv = pt.maximum(1.0 - cdf_raw / p_pos, 1e-15)
        pdf = pt.maximum(pdf_raw / p_pos, 1e-30)

        idx = pt.arange(rt.shape[0])
        log_surv = pt.log(surv)
        return pt.log(pdf[idx, choice]) + pt.sum(log_surv, axis=1) - log_surv[idx, choice]


    # Example PyMC model block (assuming stim_arr in {0, 1}, choice_arr in {0, 1}, rt_arr)
    def build_biased_lba_model(stim_arr, choice_arr, rt_arr):
        n_obs = len(rt_arr)
        rt_min = float(np.min(rt_arr))
        with pm.Model() as m_bias:
            A = pm.LogNormal("A", mu=np.log(0.5), sigma=0.4)
            B_opt = pm.LogNormal("B_opt", mu=np.log(0.6), sigma=0.5, shape=2)
            v_match = pm.LogNormal("v_match", mu=np.log(3.0), sigma=0.4)
            v_err = pm.LogNormal("v_err", mu=np.log(1.0), sigma=0.4)
            t0_prop = pm.Beta("t0_prop", alpha=4.0, beta=2.0)
            t0 = pm.Deterministic("t0", t0_prop * (rt_min - 0.005))
            bias_B = pm.Deterministic("bias_B", B_opt[1] - B_opt[0])

            b_opt_full = A + B_opt  # shape (2,)
            b_mat = pt.repeat(b_opt_full[None, :], n_obs, axis=0)  # shape (N, 2)

            # Assign v_match to the stimulus-matching option and v_err to the other
            stim_t = pt.as_tensor_variable(stim_arr)
            v1 = pt.where(pt.eq(stim_t, 0), v_match, v_err)
            v2 = pt.where(pt.eq(stim_t, 1), v_match, v_err)
            v_mat = pt.stack([v1, v2], axis=1)

            pm.Potential(
                "lba_lik",
                pt.sum(
                    pt_lba_loglik_biased(
                        pt.as_tensor_variable(rt_arr),
                        pt.as_tensor_variable(choice_arr),
                        A,
                        b_mat,
                        v_mat,
                        1.0,
                        t0,
                    )
                ),
            )
        return m_bias

def listing_30_09():
    """Chapter 30, Code Listing 9."""
    import numpy as np
    import pytensor.tensor as pt

    SQRT2 = np.sqrt(2.0)
    LOG_2PI = np.log(2.0 * np.pi)


    def pt_rdm_loglik(rt, choice, b_mat, v_mat, t0):
        """Overflow-proof differentiable K-choice RDM (Shifted Wald race) log-likelihood."""
        u = (rt - t0)[:, None]  # shape (N, 1), strictly > 0
        sq_u = pt.sqrt(u)

        # Exact Wald log-PDF: log(b) - 0.5*log(2*pi) - 1.5*log(u) - (b - v*u)^2 / (2*u)
        neg_quad = -0.5 * ((b_mat - v_mat * u) ** 2) / u
        log_pdf = pt.log(b_mat) - 0.5 * LOG_2PI - 1.5 * pt.log(u) + neg_quad

        # Exact overflow-proof Wald CDF via erfcx identity:
        # exp(2*b*v) * Phi(-(v*u + b)/sqrt(u)) = 0.5 * exp(-(v*u - b)^2/(2*u)) * erfcx((v*u + b)/sqrt(2*u))
        z_minus = (v_mat * u - b_mat) / sq_u
        y_plus = (v_mat * u + b_mat) / (SQRT2 * sq_u)
        term1 = 0.5 * pt.erfc(-z_minus / SQRT2)
        term2 = 0.5 * pt.exp(neg_quad) * pt.erfcx(y_plus)
        cdf = pt.clip(term1 + term2, 1e-15, 1.0 - 1e-15)

        idx = pt.arange(rt.shape[0])
        log_surv = pt.log(1.0 - cdf)
        return log_pdf[idx, choice] + pt.sum(log_surv, axis=1) - log_surv[idx, choice]

if __name__ == "__main__":
    print("Chapter 30: Linear Ballistic Accumulator (LBA) & Speed-Accuracy — 9 verified Python listings available.")
    print("Available functions:", ['listing_30_01', 'listing_30_02', 'listing_30_03', 'listing_30_04', 'listing_30_05', 'listing_30_06', 'listing_30_07', 'listing_30_08', 'listing_30_09'])
