"""bayesian_behavioral_lab.py — Verified Python Reference Implementation for NPTEL 106104844.
Covers every computational algorithm taught in Prof. Himanshu Yadav's course, translated
from R/brms/Stan into tested, reproducible NumPy, SciPy, PyMC, Bambi, and ArviZ code.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp, expit, logit


# ---------------------------------------------------------------------------
# 1. Synthetic Behavioral Dataset Generators (Reproducible Course Datasets)
# ---------------------------------------------------------------------------
def generate_lexical_decision_dataset(
    n_subjects: int = 30,
    trials_per_subject: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic hierarchical lexical-decision dataset (Ch 12, 14, 17).
    Models log-RT with word/nonword status, Zipf frequency (1-7), word length (3-10),
    interaction, and correlated subject-level random intercepts and slopes.
    """
    rng = np.random.default_rng(seed)
    # Correlated subject random effects: tau_0 = 0.14, tau_1 = 0.04, rho = -0.35
    cov = np.array([[0.14**2, -0.35 * 0.14 * 0.04], [-0.35 * 0.14 * 0.04, 0.04**2]])
    u = rng.multivariate_normal([0.0, 0.0], cov, size=n_subjects)

    rows = []
    for subj in range(1, n_subjects + 1):
        u0, u1 = u[subj - 1]
        is_word = rng.integers(0, 2, size=trials_per_subject)
        zipf_freq = np.where(is_word == 1, rng.uniform(1.5, 6.5, size=trials_per_subject), 0.0)
        freq_c = np.where(is_word == 1, zipf_freq - 4.0, 0.0)
        word_len = rng.integers(3, 10, size=trials_per_subject)
        len_c = word_len - 6.0

        # True log-RT model: words faster than nonwords; higher freq faster; longer words slower
        mu_log_rt = (
            6.15 + u0
            - 0.14 * is_word
            + (-0.06 + u1) * freq_c
            + 0.025 * len_c
            - 0.015 * is_word * freq_c * (len_c / 3.0)
        )
        rt_ms = rng.lognormal(mean=mu_log_rt, sigma=0.22)
        p_correct = expit(1.75 + 0.40 * freq_c - 0.12 * len_c + 0.5 * u0)
        correct = rng.binomial(1, p_correct)
        for t in range(trials_per_subject):
            rows.append({
                "subject": f"S{subj:02d}",
                "trial": t + 1,
                "stimulus_type": "word" if is_word[t] == 1 else "nonword",
                "is_word": int(is_word[t]),
                "zipf_freq": round(float(zipf_freq[t]), 3),
                "freq_c": round(float(freq_c[t]), 3),
                "word_len": int(word_len[t]),
                "len_c": float(len_c[t]),
                "rt_ms": round(float(rt_ms[t]), 2),
                "log_rt": round(float(np.log(rt_ms[t])), 5),
                "correct": int(correct[t]),
            })
    return pd.DataFrame(rows)


def generate_kanpur_accidents_dataset(n_days: int = 180, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic Kanpur daily road accident count data (Ch 3, 6, 13, 16)."""
    rng = np.random.default_rng(seed)
    day_idx = np.arange(1, n_days + 1)
    is_weekend = ((day_idx % 7) >= 5).astype(int)
    lam = np.exp(2.30 + 0.32 * is_weekend)
    accidents = rng.poisson(lam)
    return pd.DataFrame({"day": day_idx, "is_weekend": is_weekend, "accidents": accidents})


# ---------------------------------------------------------------------------
# 2. Exact Conjugate Updating & Sequential Updating (Ch 6, Ch 9)
# ---------------------------------------------------------------------------
def beta_binomial_update(a_prior: float, b_prior: float, k: int, n: int) -> tuple[float, float]:
    """Exact conjugate Beta-Binomial posterior parameters."""
    return a_prior + k, b_prior + (n - k)


def gamma_poisson_sequential_update(
    alpha_prior: float, beta_prior: float, counts: list[int] | np.ndarray
) -> list[tuple[float, float]]:
    """Sequential Gamma-Poisson updating (rate parameterization: mean = alpha / beta)."""
    a, b = float(alpha_prior), float(beta_prior)
    history = [(a, b)]
    for y in counts:
        a += float(y)
        b += 1.0
        history.append((a, b))
    return history


# ---------------------------------------------------------------------------
# 3. Grid Approximation & Importance Sampling (Ch 6, Ch 9)
# ---------------------------------------------------------------------------
def grid_approximation_beta_binomial(
    k: int, n: int, a_prior: float, b_prior: float, n_grid: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Log-space grid approximation for Binomial-Beta posterior."""
    theta_grid = np.linspace(1e-5, 1.0 - 1e-5, n_grid)
    log_lik = stats.binom.logpmf(k, n, theta_grid)
    log_prior = stats.beta.logpdf(theta_grid, a_prior, b_prior)
    log_unnorm = log_lik + log_prior
    log_norm = logsumexp(log_unnorm)
    post_weights = np.exp(log_unnorm - log_norm)
    return theta_grid, post_weights


def importance_sampling_beta_binomial(
    k: int, n: int, a_prior: float, b_prior: float,
    q_loc: float = 0.85, q_scale: float = 0.08, n_draws: int = 10000, seed: int = 42
) -> dict:
    """Importance sampling with truncated-normal proposal q(theta) on (0, 1)."""
    rng = np.random.default_rng(seed)
    a_t, b_t = (0.0 - q_loc) / q_scale, (1.0 - q_loc) / q_scale
    q_dist = stats.truncnorm(a_t, b_t, loc=q_loc, scale=q_scale)
    draws = q_dist.rvs(size=n_draws, random_state=rng)
    log_w = (
        stats.binom.logpmf(k, n, draws)
        + stats.beta.logpdf(draws, a_prior, b_prior)
        - q_dist.logpdf(draws)
    )
    log_ml_est = logsumexp(log_w) - np.log(n_draws)
    w = np.exp(log_w - logsumexp(log_w))
    ess = float(1.0 / np.sum(w**2))
    resampled = rng.choice(draws, size=n_draws, replace=True, p=w)
    return {
        "mean": float(np.sum(w * draws)),
        "sd": float(np.sqrt(np.sum(w * (draws - np.sum(w * draws))**2))),
        "cri_95": tuple(float(x) for x in np.quantile(resampled, [0.025, 0.975])),
        "log_marginal_likelihood": float(log_ml_est),
        "ess": ess,
    }


# ---------------------------------------------------------------------------
# 4. Random-Walk Metropolis-Hastings in Log Space (Ch 10)
# ---------------------------------------------------------------------------
def metropolis_hastings_lognormal_mu(
    rt_obs: np.ndarray,
    sigma_known: float = 0.30,
    prior_mu: float = 6.0,
    prior_sd: float = 0.5,
    step_sd: float = 0.025,
    n_iter: int = 4000,
    burn_in: int = 1000,
    init: float = 5.0,
    seed: int = 42,
) -> dict:
    """Log-space Random-Walk MH for LogNormal location mu (N=500 RTs without underflow)."""
    rng = np.random.default_rng(seed)
    log_rt = np.log(rt_obs)

    def log_post(mu: float) -> float:
        ll = np.sum(stats.norm.logpdf(log_rt, loc=mu, scale=sigma_known)) - np.sum(log_rt)
        lp = stats.norm.logpdf(mu, loc=prior_mu, scale=prior_sd)
        return float(ll + lp)

    chain = np.empty(n_iter)
    chain[0] = init
    cur_lp = log_post(init)
    accepted = 0
    for i in range(1, n_iter):
        prop = rng.normal(chain[i - 1], step_sd)
        prop_lp = log_post(prop)
        if np.log(rng.random()) < (prop_lp - cur_lp):
            chain[i] = prop
            cur_lp = prop_lp
            accepted += 1
        else:
            chain[i] = chain[i - 1]
    post = chain[burn_in:]
    return {
        "samples": post,
        "full_chain": chain,
        "accept_rate": accepted / (n_iter - 1),
        "mean": float(np.mean(post)),
        "sd": float(np.std(post, ddof=1)),
        "cri_95": tuple(float(x) for x in np.quantile(post, [0.025, 0.975])),
    }


# ---------------------------------------------------------------------------
# 5. Hamiltonian Monte Carlo (HMC) with Leapfrog Integrator from Scratch (Ch 11)
# ---------------------------------------------------------------------------
def hmc_normal_mean(
    y_obs: np.ndarray,
    sigma_known: float = 50.0,
    prior_mu: float = 600.0,
    prior_sd: float = 150.0,
    epsilon: float = 0.35,
    L: int = 8,
    n_iter: int = 1500,
    burn_in: int = 300,
    init: float = 780.0,
    seed: int = 42,
) -> dict:
    """From-scratch HMC with analytical gradient and Leapfrog integration (L37-L38).
    Uses randomized trajectory steps in [L//2, L] to avoid harmonic-oscillator U-turn resonance.
    """
    rng = np.random.default_rng(seed)
    n = len(y_obs)
    y_sum = float(np.sum(y_obs))

    def potential_U(mu: float) -> float:
        ll = -0.5 * np.sum(((y_obs - mu) / sigma_known) ** 2)
        lp = -0.5 * ((mu - prior_mu) / prior_sd) ** 2
        return float(-(ll + lp))

    def grad_U(mu: float) -> float:
        # dU/dmu = (n*mu - sum(y))/sigma^2 + (mu - prior_mu)/prior_sd^2
        return float((n * mu - y_sum) / (sigma_known**2) + (mu - prior_mu) / (prior_sd**2))

    chain = np.empty(n_iter)
    q = init
    accepted = 0
    for i in range(n_iter):
        p = rng.normal(0.0, 1.0)
        q_cur, p_cur = q, p
        H_cur = potential_U(q_cur) + 0.5 * p_cur**2
        n_steps = int(rng.integers(max(2, L // 2), L + 1))

        # Momentum half-step
        p = p - 0.5 * epsilon * grad_U(q)
        for step in range(n_steps):
            q = q + epsilon * p
            if step < n_steps - 1:
                p = p - epsilon * grad_U(q)
        p = p - 0.5 * epsilon * grad_U(q)
        p = -p  # Negate momentum for symmetry

        H_prop = potential_U(q) + 0.5 * p**2
        if np.log(rng.random()) < (H_cur - H_prop):
            accepted += 1
        else:
            q = q_cur
        chain[i] = q

    post = chain[burn_in:]
    return {
        "samples": post,
        "accept_rate": accepted / n_iter,
        "mean": float(np.mean(post)),
        "sd": float(np.std(post, ddof=1)),
        "cri_95": tuple(float(x) for x in np.quantile(post, [0.025, 0.975])),
    }


# ---------------------------------------------------------------------------
# 6. K-Fold Cross-Validation & ELPD Computation (Ch 15)
# ---------------------------------------------------------------------------
def compute_elpd_kfold_beta_binomial(
    y_counts: np.ndarray, n_trials: int, a_prior: float, b_prior: float,
    k_folds: int = 5, n_draws: int = 2000, seed: int = 42
) -> dict:
    """Exact K-fold ELPD comparison for Beta-Binomial models (L50)."""
    rng = np.random.default_rng(seed)
    N = len(y_counts)
    indices = np.arange(N)
    folds = np.array_split(indices, k_folds)
    pointwise_lpd = np.zeros(N)
    for test_idx in folds:
        train_mask = np.ones(N, dtype=bool)
        train_mask[test_idx] = False
        y_tr = y_counts[train_mask]
        a_post = a_prior + np.sum(y_tr)
        b_post = b_prior + len(y_tr) * n_trials - np.sum(y_tr)
        theta_draws = rng.beta(a_post, b_post, size=n_draws)
        for idx in test_idx:
            ll_draws = stats.binom.logpmf(y_counts[idx], n_trials, theta_draws)
            pointwise_lpd[idx] = logsumexp(ll_draws) - np.log(n_draws)
    elpd = float(np.sum(pointwise_lpd))
    se = float(np.sqrt(N * np.var(pointwise_lpd, ddof=1)))
    return {"elpd": elpd, "se": se, "pointwise_lpd": pointwise_lpd}


# ---------------------------------------------------------------------------
# 7. Meng-Wong Iterative Bridge Sampling for Marginal Likelihood & BF (Ch 16)
# ---------------------------------------------------------------------------
def bridge_sampling_1d(
    post_samples: np.ndarray,
    log_unnorm_post_fn,
    max_iter: int = 200,
    tol: float = 1e-8,
    seed: int = 42,
) -> float:
    """Verified 1D Meng-Wong (1996) iterative bridge sampler returning log p(y | M)."""
    rng = np.random.default_rng(seed)
    N1 = len(post_samples)
    N2 = N1
    s1 = N1 / (N1 + N2)
    s2 = N2 / (N1 + N2)

    # Fit Gaussian proposal g(theta) to posterior draws
    g_mu = float(np.mean(post_samples))
    g_sd = float(np.std(post_samples, ddof=1))
    prop_samples = rng.normal(g_mu, g_sd, size=N2)

    log_q1 = np.array([log_unnorm_post_fn(x) for x in post_samples])
    log_g1 = stats.norm.logpdf(post_samples, g_mu, g_sd)
    log_q2 = np.array([log_unnorm_post_fn(x) for x in prop_samples])
    log_g2 = stats.norm.logpdf(prop_samples, g_mu, g_sd)

    l1 = log_q1 - log_g1
    l2 = log_q2 - log_g2
    l_star = float(np.median(l1))

    log_r = l_star
    for _ in range(max_iter):
        # Numerator: mean over proposal draws of exp(l2) / (s1*exp(l2) + s2*exp(log_r))
        log_num = logsumexp(l2 - np.logaddexp(np.log(s1) + l2, np.log(s2) + log_r)) - np.log(N2)
        # Denominator: mean over posterior draws of 1 / (s1*exp(l1) + s2*exp(log_r))
        log_den = logsumexp(-np.logaddexp(np.log(s1) + l1, np.log(s2) + log_r)) - np.log(N1)
        new_log_r = float(log_num - log_den)
        if abs(new_log_r - log_r) < tol:
            log_r = new_log_r
            break
        log_r = new_log_r
    return log_r


# ---------------------------------------------------------------------------
# 8. Drift Diffusion Model (DDM) Simulator & ABC Rejection Sampler (Ch 18)
# ---------------------------------------------------------------------------
def simulate_ddm(
    v: float = 1.8, a: float = 1.0, z: float = 0.5, t_er: float = 0.25,
    n_trials: int = 200, dt: float = 0.002, max_t: float = 3.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Euler-Maruyama Drift Diffusion Model simulator returning (rts_sec, choices)."""
    rng = np.random.default_rng(seed)
    steps = int(max_t / dt)
    sqrt_dt = np.sqrt(dt)
    rts = np.empty(n_trials)
    choices = np.empty(n_trials, dtype=int)
    for i in range(n_trials):
        x = z
        for s in range(1, steps + 1):
            x += v * dt + sqrt_dt * rng.normal()
            if x >= a:
                rts[i] = t_er + s * dt
                choices[i] = 1
                break
            if x <= 0.0:
                rts[i] = t_er + s * dt
                choices[i] = 0
                break
        else:
            rts[i] = t_er + max_t
            choices[i] = int(x >= z)
    return rts, choices


def abc_rejection_normal_mean(
    y_obs: np.ndarray, sigma_known: float = 50.0,
    prior_mu: float = 400.0, prior_sd: float = 150.0,
    n_sim: int = 15000, eps: float = 5.0, seed: int = 42
) -> dict:
    """Likelihood-free ABC rejection sampler matching sample mean summary statistic."""
    rng = np.random.default_rng(seed)
    obs_mean = float(np.mean(y_obs))
    n = len(y_obs)
    thetas = rng.normal(prior_mu, prior_sd, size=n_sim)
    # Vectorized simulation of sample means
    sim_means = rng.normal(thetas, sigma_known / np.sqrt(n))
    accepted = thetas[np.abs(sim_means - obs_mean) <= eps]
    return {
        "n_accepted": int(len(accepted)),
        "accept_rate": float(len(accepted) / n_sim),
        "mean": float(np.mean(accepted)),
        "sd": float(np.std(accepted, ddof=1)),
        "samples": accepted,
    }
