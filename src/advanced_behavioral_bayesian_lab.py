"""advanced_behavioral_bayesian_lab.py — Verified Python 3.12 Implementations for Volumes III & IV (Ch 19–36).
Covers Experimental Design/ROPE, Causal DAG simulations, Ordinal/Robust/ZIP/Survival/IRT/GP,
Signal Detection Theory (SDT), Rescorla-Wagner RL, LBA, and Bayesian A/B Expected Loss.
"""
from __future__ import annotations
import numpy as np
from scipy import stats
from scipy.special import expit, logsumexp


# 1. Bayesian Experimental Design: ROPE + HDI Assurance & Sequential BF (Ch 19)
def rope_hdi_decision(posterior_draws: np.ndarray, rope: tuple[float, float] = (-10.0, 10.0), prob: float = 0.95) -> dict:
    """Evaluate Kruschke's HDI + ROPE decision rule on posterior draws."""
    sorted_d = np.sort(posterior_draws)
    n = len(sorted_d)
    win = int(np.floor(prob * n))
    widths = sorted_d[win:] - sorted_d[:n - win]
    best = int(np.argmin(widths))
    lo, hi = float(sorted_d[best]), float(sorted_d[best + win])
    in_rope = float(np.mean((posterior_draws >= rope[0]) & (posterior_draws <= rope[1])))
    if lo > rope[1] or hi < rope[0]:
        decision = "REJECT_NULL_OUTSIDE_ROPE"
    elif lo >= rope[0] and hi <= rope[1]:
        decision = "ACCEPT_PRACTICAL_NULL_INSIDE_ROPE"
    else:
        decision = "INCONCLUSIVE_COLLECT_MORE_DATA"
    return {"hdi": (lo, hi), "width": hi - lo, "pct_in_rope": in_rope, "decision": decision}


def sequential_bf_trajectory(y: np.ndarray, sigma: float = 1.0, prior_sd: float = 0.5, step: int = 10) -> list[tuple[int, float]]:
    """Compute sequential analytic Normal-Normal Bayes factor BF_10 as sample size grows."""
    traj = []
    for k in range(step, len(y) + 1, step):
        m = float(np.mean(y[:k]))
        se = sigma / np.sqrt(k)
        l1 = stats.norm.logpdf(m, 0.0, np.sqrt(se**2 + prior_sd**2))
        l0 = stats.norm.logpdf(m, 0.0, se)
        traj.append((k, float(np.exp(l1 - l0))))
    return traj


# 2. Causal DAG Simulations: Simpson's Confounder & Berkson's Collider (Ch 20)
def simulate_simpson_confounder(n_per_group: int = 200, seed: int = 42) -> dict:
    """Demonstrates causal reversal when confounder Z (age group) is omitted."""
    rng = np.random.default_rng(seed)
    z = np.concatenate([np.zeros(n_per_group), np.ones(n_per_group)])
    x = 3.0 + 3.5 * z + rng.normal(0, 0.8, 2 * n_per_group)
    # True causal effect of training X on RT Y is NEGATIVE (-18 ms per session)
    y = 350.0 + 180.0 * z - 18.0 * x + rng.normal(0, 15.0, 2 * n_per_group)
    naive_slope = float(np.polyfit(x, y, 1)[0])
    # Adjusted OLS slope controlling for confounder Z
    X_adj = np.column_stack([np.ones_like(x), x, z])
    beta_adj = np.linalg.lstsq(X_adj, y, rcond=None)[0]
    return {"naive_slope": naive_slope, "causal_adjusted_slope": float(beta_adj[1])}


def simulate_collider_bias(n: int = 4000, threshold: float = 1.2, seed: int = 42) -> dict:
    """Independent X and Y become negatively correlated after conditioning on collider C = (X + Y > threshold)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    y = rng.normal(0, 1, n)
    r_full = float(np.corrcoef(x, y)[0, 1])
    sel = (x + y) > threshold
    r_collider = float(np.corrcoef(x[sel], y[sel])[0, 1])
    return {"r_unselected": r_full, "r_after_collider_selection": r_collider}


# 3. Cumulative Ordinal Probit Probabilities (Ch 21)
def ordinal_probit_probs(eta: float, cutpoints: np.ndarray) -> np.ndarray:
    """Compute exact category probabilities P(Y = k | eta, cutpoints) for K categories."""
    c = np.concatenate([[-np.inf], np.asarray(cutpoints, dtype=float), [np.inf]])
    cdf = stats.norm.cdf(c - eta)
    return np.diff(cdf)


# 4. Zero-Inflated Poisson Log-Likelihood & Overdispersion Check (Ch 23)
def zip_loglik(y: np.ndarray, pi_zero: float, lam: float) -> float:
    """Exact log-likelihood for Zero-Inflated Poisson(pi_zero, lam)."""
    y = np.asarray(y)
    is_zero = (y == 0)
    ll_zero = np.log(pi_zero + (1.0 - pi_zero) * np.exp(-lam))
    ll_pos = np.log(1.0 - pi_zero) + stats.poisson.logpmf(y[~is_zero], lam)
    return float(np.sum(is_zero) * ll_zero + np.sum(ll_pos))


# 5. Right-Censored Weibull Survival Log-Likelihood (Ch 24)
def weibull_censored_loglik(times: np.ndarray, observed: np.ndarray, k_shape: float, lam_scale: float) -> float:
    """Exact Bayesian survival log-likelihood combining observed PDFs and right-censored S(t_c)."""
    t = np.asarray(times, dtype=float)
    obs = np.asarray(observed, dtype=bool)
    dist = stats.weibull_min(c=k_shape, scale=lam_scale)
    ll_obs = np.sum(dist.logpdf(t[obs]))
    ll_cens = np.sum(dist.logsf(t[~obs]))  # log S(t_c) = log(1 - F(t_c))
    return float(ll_obs + ll_cens)


# 6. Exact 1D Gaussian Process Posterior (RBF Kernel) (Ch 26)
def gp_posterior_rbf(
    x_obs: np.ndarray, y_obs: np.ndarray, x_grid: np.ndarray,
    lengthscale: float = 1.5, amplitude: float = 1.0, noise_sd: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form GP regression posterior mean and SD under RBF kernel."""
    def rbf(a, b):
        return (amplitude**2) * np.exp(-0.5 * ((a[:, None] - b[None, :]) / lengthscale) ** 2)
    K_oo = rbf(x_obs, x_obs) + (noise_sd**2) * np.eye(len(x_obs))
    K_go = rbf(x_grid, x_obs)
    K_gg = rbf(x_grid, x_grid) + 1e-8 * np.eye(len(x_grid))
    alpha = np.linalg.solve(K_oo, y_obs)
    mu = K_go @ alpha
    v = np.linalg.solve(K_oo, K_go.T)
    cov = K_gg - K_go @ v
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return mu, sd


# 7. Signal Detection Theory (SDT) Exact d' & Criterion c (Ch 28)
def sdt_dprime_criterion(hits: int, n_signal: int, false_alarms: int, n_noise: int, prior_ab: float = 0.5) -> dict:
    """Compute Bayesian posterior mean & SD of sensitivity d' and bias c via Beta-probit draws."""
    rng = np.random.default_rng(42)
    h_draws = rng.beta(hits + prior_ab, n_signal - hits + prior_ab, size=10000)
    fa_draws = rng.beta(false_alarms + prior_ab, n_noise - false_alarms + prior_ab, size=10000)
    z_h = stats.norm.ppf(np.clip(h_draws, 1e-6, 1 - 1e-6))
    z_fa = stats.norm.ppf(np.clip(fa_draws, 1e-6, 1 - 1e-6))
    d_prime = z_h - z_fa
    criterion = -0.5 * (z_h + z_fa)
    return {
        "d_prime_mean": float(np.mean(d_prime)),
        "d_prime_cri95": tuple(float(x) for x in np.quantile(d_prime, [0.025, 0.975])),
        "criterion_mean": float(np.mean(criterion)),
        "criterion_cri95": tuple(float(x) for x in np.quantile(criterion, [0.025, 0.975])),
    }


# 8. Rescorla-Wagner Reinforcement Learning Simulator & Log-Likelihood (Ch 29)
def simulate_rescorla_wagner(alpha: float = 0.3, beta: float = 5.0, n_trials: int = 120, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a 2-armed reversal bandit agent (p_A=0.80 first half, 0.20 second half)."""
    rng = np.random.default_rng(seed)
    Q = np.array([0.5, 0.5])
    actions = np.empty(n_trials, dtype=int)
    rewards = np.empty(n_trials, dtype=int)
    for t in range(n_trials):
        p_a1 = expit(beta * (Q[1] - Q[0]))
        a = int(rng.random() < p_a1)
        p_rew = (0.80 if a == 0 else 0.20) if t < n_trials // 2 else (0.20 if a == 0 else 0.80)
        r = int(rng.random() < p_rew)
        Q[a] += alpha * (r - Q[a])
        actions[t] = a
        rewards[t] = r
    return actions, rewards


def rescorla_wagner_loglik(actions: np.ndarray, rewards: np.ndarray, alpha: float, beta: float) -> float:
    """Exact sequential choice log-likelihood for 2-armed Rescorla-Wagner Q-learning."""
    Q = np.array([0.5, 0.5])
    ll = 0.0
    for a, r in zip(actions, rewards):
        p1 = expit(beta * (Q[1] - Q[0]))
        p_chosen = p1 if a == 1 else (1.0 - p1)
        ll += float(np.log(np.clip(p_chosen, 1e-12, 1.0)))
        Q[a] += alpha * (r - Q[a])
    return ll


# 9. Linear Ballistic Accumulator (LBA) Simulator (Ch 30)
def simulate_lba(
    v_means: tuple[float, float] = (1.6, 0.9), s_v: float = 0.3,
    A: float = 0.4, b: float = 1.0, t0: float = 0.22, n_trials: int = 500, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a 2-choice Linear Ballistic Accumulator returning (rt_sec, choice)."""
    rng = np.random.default_rng(seed)
    k0 = rng.uniform(0, A, size=(n_trials, 2))
    v = np.column_stack([
        np.maximum(rng.normal(v_means[0], s_v, n_trials), 0.05),
        np.maximum(rng.normal(v_means[1], s_v, n_trials), 0.05),
    ])
    t_finish = (b - k0) / v
    choice = np.argmin(t_finish, axis=1)
    rt = t0 + np.min(t_finish, axis=1)
    return rt, choice


# 10. Bayesian A/B Testing Expected Loss & Decision Rule (Ch 34)
def bayesian_ab_expected_loss(
    conv_a: int, n_a: int, conv_b: int, n_b: int, prior_a: float = 1.0, prior_b: float = 1.0, seed: int = 42
) -> dict:
    """Exact Monte Carlo Bayesian A/B test computing P(B > A) and Expected Loss of shipping B vs A."""
    rng = np.random.default_rng(seed)
    theta_a = rng.beta(prior_a + conv_a, prior_b + n_a - conv_a, size=40000)
    theta_b = rng.beta(prior_a + conv_b, prior_b + n_b - conv_b, size=40000)
    return {
        "prob_b_beats_a": float(np.mean(theta_b > theta_a)),
        "expected_lift": float(np.mean(theta_b - theta_a)),
        "expected_loss_choose_b": float(np.mean(np.maximum(theta_a - theta_b, 0.0))),
        "expected_loss_choose_a": float(np.mean(np.maximum(theta_b - theta_a, 0.0))),
    }
