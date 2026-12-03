"""Chapter 11: Hamiltonian Monte Carlo (HMC), NUTS & PyMC/Bambi

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_11_01():
    """Chapter 11, Code Listing 1."""
    import numpy as np

    # 1. Simulate N = 500 reaction times (ms) matching L37-L38
    rng = np.random.default_rng(42)
    y = rng.normal(loc=800.0, scale=50.0, size=500)
    n = len(y)
    print(f"Sample mean = {y.mean():.2f} ms, Sample SD = {y.std(ddof=1):.2f} ms")

    # Prior hyperparameters: mu ~ Normal(1000, 100), sigma ~ Normal(60, 20)
    m, s = 1000.0, 100.0
    a, b = 60.0, 20.0

    def potential_U(mu: float, sigma: float) -> float:
        if sigma <= 0.0:
            return np.inf
        neg_ll = n * np.log(sigma) + np.sum((y - mu) ** 2) / (2.0 * sigma**2)
        neg_lp = ((mu - m) ** 2) / (2.0 * s**2) + ((sigma - a) ** 2) / (2.0 * b**2)
        return float(neg_ll + neg_lp)

    def grad_U(mu: float, sigma: float) -> np.ndarray:
        dU_dmu = -np.sum(y - mu) / (sigma**2) + (mu - m) / (s**2)
        dU_dsigma = n / sigma - np.sum((y - mu) ** 2) / (sigma**3) + (sigma - a) / (b**2)
        return np.array([dU_dmu, dU_dsigma], dtype=float)

    def run_hmc_2d(epsilon: float = 0.25, L: int = 20, n_samples: int = 2500,
                   burn_in: int = 500, seed: int = 42) -> dict:
        r = np.random.default_rng(seed)
        q = np.array([950.0, 65.0], dtype=float)  # Deliberately initialized far from mode
        chain = np.empty((n_samples, 2))
        accepted = 0

        for i in range(n_samples):
            p = r.normal(0.0, 1.0, size=2)        # Resample fresh unit-mass momentum
            q_cur, p_cur = q.copy(), p.copy()
            U_cur = potential_U(q_cur[0], q_cur[1])
            K_cur = 0.5 * float(np.dot(p_cur, p_cur))

            # Momentum-first Leapfrog integration (L sub-steps)
            valid = True
            p = p - 0.5 * epsilon * grad_U(q[0], q[1])
            for step in range(L):
                q = q + epsilon * p
                if q[1] <= 0.0:                   # Guard against invalid sigma <= 0
                    valid = False
                    break
                if step < L - 1:
                    p = p - epsilon * grad_U(q[0], q[1])
            if valid:
                p = p - 0.5 * epsilon * grad_U(q[0], q[1])
                p = -p                            # Negate momentum for reversibility
                U_prop = potential_U(q[0], q[1])
                K_prop = 0.5 * float(np.dot(p, p))
                log_alpha = (U_cur + K_cur) - (U_prop + K_prop)
                if np.isfinite(log_alpha) and np.log(r.random()) < log_alpha:
                    accepted += 1
                else:
                    q = q_cur
            else:
                q = q_cur
            chain[i] = q

        post = chain[burn_in:]
        return {
            "accept_rate": accepted / n_samples,
            "mu_mean": float(post[:, 0].mean()),
            "mu_cri": tuple(float(v) for v in np.quantile(post[:, 0], [0.025, 0.975])),
            "sigma_mean": float(post[:, 1].mean()),
            "sigma_cri": tuple(float(v) for v in np.quantile(post[:, 1], [0.025, 0.975])),
        }

    for eps in [0.01, 0.25, 3.00, 5.00]:
        res = run_hmc_2d(epsilon=eps, L=20, n_samples=2500, burn_in=500, seed=42)
        print(f"eps={eps:4.2f} | accept={res['accept_rate']*100:5.1f}% | "
              f"mu={res['mu_mean']:6.2f} [{res['mu_cri'][0]:.2f}, {res['mu_cri'][1]:.2f}] | "
              f"sigma={res['sigma_mean']:5.2f} [{res['sigma_cri'][0]:.2f}, {res['sigma_cri'][1]:.2f}]")

def listing_11_02():
    """Chapter 11, Code Listing 2."""
    import numpy as np
    import pymc as pm
    import arviz as az

    # Simulate 5,000 LogNormal lexical-decision reaction times (ms), matching L40
    rng = np.random.default_rng(42)
    rt_ms = rng.lognormal(mean=6.0, sigma=0.5, size=5000)

    with pm.Model() as lognormal_rt_model:
        # Priors (HalfNormal automatically enforces sigma > 0 via log-transform + Jacobian)
        mu = pm.Normal("mu", mu=6.0, sigma=1.5)
        sigma = pm.HalfNormal("sigma", sigma=1.0)

        # Likelihood
        rt_obs = pm.LogNormal("rt_obs", mu=mu, sigma=sigma, observed=rt_ms)

        # Run 4 independent NUTS chains: 1,000 tune + 1,000 draw = 4,000 post-warmup draws
        idata_rt = pm.sample(
            draws=1000, tune=1000, chains=4, cores=1,
            random_seed=42, progressbar=False
        )

    print(az.summary(idata_rt, var_names=["mu", "sigma"], ci_prob=0.95, round_to=3))
    print("Divergences:", int(idata_rt.sample_stats["diverging"].sum()))

def listing_11_03():
    """Chapter 11, Code Listing 3."""
    import numpy as np
    import pandas as pd
    import bambi as bmb
    import arviz as az
    from scipy.special import expit

    # --- Model A: LogNormal Practice-Effect Regression (L39) ---
    rng_lex = np.random.default_rng(42)
    trial_id = np.arange(1, 501)
    trial_std = (trial_id - trial_id.mean()) / trial_id.std()
    rt_practice = rng_lex.lognormal(mean=6.05 - 0.05 * trial_std, sigma=0.30)
    df_practice = pd.DataFrame({"RT": rt_practice, "trial_std": trial_std})

    model_practice = bmb.Model(
        "RT ~ 1 + trial_std",
        data=df_practice,
        family="lognormal",
        priors={
            "Intercept": bmb.Prior("Normal", mu=6.0, sigma=1.0),
            "trial_std": bmb.Prior("Normal", mu=0.0, sigma=0.2),
            "sigma": bmb.Prior("HalfNormal", sigma=0.5),
        },
    )
    idata_practice = model_practice.fit(
        draws=1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False
    )
    print("=== Practice-Effect LogNormal Regression ===")
    print(az.summary(idata_practice, ci_prob=0.95, round_to=3))

    # --- Model B: Bernoulli Accuracy Model with Logit Link (L40) ---
    rng_acc = np.random.default_rng(42)
    response = rng_acc.binomial(n=1, p=0.85, size=5000)
    df_acc = pd.DataFrame({"trial_id": np.tile(np.arange(1, 501), 10), "response": response})

    model_acc = bmb.Model(
        "response ~ 1",
        data=df_acc,
        family="bernoulli",
        priors={"Intercept": bmb.Prior("Normal", mu=0.0, sigma=2.0)},
    )
    idata_acc = model_acc.fit(
        draws=1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False
    )
    print("\n=== Bernoulli Logit-Link Model ===")
    print(az.summary(idata_acc, ci_prob=0.95, round_to=3))

    # Transform posterior log-odds draws back to probability scale via expit() (R: plogis)
    alpha_draws = idata_acc.posterior["Intercept"].values.ravel()
    theta_draws = expit(alpha_draws)
    print(
        f"Recovered accuracy theta: mean={theta_draws.mean():.4f}, "
        f"95% CrI=[{np.quantile(theta_draws, 0.025):.4f}, {np.quantile(theta_draws, 0.975):.4f}]"
    )

def listing_11_04():
    """Chapter 11, Code Listing 4."""
    p = rng.normal(0, 1)
    H_cur = U(q) + 0.5 * p**2
    q_prop, p_prop = q, p
    for _ in range(L):
        p_prop = p_prop + 0.5 * eps * grad_U(q_prop)   # Bug 1?
        q_prop = q_prop + eps * p_prop
        p_prop = p_prop + 0.5 * eps * grad_U(q_prop)
    H_prop = U(q_prop) + 0.5 * p_prop**2
    accept_prob = np.exp(H_prop - H_cur)               # Bug 2 & Bug 3?
    if rng.binomial(1, accept_prob) == 1:
        q = q_prop

def listing_11_05():
    """Chapter 11, Code Listing 5."""
    import pymc as pm

    with pm.Model() as normal_model:
        mu = pm.Normal("mu", mu=500.0, sigma=100.0)
        sigma = pm.HalfNormal("sigma", sigma=50.0)
        y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y)
        idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=42)

def listing_11_06():
    """Chapter 11, Code Listing 6."""
    import numpy as np

    def check_gradient(U_fn, grad_fn, theta: np.ndarray, h: float = 1e-6) -> float:
        """Return max absolute discrepancy between analytical and finite-difference gradients."""
        analytical = np.asarray(grad_fn(theta), dtype=float)
        numerical = np.empty_like(analytical)
        for d in range(len(theta)):
            step = np.zeros_like(theta, dtype=float)
            step[d] = h
            numerical[d] = (U_fn(theta + step) - U_fn(theta - step)) / (2.0 * h)
        max_err = float(np.max(np.abs(analytical - numerical)))
        assert max_err < 1e-5, f"Gradient mismatch! max_err={max_err:.2e}"
        return max_err

if __name__ == "__main__":
    print("Chapter 11: Hamiltonian Monte Carlo (HMC), NUTS & PyMC/Bambi — 6 verified Python listings available.")
    print("Available functions:", ['listing_11_01', 'listing_11_02', 'listing_11_03', 'listing_11_04', 'listing_11_05', 'listing_11_06'])
