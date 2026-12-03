import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
"""Unit test suite verifying every computational Bayesian algorithm and Bambi/PyMC workflow."""
import numpy as np
from scipy import stats
import bambi as bmb
import arviz as az
from bayesian_behavioral_lab import (
    generate_lexical_decision_dataset,
    generate_kanpur_accidents_dataset,
    beta_binomial_update,
    gamma_poisson_sequential_update,
    grid_approximation_beta_binomial,
    importance_sampling_beta_binomial,
    metropolis_hastings_lognormal_mu,
    hmc_normal_mean,
    compute_elpd_kfold_beta_binomial,
    bridge_sampling_1d,
    simulate_ddm,
    abc_rejection_normal_mean,
)


def test_conjugate_and_sequential_equivalence():
    a, b = beta_binomial_update(90, 10, 219, 250)
    assert (a, b) == (309, 41)
    # Sequential vs batch Gamma-Poisson equivalence (Kanpur L24 counts)
    counts = [45, 65, 70, 62, 70]
    hist = gamma_poisson_sequential_update(10.0, 0.2, counts)
    a_seq, b_seq = hist[-1]
    assert np.isclose(a_seq, 10.0 + sum(counts))
    assert np.isclose(b_seq, 0.2 + len(counts))


def test_grid_and_importance_sampling_match_exact():
    # Exact Beta(309, 41) mean = 309/350 = 0.882857
    exact_mean = 309 / 350
    grid, w = grid_approximation_beta_binomial(219, 250, 90, 10, n_grid=4000)
    grid_mean = float(np.sum(grid * w))
    assert abs(grid_mean - exact_mean) < 1e-4

    is_res = importance_sampling_beta_binomial(219, 250, 90, 10, n_draws=12000, seed=42)
    assert abs(is_res["mean"] - exact_mean) < 0.003
    assert is_res["ess"] > 2000


def test_metropolis_hastings_lognormal_recovery():
    rng = np.random.default_rng(123)
    rt = rng.lognormal(5.7, 0.3, size=500)
    res = metropolis_hastings_lognormal_mu(rt, sigma_known=0.3, n_iter=3500, burn_in=800, seed=42)
    # Analytical posterior mean for Normal log_rt with known sigma=0.3 and N(6, 0.5) prior
    prec_lik = 500 / (0.3**2)
    prec_pr = 1 / (0.5**2)
    exact_mu = (prec_lik * np.mean(np.log(rt)) + prec_pr * 6.0) / (prec_lik + prec_pr)
    assert abs(res["mean"] - exact_mu) < 0.01
    assert 0.25 < res["accept_rate"] < 0.85


def test_hmc_leapfrog_matches_exact_normal_posterior():
    rng = np.random.default_rng(7)
    y = rng.normal(800.0, 50.0, size=500)
    res = hmc_normal_mean(y, sigma_known=50.0, prior_mu=600.0, prior_sd=150.0, n_iter=1200, burn_in=250, seed=42)
    prec_lik = 500 / (50.0**2)
    prec_pr = 1 / (150.0**2)
    exact_mu = (prec_lik * np.mean(y) + prec_pr * 600.0) / (prec_lik + prec_pr)
    exact_sd = np.sqrt(1.0 / (prec_lik + prec_pr))
    assert abs(res["mean"] - exact_mu) < 0.6
    assert abs(res["sd"] - exact_sd) < 0.5
    assert res["accept_rate"] > 0.70


def test_kfold_elpd_prefers_calibrated_prior():
    rng = np.random.default_rng(42)
    y = rng.binomial(100, 0.80, size=10)
    weak = compute_elpd_kfold_beta_binomial(y, 100, 6, 4, k_folds=5, n_draws=2000, seed=42)
    dogmatic_wrong = compute_elpd_kfold_beta_binomial(y, 100, 600, 400, k_folds=5, n_draws=2000, seed=42)
    assert weak["elpd"] > dogmatic_wrong["elpd"] + 2.0


def test_bridge_sampling_matches_exact_marginal_likelihood():
    # Normal-Normal model: y_bar = 10, se = 2, prior mu ~ Normal(0, 5)
    # Exact marginal likelihood: Normal(10 | 0, sqrt(2^2 + 5^2))
    y_bar, se, pr_sd = 10.0, 2.0, 5.0
    exact_log_ml = float(stats.norm.logpdf(y_bar, 0.0, np.sqrt(se**2 + pr_sd**2)))
    post_var = 1.0 / (1.0 / se**2 + 1.0 / pr_sd**2)
    post_mu = post_var * (y_bar / se**2)
    rng = np.random.default_rng(42)
    draws = rng.normal(post_mu, np.sqrt(post_var), size=6000)

    def log_unnorm(mu):
        return float(stats.norm.logpdf(y_bar, mu, se) + stats.norm.logpdf(mu, 0.0, pr_sd))

    est_log_ml = bridge_sampling_1d(draws, log_unnorm, seed=42)
    assert abs(est_log_ml - exact_log_ml) < 0.02


def test_ddm_and_abc_sanity():
    rts, choices = simulate_ddm(v=2.0, a=1.0, z=0.5, t_er=0.25, n_trials=250, seed=42)
    assert np.all(rts > 0.25)
    assert np.mean(choices) > 0.70

    rng = np.random.default_rng(42)
    y = rng.normal(420.0, 50.0, size=40)
    abc = abc_rejection_normal_mean(y, sigma_known=50.0, prior_mu=400.0, prior_sd=100.0, eps=4.0, seed=42)
    assert abc["n_accepted"] > 100
    assert abs(abc["mean"] - np.mean(y)) < 12.0


def test_bambi_hierarchical_and_loo_pipeline():
    df = generate_lexical_decision_dataset(n_subjects=12, trials_per_subject=30, seed=42)
    words = df[df["is_word"] == 1].copy()
    m1 = bmb.Model("log_rt ~ freq_c + (1 | subject)", words)
    idata1 = m1.fit(draws=300, tune=300, chains=2, idata_kwargs={"log_likelihood": True}, progressbar=False, random_seed=42)
    m0 = bmb.Model("log_rt ~ 1 + (1 | subject)", words)
    idata0 = m0.fit(draws=300, tune=300, chains=2, idata_kwargs={"log_likelihood": True}, progressbar=False, random_seed=42)
    comp = az.compare({"freq": idata1, "null": idata0})
    assert comp.index[0] == "freq"
    # Verify negative frequency slope (higher frequency -> faster RT)
    slope_mean = float(idata1.posterior["freq_c"].mean())
    assert slope_mean < -0.02
