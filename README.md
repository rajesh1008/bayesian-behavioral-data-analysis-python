# Bayesian Data Analysis for the Behavioral Sciences — Python Code Repository

Chapter-wise executable Python 3.12 code (`NumPy`, `SciPy`, `Pandas`, `Matplotlib`, `PyMC`, `Bambi`, `ArviZ`), reusable Bayesian algorithm libraries, simulated behavioral datasets, interactive Jupyter notebooks, and automated `pytest` unit tests accompanying the 36-chapter textbook (built as an independent Python-first self-study companion expanding NPTEL `106104844`, Prof. Himanshu Yadav, IIT Kanpur).

## Quickstart
```bash
git clone https://github.com/rajesh1008/bayesian-behavioral-data-analysis-python.git
cd bayesian-behavioral-data-analysis-python
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v tests/
```

## Repository Layout
- `chapters/` — All **36 chapter-wise Python scripts** (`ch01_*.py` through `ch36_*.py`) with every textbook listing wrapped in clean callable functions.
- `src/` — Verified core libraries: `bayesian_behavioral_lab.py` (Volumes I–II: conjugacy, grid, importance sampling, log-space MH, Leapfrog HMC, K-fold ELPD, Meng–Wong Bridge Sampling, DDM, ABC) and `advanced_behavioral_bayesian_lab.py` (Volumes III–IV: ROPE+HDI, causal DAG simulations, ordinal, ZIP, censored Weibull, RBF GP, SDT, Rescorla–Wagner RL, LBA, Bayesian A/B Expected Loss).
- `notebooks/` — 6 executed Jupyter notebooks covering the full modeling pipeline.
- `datasets/` — Reproducible simulated behavioral datasets (`lexical_decision_simulated.csv`, `kanpur_road_accidents_simulated.csv`).
- `tests/` — Automated `pytest` suite verifying mathematical & numerical recovery.

## Chapter-Wise Python Code Index (Chapters 1–36)

| Chapter | Topic | Python File | Code Listings |
|---|---|---|---|
| Ch 01 | Mathematical & Python Foundations | [ch01_math_python_foundations.py](chapters/ch01_math_python_foundations.py) | 16 |
| Ch 02 | Probability Axioms & Random Variables | [ch02_probability_axioms_random_variables.py](chapters/ch02_probability_axioms_random_variables.py) | 9 |
| Ch 03 | Discrete Probability Models (Binomial & Poisson) | [ch03_discrete_probability_models.py](chapters/ch03_discrete_probability_models.py) | 12 |
| Ch 04 | Continuous Probability Models (Normal, LogNormal, Beta) | [ch04_continuous_probability_models.py](chapters/ch04_continuous_probability_models.py) | 11 |
| Ch 05 | Likelihood Functions, Conditional Probability & Bayes' Theorem | [ch05_likelihood_conditional_bayes.py](chapters/ch05_likelihood_conditional_bayes.py) | 11 |
| Ch 06 | Bayesian Updating, Prior Sensitivity & Sequential Learning | [ch06_bayesian_updating_sequential_learning.py](chapters/ch06_bayesian_updating_sequential_learning.py) | 13 |
| Ch 07 | Prior & Posterior Predictive Checks and Workflow | [ch07_predictive_checks_workflow.py](chapters/ch07_predictive_checks_workflow.py) | 7 |
| Ch 08 | The Art and Science of Specifying Priors | [ch08_specifying_priors.py](chapters/ch08_specifying_priors.py) | 7 |
| Ch 09 | Analytical Conjugacy, Grid Approximation & Importance Sampling | [ch09_conjugacy_grid_importance_sampling.py](chapters/ch09_conjugacy_grid_importance_sampling.py) | 9 |
| Ch 10 | MCMC: Metropolis-Hastings & Diagnostics | [ch10_mcmc_metropolis_hastings_diagnostics.py](chapters/ch10_mcmc_metropolis_hastings_diagnostics.py) | 6 |
| Ch 11 | Hamiltonian Monte Carlo (HMC), NUTS & PyMC/Bambi | [ch11_hmc_nuts_pymc_bambi.py](chapters/ch11_hmc_nuts_pymc_bambi.py) | 6 |
| Ch 12 | Bayesian Linear & LogNormal Regression | [ch12_bayesian_linear_lognormal_regression.py](chapters/ch12_bayesian_linear_lognormal_regression.py) | 5 |
| Ch 13 | Logistic & Poisson Generalized Linear Models | [ch13_logistic_poisson_glms.py](chapters/ch13_logistic_poisson_glms.py) | 7 |
| Ch 14 | Multiple Predictors, Interactions & Nested Contrasts | [ch14_multiple_regression_interactions_contrasts.py](chapters/ch14_multiple_regression_interactions_contrasts.py) | 7 |
| Ch 15 | Information Theory, ELPD & Cross-Validation | [ch15_information_theory_elpd_crossvalidation.py](chapters/ch15_information_theory_elpd_crossvalidation.py) | 10 |
| Ch 16 | Bayes Factors, Hypothesis Testing & Bridge Sampling | [ch16_bayes_factors_bridge_sampling.py](chapters/ch16_bayes_factors_bridge_sampling.py) | 7 |
| Ch 17 | Bayesian Hierarchical Models & Individual Differences | [ch17_hierarchical_models_individual_differences.py](chapters/ch17_hierarchical_models_individual_differences.py) | 5 |
| Ch 18 | Computational Cognitive Modeling (DDM), Theory Testing & ABC | [ch18_cognitive_modeling_theory_testing_beyond.py](chapters/ch18_cognitive_modeling_theory_testing_beyond.py) | 6 |
| Ch 19 | Bayesian Experimental Design, Power & ROPE+HDI | [ch19_experimental_design_power_precision.py](chapters/ch19_experimental_design_power_precision.py) | 9 |
| Ch 20 | Causal Inference, DAGs, Confounding & Colliders | [ch20_causal_inference_dags.py](chapters/ch20_causal_inference_dags.py) | 13 |
| Ch 21 | Ordinal, Multinomial & Categorical Models | [ch21_ordinal_multinomial_models.py](chapters/ch21_ordinal_multinomial_models.py) | 9 |
| Ch 22 | Robust Student-t, Shifted LogNormal & Mixture Models | [ch22_robust_shifted_mixture_models.py](chapters/ch22_robust_shifted_mixture_models.py) | 8 |
| Ch 23 | Zero-Inflated, Hurdle & Overdispersed Count Models | [ch23_zero_inflated_hurdle_counts.py](chapters/ch23_zero_inflated_hurdle_counts.py) | 9 |
| Ch 24 | Survival Analysis & Right-Censored Behavioral Data | [ch24_survival_censored_data.py](chapters/ch24_survival_censored_data.py) | 7 |
| Ch 25 | Missing Data, Measurement Error & Item Response Theory | [ch25_missing_data_measurement_error_irt.py](chapters/ch25_missing_data_measurement_error_irt.py) | 11 |
| Ch 26 | Longitudinal Learning Curves & Gaussian Processes | [ch26_longitudinal_learning_curves_gp.py](chapters/ch26_longitudinal_learning_curves_gp.py) | 7 |
| Ch 27 | Crossed Random Effects & Maximal Models | [ch27_crossed_random_effects_maximal.py](chapters/ch27_crossed_random_effects_maximal.py) | 12 |
| Ch 28 | Signal Detection Theory (SDT) & Hierarchical ROC | [ch28_signal_detection_theory_roc.py](chapters/ch28_signal_detection_theory_roc.py) | 12 |
| Ch 29 | Reinforcement Learning & Computational Psychiatry | [ch29_reinforcement_learning_bandits.py](chapters/ch29_reinforcement_learning_bandits.py) | 11 |
| Ch 30 | Linear Ballistic Accumulator (LBA) & Speed-Accuracy | [ch30_lba_sequential_sampling_sat.py](chapters/ch30_lba_sequential_sampling_sat.py) | 9 |
| Ch 31 | Bayesian Psychophysics, MPTs & Memory Decay | [ch31_psychophysics_mpt_memory_decay.py](chapters/ch31_psychophysics_mpt_memory_decay.py) | 8 |
| Ch 32 | Advanced MCMC Diagnostics, E-BFMI & Scaling | [ch32_advanced_mcmc_engineering_scaling.py](chapters/ch32_advanced_mcmc_engineering_scaling.py) | 8 |
| Ch 33 | Healthcare, Adaptive Clinical Trials & N-of-1 Cases | [ch33_case_studies_healthcare_clinical.py](chapters/ch33_case_studies_healthcare_clinical.py) | 10 |
| Ch 34 | Tech Bayesian A/B Testing, UX & Prospect Theory Cases | [ch34_case_studies_tech_ab_fintech.py](chapters/ch34_case_studies_tech_ab_fintech.py) | 10 |
| Ch 35 | Scientific Reporting (BARG), Pre-Registration & Multiverse | [ch35_scientific_reporting_barg_workflow.py](chapters/ch35_scientific_reporting_barg_workflow.py) | 8 |
| Ch 36 | 50 Grand Synthesis Thought Experiments Verification | [ch36_grand_synthesis_thought_experiments.py](chapters/ch36_grand_synthesis_thought_experiments.py) | 7 |
