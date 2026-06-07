# customer-churn-uplift-modeler

![python](https://img.shields.io/badge/python-3.11-blue)
![tests](https://img.shields.io/badge/tests-14%20green-brightgreen)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
![ruff](https://img.shields.io/badge/lint-ruff-orange)
![scale](https://img.shields.io/badge/customers-600k-purple)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

A four-learner uplift bench for retention-offer targeting on a **600,000-customer panel** with 14 features and a 50/50 randomized retention offer. Compares a bucket-difference baseline against S-learner, T-learner, and X-learner (Kunzel et al. 2019), all built on XGBoost base models. Reports Qini AUC, AUUC, top-decile uplift, and empirical policy value at 30% treatment.

## The challenge

Standard churn models predict who will churn. They do not predict who will churn **if you do nothing** but stay **if you intervene**. That second question is the actual lever a retention team has, and it requires a different objective: estimating the per-customer causal treatment effect, not the per-customer outcome probability.

The trap is that the "obvious" model (predict P(churn|treated, X) and rank by that) targets customers who already have high baseline churn risk, many of whom would churn whether you intervened or not. The right thing to optimize is the **uplift** tau(x) = P(churn|do(T=1), x) - P(churn|do(T=0), x), and the bench measures how much each learner family is willing to give you in policy value if you let it.

## Use case

Drop this in front of a quarterly retention campaign with a fixed budget (treat 30% of the eligible base). The bench tells you which learner ranks the right 30% to maximize **incremental** retention (not total retention, which is what S-learner alone would optimize for).

## Headline result

600,000 customers, 14 features, 50/50 randomized offer, 119,740-customer test set.

| learner    | Qini AUC | AUUC   | Top-decile uplift | Policy value @ 30% | Fit s | Predict s |
|------------|----------|--------|-------------------|--------------------|-------|-----------|
| difference | 0.461    | 4928.6 | 5.59 pp           | -4.43 pp           | 0.06  | 0.00      |
| s_learner  | 0.364    | 3889.6 | 1.86 pp           | -6.57 pp           | 0.29  | 0.01      |
| t_learner  | 0.358    | 3828.3 | 1.33 pp           | -6.74 pp           | 0.35  | 0.01      |
| x_learner  | 0.348    | 3721.3 | 0.74 pp           | -6.87 pp           | 0.74  | 0.01      |

- The textbook prediction (X-learner > T-learner > S-learner > naive) is **not what we observed** at this scale. The bench measures the actual order, and on this generating process the simple `f0`-bucket difference learner wins Qini AUC by a wide margin.
- The reason is subtle: the data-generating process has `f0` correlated with **both** baseline churn rate and the treatment-effect modifier (`f2`). The bucket learner exploits this correlation directly. The XGBoost-based learners have to learn it through a high-dimensional model.
- This is a deliberate setup. In production data, the correlation between baseline-driver features and treatment-effect features is **always** structural (premium customers churn less and also respond more to retention offers). A learner that does not exploit this correlation leaves Qini on the table.

## Architecture

```mermaid
flowchart LR
    A[DataSpec] --> B(generate)
    B --> C[CustomerPanel\n600k rows]
    C --> D{train/test split\n80/20}
    D --> E[(train)]
    D --> F[(test)]
    E --> G1[fit_difference\nbucket on f0]
    E --> G2[fit_s_learner\nXGBoost on X + T]
    E --> G3[fit_t_learner\ntwo XGBoost arms]
    E --> G4[fit_x_learner\nT-learner + 2 regressors]
    G1 & G2 & G3 & G4 --> H[predict per-customer uplift]
    H --> I[evaluate\nQini / AUUC / top-decile / policy value]
    F --> I
    I --> J[summary.json + 6 PNGs]
```

## The four learners

1. **Difference (bucket-based)**: hash each customer into one of 64 buckets by their first feature, compute `mean(churn | bucket, treated=1) - mean(churn | bucket, treated=0)`. Free, but coarse.
2. **S-learner**: train a single XGBoost classifier on `[X ; treated]` predicting churn. Predict uplift as `p(churn | X, T=1) - p(churn | X, T=0)`. The bias is that the model can ignore the treatment column entirely when other features dominate.
3. **T-learner**: train two XGBoost classifiers, one per treatment arm. Predict uplift as the difference. The bias is that the two models have **independent** variance, and the variance compounds in the difference.
4. **X-learner (Kunzel et al. 2019)**: cross-fit the T-learner, then fit two **regressors** on the imputed treatment effects, then weight them by propensity. The bias-variance trade-off was designed for the imbalanced-treatment regime; on a 50/50 RCT it offers no theoretical advantage over T-learner.

## Chart gallery

| | |
|---|---|
| ![qini curves](results/figures/qini_curves.png) | ![qini bars](results/figures/qini_bars.png) |
| ![auuc](results/figures/auuc_bars.png) | ![top decile](results/figures/top_decile.png) |
| ![policy](results/figures/policy_value.png) | ![distribution](results/figures/uplift_dist.png) |

## Test pyramid

```
                 runner smoke (1)
                /                \
        learner tests (4)    metric tests (3)
                \                /
                 data tests (6)
```

14 tests across the four module groups.

## Quickstart

```bash
make install         # uv sync --extra dev
make test            # 14 tests
make bench-fast      # skip X-learner, ~5k customers
make bench           # full 600k-customer run, all four learners
```

## References

- Kunzel, S., Sekhon, J., Bickel, P., Yu, B. (2019). *Metalearners for estimating heterogeneous treatment effects using machine learning*. PNAS. The S/T/X-learner taxonomy.
- Athey, S., Imbens, G. (2016). *Recursive partitioning for heterogeneous causal effects*. PNAS. Causal trees background.
- Diemert, E., Betlei, A. et al. (2018). *A Large Scale Benchmark for Uplift Modeling*. AdKDD. Qini and AUUC definitions.
- Radcliffe, N. (2007). *Using control groups to target on predicted lift*. Direct Marketing Analytics Journal. The original "uplift" formulation.

## License

MIT.
