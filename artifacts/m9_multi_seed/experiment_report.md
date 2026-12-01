# Taxi RL — Automated Experiment Report

## 1. Experiment Overview

This report summarizes the multi-seed Taxi reinforcement-learning
experiment, including evaluation on two separate reset-seed sets
and analysis of greedy-policy diversity.

- Training seeds: 42, 43, 44, 45, 46
- Number of training seeds: 5
- Training episodes per seed: 10000
- Evaluation episodes per set: 1000
- Original evaluation seed: 10000
- Independent evaluation seed: 20000
- Learning algorithm: Q-learning
- Baseline: Random policy
- Environment states: 500
- Actions per state: 6

## 2. Training Results

| Metric | Mean | Standard Deviation | 95% CI |
|---|---:|---:|---:|
| Training success rate | 97.83% | 0.0008 | 97.73% to 97.93% |

## 3. Original Evaluation Set

Evaluation reset seed: 10000

| Metric | Q-learning | Random Policy |
|---|---:|---:|
| Success rate (95% CI) | 100.00% to 100.00% | 4.80% to 4.80% |
| Average reward (95% CI) | 7.911 to 7.911 | -768.138 to -768.138 |
| Average steps (95% CI) | 13.089 to 13.089 | 196.323 to 196.323 |

## 4. Independent Evaluation Set

Evaluation reset seed: 20000

| Metric | Q-learning | Random Policy |
|---|---:|---:|
| Success rate (95% CI) | 100.00% to 100.00% | 5.00% to 5.00% |
| Average reward (95% CI) | 7.742 to 7.742 | -770.462 to -770.462 |
| Average steps (95% CI) | 13.258 to 13.258 | 196.268 to 196.268 |

## 5. Evaluation-Set Comparison

| Metric | Original Q-learning | Independent Q-learning |
|---|---:|---:|
| Success rate | 100.00% | 100.00% |
| Average reward | 7.911 | 7.742 |
| Average steps | 13.089 | 13.258 |

The independent evaluation uses a different reset-seed range from
the original evaluation. Similar performance across the two 
non-overlapping reset-seed sequences suggests that the learned policies 
are robust to variation in episode initialization within the same 
environment configuration. This does not establish generalization to 
different environment configurations or transition dynamics.

## 6. Greedy-Policy Diversity

The greedy policy for each trained model is obtained by selecting
the action with the highest Q-value in each state.

Pairwise policy disagreement is calculated as the proportion of
states in which two models select different greedy actions.

### Overall policy-diversity results

| Metric | Result |
|---|---:|
| Number of trained models | 5 |
| Number of pairwise comparisons | 10 |
| States compared per pair | 500 |
| Mean pairwise disagreement | 14.06% |
| Minimum pairwise disagreement | 12.20% |
| Maximum pairwise disagreement | 16.40% |

### Pairwise comparisons

|   seed_a |   seed_b |   different_actions |   total_states | disagreement_rate   |
|---------:|---------:|--------------------:|---------------:|:--------------------|
|       42 |       43 |                  66 |            500 | 13.20%              |
|       42 |       44 |                  72 |            500 | 14.40%              |
|       42 |       45 |                  82 |            500 | 16.40%              |
|       42 |       46 |                  63 |            500 | 12.60%              |
|       43 |       44 |                  68 |            500 | 13.60%              |
|       43 |       45 |                  74 |            500 | 14.80%              |
|       43 |       46 |                  70 |            500 | 14.00%              |
|       44 |       45 |                  61 |            500 | 12.20%              |
|       44 |       46 |                  66 |            500 | 13.20%              |
|       45 |       46 |                  81 |            500 | 16.20%              |

### Per-seed disagreement

|   seed | mean_disagreement_with_other_models   |
|-------:|:--------------------------------------|
|     42 | 14.15%                                |
|     43 | 13.90%                                |
|     44 | 13.35%                                |
|     45 | 14.90%                                |
|     46 | 14.00%                                |

![Pairwise Policy Disagreement](policy_diversity_comparison.png)

### Interpretation

The five trained models have different numerical Q-tables and
different greedy policies.

The mean pairwise disagreement is **14.06%**,
meaning that, on average, two models select different actions in
approximately 14.06% of the 500 states.

Despite this policy variation, all five models achieved
100.00% success on the original evaluation
set and 100.00% on the independent
evaluation set.

This indicates that different training runs can learn different
greedy action selections while achieving equivalent observed
performance on the evaluated episodes.

The disagreement metric compares all states equally. It does not
measure how frequently the differing states are visited during
actual episodes, nor does it establish that the policies are
equally effective in every possible state.

## 7. Interpretation of Overall Performance

Across 5 training seeds, Q-learning achieved:

- Original evaluation success rate: **100.00%**
- Independent evaluation success rate: **100.00%**
- Original average reward: **7.911**
- Independent average reward: **7.742**

The random policy achieved success rates of
**4.80%** and
**5.00%** on the original and
independent evaluation sets, respectively.

The confidence intervals in this report are calculated across
training seeds using Student's t-distribution. They describe
between-seed variability; they are not confidence intervals
calculated from pooled individual evaluation episodes.

When all observed seed-level success rates are identical, the
estimated between-seed standard deviation is zero. This should not
be interpreted as proof that the underlying success probability
has no uncertainty.

## 8. Reproducibility

Training seeds:

42, 43, 44, 45, 46

Original evaluation seed: 10000

Independent evaluation seed: 20000

The two evaluation sets use separate reset-seed ranges. The same
evaluation conditions are applied to each trained model within
each set.

Policy diversity is calculated from the saved Q-tables using
greedy action selection across all environment states.

## 9. Generated Artifacts

- `multi_seed_results.csv`
- `multi_seed_summary.csv`
- `policy_pairwise_disagreement.csv`
- `policy_seed_disagreement.csv`
- `policy_diversity_summary.csv`
- `success_rate_comparison.png`
- `policy_diversity_comparison.png`
- `experiment_report.md`

![Success Rate Comparison](success_rate_comparison.png)
