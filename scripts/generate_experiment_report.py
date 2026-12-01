
from __future__ import annotations

from pathlib import Path
import sys
import math

import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

M9_DIR = PROJECT_ROOT / "artifacts" / "m9_multi_seed"

RESULTS_FILE = M9_DIR / "multi_seed_results.csv"
SUMMARY_FILE = M9_DIR / "multi_seed_summary.csv"

PAIRWISE_FILE = M9_DIR / "policy_pairwise_disagreement.csv"
PER_SEED_DIVERSITY_FILE = M9_DIR / "policy_seed_disagreement.csv"
DIVERSITY_SUMMARY_FILE = M9_DIR / "policy_diversity_summary.csv"

REPORT_FILE = M9_DIR / "experiment_report.md"
CHART_FILE = M9_DIR / "success_rate_comparison.png"
DIVERSITY_CHART_FILE = M9_DIR / "policy_diversity_comparison.png"


def load_data():
    """Load experiment results and policy-diversity analysis."""

    required_files = [
        RESULTS_FILE,
        SUMMARY_FILE,
        PAIRWISE_FILE,
        PER_SEED_DIVERSITY_FILE,
        DIVERSITY_SUMMARY_FILE,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required experiment artifact not found: {file_path}"
            )

    results = pd.read_csv(RESULTS_FILE)
    summary = pd.read_csv(SUMMARY_FILE)
    pairwise = pd.read_csv(PAIRWISE_FILE)
    per_seed_diversity = pd.read_csv(PER_SEED_DIVERSITY_FILE)
    diversity_summary = pd.read_csv(DIVERSITY_SUMMARY_FILE)

    return (
        results,
        summary,
        pairwise,
        per_seed_diversity,
        diversity_summary,
    )


def confidence_interval(values, confidence=0.95, bounded=False):
    """
    Calculate a t-based confidence interval across training seeds.

    For proportions, use a logit transformation so the interval
    remains within [0, 1].
    """

    values = pd.Series(values).dropna()
    n = len(values)

    if n == 0:
        return float("nan"), float("nan"), float("nan")

    mean = values.mean()

    if n < 2:
        return mean, float("nan"), float("nan")

    if bounded:
        epsilon = 1e-6
        clipped = values.clip(epsilon, 1 - epsilon)

        transformed = clipped.map(
            lambda p: math.log(p / (1 - p))
        )

        transformed_mean = transformed.mean()
        standard_error = transformed.std(ddof=1) / math.sqrt(n)
        critical_value = t.ppf(
            (1 + confidence) / 2,
            df=n - 1,
        )

        margin = critical_value * standard_error

        lower_logit = transformed_mean - margin
        upper_logit = transformed_mean + margin

        lower = 1 / (1 + math.exp(-lower_logit))
        upper = 1 / (1 + math.exp(-upper_logit))

        return mean, lower, upper

    standard_error = values.std(ddof=1) / math.sqrt(n)
    critical_value = t.ppf(
        (1 + confidence) / 2,
        df=n - 1,
    )
    margin = critical_value * standard_error

    return mean, mean - margin, mean + margin


def format_ci(values, percentage=False):
    """Format a 95% confidence interval."""

    _, lower, upper = confidence_interval(
        values,
        bounded=percentage,
    )

    if pd.isna(lower) or pd.isna(upper):
        return "Not available"

    if percentage:
        return f"{lower:.2%} to {upper:.2%}"

    return f"{lower:.3f} to {upper:.3f}"


def generate_chart(results: pd.DataFrame):
    """Generate success-rate comparison chart."""

    categories = [
        "Q-learning\nOriginal",
        "Q-learning\nIndependent",
        "Random\nOriginal",
        "Random\nIndependent",
    ]

    columns = [
        "q_learning_success_rate",
        "independent_q_learning_success_rate",
        "random_success_rate",
        "independent_random_success_rate",
    ]

    means = [results[column].mean() for column in columns]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(categories, means)

    plt.ylabel("Success Rate")
    plt.title("Policy Success Rate Across Evaluation Seed Sets")
    plt.ylim(0, 1.05)

    for bar, value in zip(bars, means):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.1%}",
            ha="center",
        )

    plt.tight_layout()
    plt.savefig(CHART_FILE, dpi=150)
    plt.close()


def generate_diversity_chart(pairwise: pd.DataFrame):
    """Generate pairwise greedy-policy disagreement chart."""

    labels = [
        f"{row.seed_a} vs {row.seed_b}"
        for row in pairwise.itertuples()
    ]

    values = pairwise["disagreement_rate"] * 100

    plt.figure(figsize=(11, 5))
    bars = plt.bar(labels, values)

    plt.ylabel("Different Actions Across States (%)")
    plt.xlabel("Training Seed Pair")
    plt.title("Pairwise Greedy-Policy Disagreement")
    plt.xticks(rotation=45, ha="right")

    upper_limit = max(values.max() * 1.2, 1)
    plt.ylim(0, upper_limit)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + upper_limit * 0.015,
            f"{value:.1f}%",
            ha="center",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(DIVERSITY_CHART_FILE, dpi=150)
    plt.close()


def validate_data(
    results,
    pairwise,
    per_seed_diversity,
    diversity_summary,
):
    """Validate the experiment and policy-diversity data."""

    required_result_columns = [
        "seed",
        "training_episodes",
        "training_success_rate",
        "q_learning_success_rate",
        "q_learning_average_reward",
        "q_learning_average_steps",
        "random_success_rate",
        "random_average_reward",
        "random_average_steps",
        "independent_q_learning_success_rate",
        "independent_q_learning_average_reward",
        "independent_q_learning_average_steps",
        "independent_random_success_rate",
        "independent_random_average_reward",
        "independent_random_average_steps",
    ]

    required_pairwise_columns = [
        "seed_a",
        "seed_b",
        "different_actions",
        "total_states",
        "disagreement_rate",
    ]

    required_seed_columns = [
        "seed",
        "mean_disagreement_with_other_models",
    ]

    required_summary_columns = [
        "number_of_models",
        "number_of_pairs",
        "number_of_states",
        "mean_pairwise_disagreement",
        "minimum_pairwise_disagreement",
        "maximum_pairwise_disagreement",
    ]

    datasets = [
        (results, required_result_columns, "results"),
        (pairwise, required_pairwise_columns, "pairwise diversity"),
        (per_seed_diversity, required_seed_columns, "per-seed diversity"),
        (diversity_summary, required_summary_columns, "diversity summary"),
    ]

    for dataframe, required_columns, dataset_name in datasets:
        missing = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing:
            raise ValueError(
                f"{dataset_name} data is missing columns: {missing}"
            )

    if len(diversity_summary) != 1:
        raise ValueError(
            "Policy diversity summary must contain exactly one row."
        )

    if results["seed"].duplicated().any():
        raise ValueError("Duplicate training seeds found in results CSV.")

    if pairwise["disagreement_rate"].isna().any():
        raise ValueError("Missing pairwise disagreement values.")

    if not pairwise["disagreement_rate"].between(0, 1).all():
        raise ValueError("Disagreement rates must be between 0 and 1.")

    expected_seeds = set(results["seed"].astype(int))
    diversity_seeds = set(per_seed_diversity["seed"].astype(int))

    if expected_seeds != diversity_seeds:
        raise ValueError(
            "Training seeds in results and policy-diversity files do not match."
        )

    expected_pairs = len(expected_seeds) * (len(expected_seeds) - 1) // 2

    if len(pairwise) != expected_pairs:
        raise ValueError(
            f"Expected {expected_pairs} pairwise comparisons, "
            f"found {len(pairwise)}."
        )


def generate_report(
    results: pd.DataFrame,
    summary: pd.DataFrame,
    pairwise: pd.DataFrame,
    per_seed_diversity: pd.DataFrame,
    diversity_summary: pd.DataFrame,
):
    """Generate the complete Markdown experiment report."""

    seed_count = len(results)
    seeds = ", ".join(map(str, sorted(results["seed"])))

    training_success = results["training_success_rate"]

    original_q_success = results["q_learning_success_rate"]
    original_q_reward = results["q_learning_average_reward"]
    original_q_steps = results["q_learning_average_steps"]

    original_random_success = results["random_success_rate"]
    original_random_reward = results["random_average_reward"]
    original_random_steps = results["random_average_steps"]

    independent_q_success = results["independent_q_learning_success_rate"]
    independent_q_reward = results["independent_q_learning_average_reward"]
    independent_q_steps = results["independent_q_learning_average_steps"]

    independent_random_success = results["independent_random_success_rate"]
    independent_random_reward = results["independent_random_average_reward"]
    independent_random_steps = results["independent_random_average_steps"]

    training_episodes = ", ".join(
        map(str, sorted(results["training_episodes"].unique()))
    )

    evaluation_episodes = (
        int(results["evaluation_episodes"].iloc[0])
        if "evaluation_episodes" in results.columns
        else "Not recorded in results CSV"
    )

    original_seed = (
        int(results["evaluation_seed"].iloc[0])
        if "evaluation_seed" in results.columns
        else 10_000
    )

    independent_seed = (
        int(results["independent_evaluation_seed"].iloc[0])
        if "independent_evaluation_seed" in results.columns
        else 20_000
    )

    diversity = diversity_summary.iloc[0]

    mean_disagreement = diversity["mean_pairwise_disagreement"]
    min_disagreement = diversity["minimum_pairwise_disagreement"]
    max_disagreement = diversity["maximum_pairwise_disagreement"]

    pairwise_table = pairwise.copy()
    pairwise_table["disagreement_rate"] = (
        pairwise_table["disagreement_rate"].map(
            lambda value: f"{value:.2%}"
        )
    )

    per_seed_table = per_seed_diversity.copy()
    per_seed_table["mean_disagreement_with_other_models"] = (
        per_seed_table["mean_disagreement_with_other_models"].map(
            lambda value: f"{value:.2%}"
        )
    )

    report = f"""# Taxi RL — Automated Experiment Report

## 1. Experiment Overview

This report summarizes the multi-seed Taxi reinforcement-learning
experiment, including evaluation on two separate reset-seed sets
and analysis of greedy-policy diversity.

- Training seeds: {seeds}
- Number of training seeds: {seed_count}
- Training episodes per seed: {training_episodes}
- Evaluation episodes per set: {evaluation_episodes}
- Original evaluation seed: {original_seed}
- Independent evaluation seed: {independent_seed}
- Learning algorithm: Q-learning
- Baseline: Random policy
- Environment states: {int(diversity["number_of_states"])}
- Actions per state: 6

## 2. Training Results

| Metric | Mean | Standard Deviation | 95% CI |
|---|---:|---:|---:|
| Training success rate | {training_success.mean():.2%} | {training_success.std():.4f} | {format_ci(training_success, percentage=True)} |

## 3. Original Evaluation Set

Evaluation reset seed: {original_seed}

| Metric | Q-learning | Random Policy |
|---|---:|---:|
| Success rate (95% CI) | {format_ci(original_q_success, percentage=True)} | {format_ci(original_random_success, percentage=True)} |
| Average reward (95% CI) | {format_ci(original_q_reward)} | {format_ci(original_random_reward)} |
| Average steps (95% CI) | {format_ci(original_q_steps)} | {format_ci(original_random_steps)} |

## 4. Independent Evaluation Set

Evaluation reset seed: {independent_seed}

| Metric | Q-learning | Random Policy |
|---|---:|---:|
| Success rate (95% CI) | {format_ci(independent_q_success, percentage=True)} | {format_ci(independent_random_success, percentage=True)} |
| Average reward (95% CI) | {format_ci(independent_q_reward)} | {format_ci(independent_random_reward)} |
| Average steps (95% CI) | {format_ci(independent_q_steps)} | {format_ci(independent_random_steps)} |

## 5. Evaluation-Set Comparison

| Metric | Original Q-learning | Independent Q-learning |
|---|---:|---:|
| Success rate | {original_q_success.mean():.2%} | {independent_q_success.mean():.2%} |
| Average reward | {original_q_reward.mean():.3f} | {independent_q_reward.mean():.3f} |
| Average steps | {original_q_steps.mean():.3f} | {independent_q_steps.mean():.3f} |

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
| Number of trained models | {int(diversity["number_of_models"])} |
| Number of pairwise comparisons | {int(diversity["number_of_pairs"])} |
| States compared per pair | {int(diversity["number_of_states"])} |
| Mean pairwise disagreement | {mean_disagreement:.2%} |
| Minimum pairwise disagreement | {min_disagreement:.2%} |
| Maximum pairwise disagreement | {max_disagreement:.2%} |

### Pairwise comparisons

{pairwise_table.to_markdown(index=False)}

### Per-seed disagreement

{per_seed_table.to_markdown(index=False)}

![Pairwise Policy Disagreement](policy_diversity_comparison.png)

### Interpretation

The five trained models have different numerical Q-tables and
different greedy policies.

The mean pairwise disagreement is **{mean_disagreement:.2%}**,
meaning that, on average, two models select different actions in
approximately {mean_disagreement * 100:.2f}% of the 500 states.

Despite this policy variation, all five models achieved
{original_q_success.mean():.2%} success on the original evaluation
set and {independent_q_success.mean():.2%} on the independent
evaluation set.

This indicates that different training runs can learn different
greedy action selections while achieving equivalent observed
performance on the evaluated episodes.

The disagreement metric compares all states equally. It does not
measure how frequently the differing states are visited during
actual episodes, nor does it establish that the policies are
equally effective in every possible state.

## 7. Interpretation of Overall Performance

Across {seed_count} training seeds, Q-learning achieved:

- Original evaluation success rate: **{original_q_success.mean():.2%}**
- Independent evaluation success rate: **{independent_q_success.mean():.2%}**
- Original average reward: **{original_q_reward.mean():.3f}**
- Independent average reward: **{independent_q_reward.mean():.3f}**

The random policy achieved success rates of
**{original_random_success.mean():.2%}** and
**{independent_random_success.mean():.2%}** on the original and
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

{seeds}

Original evaluation seed: {original_seed}

Independent evaluation seed: {independent_seed}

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
"""

    REPORT_FILE.write_text(report, encoding="utf-8")


def main():
    (
        results,
        summary,
        pairwise,
        per_seed_diversity,
        diversity_summary,
    ) = load_data()

    validate_data(
        results,
        pairwise,
        per_seed_diversity,
        diversity_summary,
    )

    generate_chart(results)
    generate_diversity_chart(pairwise)

    generate_report(
        results,
        summary,
        pairwise,
        per_seed_diversity,
        diversity_summary,
    )

    print("=" * 60)
    print("Experiment report generated successfully")
    print("=" * 60)
    print(f"Report: {REPORT_FILE}")
    print(f"Success-rate chart: {CHART_FILE}")
    print(f"Policy-diversity chart: {DIVERSITY_CHART_FILE}")


if __name__ == "__main__":
    main()
