
import pandas as pd

import scripts.generate_experiment_report as report_module

from scripts.generate_experiment_report import (
    generate_chart,
    generate_diversity_chart,
    generate_report,
    validate_data,
)


def test_generate_experiment_report(tmp_path):
    results = pd.DataFrame({
        "seed": [42, 43],
        "training_episodes": [100, 100],
        "training_success_rate": [0.95, 0.96],

        "q_learning_success_rate": [1.0, 1.0],
        "q_learning_average_reward": [7.9, 8.0],
        "q_learning_average_steps": [13.1, 13.0],

        "random_success_rate": [0.05, 0.05],
        "random_average_reward": [-760.0, -770.0],
        "random_average_steps": [195.0, 197.0],

        "independent_q_learning_success_rate": [0.98, 0.99],
        "independent_q_learning_average_reward": [7.7, 7.8],
        "independent_q_learning_average_steps": [13.3, 13.2],

        "independent_random_success_rate": [0.04, 0.06],
        "independent_random_average_reward": [-765.0, -775.0],
        "independent_random_average_steps": [196.0, 198.0],

        "evaluation_episodes": [1000, 1000],
        "evaluation_seed": [10000, 10000],
        "independent_evaluation_seed": [20000, 20000],
    })

    summary = pd.DataFrame({
        "metric": ["q_learning_success_rate"],
        "mean": [1.0],
        "std": [0.0],
    })

    pairwise = pd.DataFrame({
        "seed_a": [42],
        "seed_b": [43],
        "different_actions": [66],
        "total_states": [500],
        "disagreement_rate": [0.132],
    })

    per_seed_diversity = pd.DataFrame({
        "seed": [42, 43],
        "mean_disagreement_with_other_models": [0.132, 0.132],
    })

    diversity_summary = pd.DataFrame({
        "number_of_models": [2],
        "number_of_pairs": [1],
        "number_of_states": [500],
        "mean_pairwise_disagreement": [0.132],
        "minimum_pairwise_disagreement": [0.132],
        "maximum_pairwise_disagreement": [0.132],
    })

    original_chart_file = report_module.CHART_FILE
    original_diversity_chart_file = report_module.DIVERSITY_CHART_FILE
    original_report_file = report_module.REPORT_FILE

    report_module.CHART_FILE = tmp_path / "test_chart.png"
    report_module.DIVERSITY_CHART_FILE = (
        tmp_path / "test_diversity_chart.png"
    )
    report_module.REPORT_FILE = tmp_path / "test_report.md"

    try:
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

        assert report_module.CHART_FILE.exists()
        assert report_module.DIVERSITY_CHART_FILE.exists()
        assert report_module.REPORT_FILE.exists()

        report_text = report_module.REPORT_FILE.read_text(
            encoding="utf-8"
        )

        assert "Original Evaluation Set" in report_text
        assert "Independent Evaluation Set" in report_text
        assert "95% CI" in report_text
        assert "Student's t-distribution" in report_text

        assert "Greedy-Policy Diversity" in report_text
        assert "13.20%" in report_text
        assert "Pairwise comparisons" in report_text

    finally:
        report_module.CHART_FILE = original_chart_file
        report_module.DIVERSITY_CHART_FILE = original_diversity_chart_file
        report_module.REPORT_FILE = original_report_file
