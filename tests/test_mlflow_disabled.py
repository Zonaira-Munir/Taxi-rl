from pathlib import Path

import yaml

from mlops.runner import run_experiment


def test_experiment_runs_without_mlflow(tmp_path):

    config_path = tmp_path / "config.yaml"

    config = {
        "environment": {
            "name": "Taxi-v4",
            "max_steps": 50,
        },
        "training": {
            "episodes": 2,
            "log_interval": 1,
            "rolling_window": 2,
        },
        "agent": {
            "learning_rate": 0.1,
            "discount_factor": 0.99,
        },
        "exploration": {
            "epsilon_start": 1.0,
            "epsilon_min": 0.01,
            "epsilon_decay": 0.995,
        },
        "reproducibility": {
            "seed": 42,
        },
        "artifacts": {
            "model_dir": str(
                tmp_path / "models"
            ),
            "metrics_dir": str(
                tmp_path / "metrics"
            ),
            "plots_dir": str(
                tmp_path / "plots"
            ),
        },
        "mlflow": {
            "enabled": False,
            "experiment_name": "MLflow-Disabled-Test",
        },
    }

    config_path.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    result = run_experiment(
        config_path=config_path,
        run_name="mlflow-disabled-test",
    )

    assert result is not None
    assert result.metrics.episode_count == 2