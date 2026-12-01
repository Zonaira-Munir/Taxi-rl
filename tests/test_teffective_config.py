import json

import mlflow

from mlops.runner import run_experiment


def test_effective_config_is_logged(tmp_path):

    # tracking_uri = (
    #     tmp_path / "mlruns"
    # ).as_uri()
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(
        tracking_uri
    )

    run_experiment(
        config_path="configs/config.yaml",
        run_name="effective-config-test",
        overrides={
            "learning_rate": 0.05,
            "discount_factor": 0.95,
            "epsilon_decay": 0.99,
            "episodes": 2,
            "seed": 123,
        },
    )

    experiment = mlflow.get_experiment_by_name(
        "Taxi-Route-Optimization"
    )

    assert experiment is not None

    runs = mlflow.search_runs(
        experiment_ids=[
            experiment.experiment_id
        ]
    )

    assert len(runs) == 1

    run_id = runs.iloc[0]["run_id"]

    downloaded = (
        mlflow.artifacts.download_artifacts(
            run_id=run_id,
            artifact_path=(
                "config/effective_config.json"
            ),
        )
    )

    with open(
        downloaded,
        "r",
        encoding="utf-8",
    ) as file:

        config = json.load(file)

    assert (
        config["agent"]["learning_rate"]
        == 0.05
    )

    assert (
        config["agent"]["discount_factor"]
        == 0.95
    )

    assert (
        config["exploration"]["epsilon_decay"]
        == 0.99
    )

    assert (
        config["training"]["episodes"]
        == 2
    )

    assert (
        config["reproducibility"]["seed"]
        == 123
    )