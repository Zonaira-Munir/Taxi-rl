import mlflow

from mlops.runner import run_experiment


def test_learning_rate_override(tmp_path):

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(
        tracking_uri
    )

    result = run_experiment(
        config_path="configs/config.yaml",
        run_name="override-test",
        overrides={
            "learning_rate": 0.05,
            "episodes": 2,
        },
    )

    assert result is not None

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

    run = runs.iloc[0]

    assert (
        run["params.learning_rate"]
        == "0.05"
    )

    assert (
        run["params.episodes"]
        == "2"
    )