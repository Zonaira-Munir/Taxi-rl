import mlflow

from mlops.tracking import (
    configure_mlflow,
    start_experiment,
    end_experiment,
)


def test_mlflow_configuration(
    tmp_path,
    monkeypatch,
):

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    mlflow.set_tracking_uri(tracking_uri)

    experiment_id = configure_mlflow(
        "Taxi-RL-Test"
    )

    assert experiment_id is not None

    run = start_experiment(
        run_name="test-run",
        experiment_name="Taxi-RL-Test",
        params={
            "learning_rate": 0.1,
            "discount_factor": 0.99,
        },
        tags={
            "test": "true",
        },
    )

    assert run is not None
    assert run.info.run_id is not None

    end_experiment()