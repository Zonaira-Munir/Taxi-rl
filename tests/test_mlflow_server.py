import mlflow

from mlops.tracking import (
    configure_mlflow,
    end_experiment,
    start_experiment,
    log_rl_parameters,
)


def test_mlflow_server_connection():

    expected_uri = "http://127.0.0.1:5000"

    mlflow.set_tracking_uri(expected_uri)

    tracking_uri = mlflow.get_tracking_uri()

    assert tracking_uri == expected_uri

    experiment_id = configure_mlflow(
        "Taxi-Route-Optimization"
    )

    assert experiment_id is not None

    run = start_experiment(
        run_name="mlflow-connectivity-test",
        experiment_name="Taxi-Route-Optimization",
        params={
            "test_parameter": 1,
        },
        tags={
            "test": "connectivity",
        },
    )

    assert run is not None

    assert run.info.run_id is not None

    end_experiment()

def test_rl_parameters_are_logged(
    tmp_path,
):

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    mlflow.set_tracking_uri(
        tracking_uri
    )

    configure_mlflow(
        "Taxi-RL-Parameter-Test"
    )

    run = start_experiment(
        run_name="parameter-test"
    )

    log_rl_parameters(
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        episodes=1000,
        max_steps=200,
        seed=42,
    )

    end_experiment()

    client = mlflow.tracking.MlflowClient()

    stored_run = client.get_run(
        run.info.run_id
    )

    assert (
        stored_run.data.params["algorithm"]
        == "Q-learning"
    )

    assert (
        stored_run.data.params["environment"]
        == "Taxi-v4"
    )

    assert (
        stored_run.data.params["learning_rate"]
        == "0.1"
    )

    assert (
        stored_run.data.params["discount_factor"]
        == "0.99"
    )

    assert (
        stored_run.data.params["episodes"]
        == "1000"
    )

    assert (
        stored_run.data.params["seed"]
        == "42"
    )