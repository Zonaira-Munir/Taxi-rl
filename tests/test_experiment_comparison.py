
import mlflow
import pandas as pd
import pytest

from mlops.comparison import compare_experiments



@pytest.fixture
def temporary_experiment(tmp_path):
    original_uri = mlflow.get_tracking_uri()

    database_path = (tmp_path / "mlflow_test.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{database_path}")

    experiment_name = "Taxi-RL-Comparison-Test"
    experiment_id = mlflow.create_experiment(experiment_name)

    yield experiment_name, experiment_id

    if mlflow.active_run() is not None:
        mlflow.end_run()

    mlflow.set_tracking_uri(original_uri)

def test_compare_experiments_returns_logged_runs(
    temporary_experiment,
):
    experiment_name, experiment_id = temporary_experiment

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name="comparison-test-run",
    ):
        mlflow.log_params(
            {
                "learning_rate": 0.1,
                "discount_factor": 0.99,
                "epsilon_decay": 0.995,
            }
        )
        mlflow.log_metrics(
            {
                "eval_q_learning_success_rate": 0.8,
                "eval_q_learning_average_reward": 5.2,
                "eval_q_learning_average_steps": 12.0,
                "eval_random_success_rate": 0.1,
                "eval_random_average_reward": -20.0,
                "eval_random_average_steps": 100.0,
            }
        )

    result = compare_experiments(experiment_name)

    assert len(result) == 1
    assert result.loc[0, "run_name"] == "comparison-test-run"
    assert result.loc[0, "learning_rate"] == pytest.approx(0.1)
    assert result.loc[0, "discount_factor"] == pytest.approx(0.99)
    assert result.loc[0, "epsilon_decay"] == pytest.approx(0.995)
    assert result.loc[0, "eval_q_learning_success_rate"] == pytest.approx(0.8)


def test_compare_experiments_returns_empty_dataframe_for_empty_experiment(
    temporary_experiment,
):
    experiment_name, _ = temporary_experiment

    result = compare_experiments(experiment_name)

    assert isinstance(result, pd.DataFrame)
    assert result.empty
    assert "run_id" in result.columns


def test_compare_experiments_raises_for_missing_experiment():
    with pytest.raises(ValueError, match="was not found"):
        compare_experiments("Taxi-RL-Experiment-That-Does-Not-Exist")
