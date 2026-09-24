import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='[%(asctime)s]: %(message)s:')

project_name = "taxi_rl"


list_of_files = [
    ".github/workflows/ci.yml",
    ".github/workflows/training.yml",

    "configs/config.yaml",
    "configs/experiments.yaml",

    f"src/{project_name}/__init__.py",
    f"src/{project_name}/environment.py",
    f"src/{project_name}/agent.py",
    f"src/{project_name}/training.py",
    f"src/{project_name}/evaluation.py",
    f"src/{project_name}/baseline.py",
    f"src/{project_name}/metrics.py",
    f"src/{project_name}/experiments.py",
    f"src/{project_name}/artifacts.py",
    f"src/{project_name}/utils.py",
                
    "gui/app.py",
    "gui/components/environmet_view.py",
    "gui/components/agent_view.py",
    "gui/components/qtable_view.py",
    "gui/components/experiment_view.py",
    "gui/state/session.py",
                                                
    "scripts/train.py",
    "scripts/evaluate.py",   
    "scripts/tune.py",
    "scripts/benchmark.py",

    "tests/test_environment.py",
    "tests/test_agent.py",
    "tests/test_training.py",
    "tests/test_evaluation.py",
    "tests/test_matrics.py",

    "notebooks/exploration.ipynb",
    
    
    "Dockerfile.py",
    "docker_compose.yml",
    "pyproject.toml",
    
]

for filepath in list_of_files:
    filepath = Path(filepath)

    # Create parent directory if needed
    if filepath.parent != Path("."):
        filepath.parent.mkdir(parents=True, exist_ok=True)
        logging.info(
            f"Creating directory: {filepath.parent} for file: {filepath.name}"
        )

    # Create file if it doesn't exist or is empty
    if not filepath.exists() or filepath.stat().st_size == 0:
        filepath.touch()
        logging.info(f"Creating empty file: {filepath}")
    else:
        logging.info(f"{filepath} already exists")
        