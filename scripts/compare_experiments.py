
from pathlib import Path
import sys

import pandas as pd

# Allow imports from src when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mlops.comparison import compare_experiments


def main():
    results = compare_experiments()

    if results.empty:
        print("No MLflow runs found for comparison.")
        return

    print("\nMLflow Experiment Comparison\n")
    print(results.to_string(index=False))

    output_path = PROJECT_ROOT / "experiment_comparison.csv"
    results.to_csv(output_path, index=False)

    print(f"\nComparison exported to: {output_path}")


if __name__ == "__main__":
    main()
