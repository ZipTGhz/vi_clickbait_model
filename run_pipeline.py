"""Nghiên cứu trên các split đã đóng băng. Chỉ mở test khi yêu cầu đánh giá cuối."""
import argparse
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from src.evaluate import generate_eda_figures, plot_evaluation_charts
from src.models_bert import perform_error_analysis
from src.research import BOTH, PB, check_splits, read_selection
from src.statistical_evaluation import evaluate_locked, run_statistical_evaluation, select_and_lock


def run(data, directory, *, final=False, statistics=False):
    if statistics and not final:
        raise ValueError("Cần đánh giá cuối trước khi tính thống kê")
    train = pd.read_csv(data / "train.csv")
    val = pd.read_csv(data / "val.csv")
    models, digest = select_and_lock(train, val, directory)
    if not final:
        return digest

    read_selection(directory, digest)
    held = pd.read_csv(data / "test.csv")
    check_splits(train, val, held)
    rows, predictions = evaluate_locked(models, digest, directory, held)
    del models
    figures = str(directory / "figures")
    full = pd.concat([train, val, held], ignore_index=True)
    generate_eda_figures(full, figures_dir=figures, results_dir=str(directory))
    plot_evaluation_charts(rows, predictions, held.label_id.to_numpy(),
                           figures_dir=figures, results_dir=str(directory))
    probe = predictions[f"{PB} ({BOTH})"]
    perform_error_analysis(held, np.asarray(probe["y_pred"]), np.asarray(probe["y_prob"]),
                           results_dir=str(directory))
    if statistics:
        run_statistical_evaluation(full, held, predictions, directory)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Chấm panel đã khóa một lần sau chọn")
    parser.add_argument("--statistics", action="store_true", help="Thêm bootstrap, CV và LOSO sau --final")
    args = parser.parse_args()
    directory = Path("experiments/runs") / uuid4().hex
    print(directory)
    print(run(Path("data/processed"), directory, final=args.final, statistics=args.statistics))


if __name__ == "__main__":
    main()
