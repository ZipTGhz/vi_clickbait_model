"""Plot completed validation runs without loading a model."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

INK, BLUE, TEAL, GOLD = "#142e46", "#3763ad", "#008275", "#b34e13"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "font.size": 11, "axes.linewidth": 0})


def canvas(title, note):
    fig = plt.figure(figsize=(11, 5.7), dpi=150)
    fig.text(.075, .9, title, size=18, weight="bold")
    fig.text(.076, .835, note, size=10.5)
    return fig


def axes(fig, rect, label):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 22000)
    ax.set_xticks(range(0, 22001, 2500))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", ".")))
    ax.tick_params(length=0, pad=7, labelsize=10)
    ax.grid(axis="y", color="#dbe4ee", lw=.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(label, labelpad=10)
    return ax


def series(ax, table, metric, cost=False):
    for dual, color, marker, name in [(False, BLUE, "o", "Một nhánh"), (True, TEAL, "D", "Hai nhánh")]:
        rows = table[(table.title_limit > 0) == dual].sort_values("dimensions")
        x = rows.dimensions
        y = rows[metric]
        if cost:
            low = rows[metric.replace("median", "q1")]
            high = rows[metric.replace("median", "q3")]
            ax.errorbar(x, y, yerr=[y-low, high-y], color=color, fmt="none", capsize=4, alpha=.65)
        else:
            y = y*100
        ax.scatter(x, y, c=color, s=58, marker=marker, label=name, zorder=4)
    base = table.loc["10000/6000"]
    ax.scatter(base.dimensions, base[metric]*(1 if cost else 100), s=200,
               fc="none", ec=GOLD, lw=1.7, zorder=5, label="Mốc 10000/6000")


def label(ax, data, metric, name, dx, dy, color):
    row = data.loc[name]
    ax.annotate(name, (row.dimensions, row[metric]*100), xytext=(dx, dy),
                textcoords="offset points", fontsize=9.5, color=color, weight="bold")


def render(data, folder):
    for field, name, limits in [("macro_f1", "Macro-F1", (77.4, 82.1)),
                                ("recall_clickbait", "Recall", (74.8, 82.2))]:
        fig = canvas(name + " theo số chiều thực", "LR B   /   Validation 505 bài   /   Ngưỡng 0,50   /   Nhãn điểm ghi trần chung và riêng")
        ax = axes(fig, [.09, .24, .86, .53], name+" (%)")
        series(ax, data, field)
        ax.set_ylim(*limits)
        ax.set_xlabel("Số chiều sau ghép 12 đặc trưng thủ công", labelpad=10)
        for key, x, y, c in [("2000/0", -35, 12, BLUE), ("3000/1000", 7, 9, TEAL),
                              ("5000/2000", 10, 0, TEAL), ("10000/6000", -44, 13, GOLD)]:
            label(ax, data, field, key, x, y, c)
        ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -0.42))
        fig.savefig(folder / (field+".png"))
        plt.close(fig)

    fig = canvas("Chi phí theo số chiều thực", "Median và khoảng Q1–Q3 của 5 lượt trên CPU một luồng. Trục ngang gồm cả 12 đặc trưng thủ công.")
    for i, (field, title) in enumerate([("train_total_ms_median", "Tạo đặc trưng + fit LR · 2.364 bài"),
                                         ("val_batch_ms_median", "Transform + predict · 505 bài")]):
        ax = axes(fig, [.09+.47*i, .255, .385, .44], "Thời gian (ms)")
        ax.set_xticks([0, 5000, 10000, 15000, 20000])
        ax.set_title(title, fontsize=11.5, loc="left", pad=15, weight="bold", color=INK)
        series(ax, data, field, True)
        ax.set_xlabel("Số chiều thực", labelpad=9)
        ax.margins(y=.15)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.02), ncol=3, frameon=False)
    fig.savefig(folder / "cost.png")
    plt.close(fig)

    fig = canvas("Biên Pareto trên validation", "Ưu tiên Macro-F1 và Recall cao, FP, số chiều và thời gian xử lý 505 bài thấp. Bảng liệt kê các điểm trên biên.")
    ax = axes(fig, [.085, .205, .40, .55], "Macro-F1 (%)")
    ax.set_xticks([0, 5000, 10000, 15000, 20000])
    ax.set_xlabel("Số chiều thực", labelpad=10)
    ax.set_ylim(77.5, 82)
    for subset, color in [(data[~data.pareto], "#bbc7d2"), (data[data.pareto], TEAL)]:
        ax.scatter(subset.dimensions, subset.macro_f1*100, c=color, s=65)
    label(ax, data, "macro_f1", "10000/6000", -28, 11, GOLD)
    ax.scatter(data.loc["10000/6000"].dimensions, data.loc["10000/6000"].macro_f1*100, facecolors="none", edgecolors=GOLD, s=125)
    xs = [.535, .71, .796, .854, .935]
    for i, values in enumerate([["Trần", "MF1 %", "Rec %", "FP", "ms"]] +
            [[k, f"{r.macro_f1*100:.2f}", f"{r.recall_clickbait*100:.2f}", str(r.fp),
              f"{r.val_batch_ms_median:.2f}"] for k,r in data[data.pareto].iterrows()]):
        for j, (x, value) in enumerate(zip(xs, values)):
            fig.text(x, .74-.064*i, value.replace(".", ","), ha="right" if j else "left",
                     weight="bold" if not i or not j else "normal", color=TEAL if i and not j else INK, size=10)
    fig.text(.075, .05, "Xanh là các cấu hình không bị trội trên cả 5 tiêu chí. Các điểm xám bị trội. Một số điểm trùng tọa độ.", size=10)
    fig.savefig(folder / "pareto.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / "runs" / args.run_id
    if not args.run_id.isascii() or not args.run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid run ID")
    records = json.loads((path/"analysis/results.json").read_text("utf-8"))["records"]
    dest = path / "charts"
    dest.mkdir(exist_ok=False)
    render(pd.DataFrame(records).set_index("config"), dest)
    print("Saved", sorted(p.name for p in dest.glob("*.png")))
