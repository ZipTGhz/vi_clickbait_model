"""Plots from saved validation predictions and threshold sweep. No training."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score
from experiments.feature_ablation import run_dir, save

INK, TEAL, BLUE, ORANGE, RED = "#162f45", "#007967", "#355ec7", "#bd550f", "#9f3d66"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
                     "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                     "axes.linewidth":0,"axes.titlecolor":INK})


def canvas(title, subtitle):
    fig, axes = plt.subplots(1,2,figsize=(12,5.8),dpi=140)
    fig.subplots_adjust(left=.075, right=.97, bottom=.16, top=.72,wspace=.23)
    fig.text(.065,.9,title,fontsize=18,weight="bold")
    fig.text(.066,.83,subtitle,fontsize=11)
    for ax, caption in zip(axes, ("Có sapo", "Che sapo trên cùng bài")):
        ax.set_title(caption,loc="left",weight="bold",pad=13)
        ax.grid(color="#dfe6ee",linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
    return fig, axes


def main(folder):
    out = folder/"charts"
    out.mkdir(exist_ok=False)
    raw = pd.read_csv(folder/"ablation/predictions.csv", converters={"probability":float})
    grid = pd.read_csv(folder/"selection/sweep.csv")
    best = pd.read_csv(folder/"selection/budgets.csv")
    best = best[best["rank"] == 1]
    modes = ("full","masked")
    fig, axes = canvas("Precision và Recall trên validation",
                       "505 bài  /  157 clickbait  /  Đường bậc thang theo điểm gốc. Chú giải ghi Average Precision.")
    for mode, ax in zip(modes, axes):
        names = list(dict.fromkeys(["H","C",*best.loc[best["mode"]==mode,"model"]]))
        for name,color in zip(names, [INK,ORANGE,TEAL,BLUE,RED]):
            rows = raw[(raw.model==name) & (raw["mode"]==mode)]
            prec, rec, _ = precision_recall_curve(rows.label_id, rows.probability)
            ap = average_precision_score(rows.label_id, rows.probability)
            ax.step(rec*100,prec*100,where="post",lw=1.2,color=color,label=f"{name}   {ap:.2%}")
        ax.set(xlim=(0,101),ylim=(0,103),xlabel="Recall (%)",ylabel="Precision (%)")
        ax.legend(loc="lower left", frameon=False, ncol=2, fontsize=9)
    fig.savefig(out/"pr.png")
    plt.close(fig)

    fig, axes = canvas("Recall cao nhất theo giới hạn cảnh báo nhầm",
                       "Trên lưới ngưỡng 0,00–1,00  /  Ba dấu tròn đặt tại FPR thực của phương án dẫn từng ngân sách.")
    curves = []
    for mode, ax in zip(modes,axes):
        part = grid[grid["mode"]==mode]
        for name, color in (("Toàn lưới",TEAL),("H",INK),("C",ORANGE),("T",BLUE)):
            subset = part if name == "Toàn lưới" else part[part.model==name]
            if subset.empty:
                continue
            pts = subset.sort_values(["fp","tp","dimensions","order","threshold"],
                                     ascending=[True,False,True,True,False]).drop_duplicates("fp")
            pts = pts[pts.tp.cummax().diff().fillna(1)>0].copy()
            curves.append(pts.assign(series=name))
            ax.step([*list(100*pts.fpr),100], [*list(100*pts.recall),100*pts.recall.iloc[-1]],
                    where="post", label=name, color=color, lw=2 if name=="Toàn lưới" else 1.2)
        for i,row in enumerate(best[best["mode"]==mode].itertuples()):
            ax.axvline(100*row.cap/348,color="#788b9b",ls=":",lw=.85)
            ax.scatter(100*row.fpr,100*row.recall,color=TEAL,ec="white",s=60,zorder=4)
            ax.annotate(row.model,(100*row.fpr,100*row.recall), xytext=(-12,10),
                        textcoords="offset points",color=TEAL,fontsize=9,weight="bold")
        ax.set(xlim=(8,31),ylim=(52,101),xlabel="FPR (%)",ylabel="Recall (%)")
        ax.legend(loc="lower right",frameon=False,ncol=2,fontsize=9)
    save(pd.concat(curves),out/"frontier.csv")
    fig.savefig(out/"frontier.png")
    plt.close(fig)

    rows = pd.read_csv(folder/"ablation/results.csv")
    fig, axes = canvas("Tác động của từng thay đổi ở ngưỡng 0,50",
                       "Chênh lệch Macro-F1 so với đối chứng cùng họ, tính bằng điểm phần trăm. Xanh là tăng, cam là giảm.")
    for mode, ax in zip(modes,axes):
        tab = rows[rows["mode"]==mode].set_index("model").macro_f1
        labels = ["uni","df1","df3","df5","none","nolead","nopunct"]
        names = ["H","M","R","C"]
        mat = np.array([[100*(tab[k+"-"+v]-tab[k]) for k in names] for v in labels])
        ax.grid(False)
        ax.imshow(mat,cmap="BrBG",vmin=-4.4,vmax=4.4,aspect="auto")
        ax.set_xticks(range(4),labels=names)
        ax.set_yticks(range(len(labels)),labels=labels)
        for (i,j), value in np.ndenumerate(mat):
            ax.text(j,i,f"{value:+.2f}".replace(".",","),ha="center",va="center",
                    weight="bold",color=("white" if abs(value)>2.4 else INK))
    fig.savefig(out/"ablation.png")
    plt.close(fig)
    print("Saved", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    main(run_dir(parser.parse_args().run_id))
