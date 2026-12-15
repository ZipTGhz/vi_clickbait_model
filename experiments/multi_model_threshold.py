"""Measure the existing runtime scorers on frozen validation only."""
import argparse
from datetime import datetime, timezone
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.feature_ablation_analysis import BUDGETS, operating
from experiments.lr_runtime_benchmark import no_fit
from experiments.tfidf_vocab_sweep import ROOT, run_dir, sha, splits
from src.inference import ClickbaitInferenceEngine, MODEL_NAMES

PRODUCTION = "lr-h-d04-v2"
LOCKED_REFERENCE = {"full": (.50, .40, .34), "masked": (.64, .53, .48)}
HISTORICAL = {"lr-h-legacy": (.50, .50), "phobert-base-v2": (.64, None),
              PRODUCTION: (.40, .53)}


def checked(engine, items, model, mode):
    results = engine.predict_batch(items, model_choice=model)
    for item, result in zip(items, results, strict=True):
        assert result["id"] == item["id"] and result["model_id"] == model
        assert result["input_mode"] == mode and result["score_calibrated"] is False
        if mode == "masked":
            prep = result["preprocessing"]
            assert prep["lead_clean"] == prep["lead_seg"] == ""
            features = {item["key"]: item["value"] for item in result["handcrafted_features"]}
            assert features["lead_char_len"] == features["lead_word_count"] == 0
    return results


def run(folder):
    assert (folder / "protocol.md").is_file()
    output = folder / "results"
    output.mkdir(exist_ok=False)
    _, val, hashes = splits()
    assert val.id.nunique() == 505 and val.label_id.value_counts().to_dict() == {0: 348, 1: 157}
    assert val.lead_paragraph.fillna("").str.strip().ne("").all()
    lock = json.loads((ROOT / "FINAL_MODEL_LOCK.json").read_text("utf-8"))
    for filename, checksum in ((lock["artifact"], lock["artifact_sha256"]),
                               ("artifacts/phase3b/metadata.json", lock["metadata_sha256"])):
        assert sha(ROOT / filename) == checksum, filename
        hashes[filename] = checksum
    hashes["protocol.md"] = sha(folder / "protocol.md")
    labels = val.label_id.to_numpy()
    engine = ClickbaitInferenceEngine()
    raw, sweep, budgets, comparison, smoke = [], [], [], [], []
    promoted = {}
    for identifier in MODEL_NAMES:
        for mode_index, mode in enumerate(("full", "masked")):
            lead = "Ban tổ chức công bố báo cáo quý và lịch tiếp nhận hồ sơ." if mode == "full" else ""
            sample = [dict(id=str(i), title=title, lead_paragraph=lead) for i, title in
                      enumerate(("Quỹ công bố báo cáo quý", "Bất ngờ: Chi tiết chưa ai từng biết!"))]
            try:
                batch = checked(engine, sample, identifier, mode)
                direct = [engine.predict_single(row["title"], lead, identifier) for row in sample]
                np.testing.assert_allclose([r["score"] for r in batch], [r["score"] for r in direct],
                                           rtol=0, atol=2e-6)
                items = [dict(id=row.id, title=row.title, lead_paragraph=row.lead_paragraph if mode == "full" else "")
                         for row in val.itertuples(index=False)]
                scored = [row for start in range(0, len(items), 32)
                          for row in checked(engine, items[start:start+32], identifier, mode)]
            except Exception as exc:
                print(identifier, mode, type(exc).__name__, str(exc), flush=True)
                smoke.append(dict(model=identifier,mode=mode,error=f"{type(exc).__name__}: {exc}"))
                continue
            scores = np.array([row["score"] for row in scored], dtype=np.float64)
            smoke.append(dict(model=identifier,mode=mode,count=len(scored),
                              smoke_max_abs_delta=max(abs(a["score"]-b["score"]) for a,b in zip(batch,direct))))
            identity = dict(model=identifier, mode=mode, model_version=scored[0]["model_version"],
                            preprocessing_version=scored[0]["preprocessing_version"])
            for item, record in zip(val.itertuples(index=False), scored, strict=True):
                raw.append({**identity,"id":item.id,"group_id":item.group_id,"label_id":item.label_id,
                            "score":record["score"]})
            ranking = dict(roc_auc=roc_auc_score(labels,scores), average_precision=average_precision_score(labels,scores))
            rows = []
            for index in range(101):
                row = operating(labels,scores,index/100)
                rows.append({**identity,**row,**ranking,"accuracy":(row["tp"]+row["tn"])/len(labels)})
            sweep.extend(rows)
            best_balanced = None
            for budget_index,(budget,cap) in enumerate(BUDGETS.items()):
                if identifier == PRODUCTION:
                    row = rows[round(LOCKED_REFERENCE[mode][budget_index]*100)]
                    basis = "locked-production" if budget == "Balanced" else "phase3a-fixed-reference"
                else:
                    candidates = [r for r in rows if r["fp"] <= cap]
                    if not candidates:
                        continue
                    row = max(candidates, key=lambda r: (r["recall"],-r["fp"],r["threshold"]))
                    basis = "validation-selection"
                budgets.append(dict(budget=budget,fp_cap=cap,basis=basis,**row))
                if budget == "Balanced":
                    best_balanced = row
            historical = HISTORICAL.get(identifier,(.50,None))[mode_index]
            baseline = rows[round(historical*100)] if historical is not None else None
            accepted = (best_balanced is not None and best_balanced["fp"] <= BUDGETS["Balanced"]
                        and best_balanced["tp"] > 0 and len(np.unique(scores)) > 1
                        and ranking["roc_auc"] > .5 and ranking["average_precision"] > 157/505)
            if accepted and identifier != PRODUCTION:
                policy = promoted.setdefault(identifier,{k:v for k,v in identity.items() if k != "mode"})
                policy[mode] = best_balanced["threshold"]
            comparison.append({**identity,"historical_threshold":historical,
                **{"historical_"+key:baseline[key] if baseline else None for key in ("tp","fp","recall","fpr","macro_f1")},
                "selected_threshold":best_balanced["threshold"] if best_balanced else None,
                **{"selected_"+key:best_balanced[key] if best_balanced else None
                   for key in ("tp","fp","recall","fpr","macro_f1")},
                "recommended":accepted or identifier == PRODUCTION})
            print(identifier,mode,len(scores),flush=True)
    tables = {"validation_predictions":raw,"threshold_sweep":sweep,"budget_selection":budgets,
              "historical_comparison":comparison}
    for name, table in tables.items():
        pd.DataFrame(table).to_csv(output / f"{name}.csv",index=False,float_format="%.17g")
    (output/"proposed_policy.json").write_text(json.dumps({"source":folder.name,"policies":promoted},indent=2)+"\n","utf-8")
    (output/"run.json").write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version, inputs=hashes, smoke=smoke),indent=2)+"\n","utf-8")
    fig, axes = plt.subplots(1,2,figsize=(12,5),sharex=True,sharey=True,layout="constrained")
    frame = pd.DataFrame(sweep)
    for axis, mode in zip(axes,("full","masked")):
        for name, group in frame[frame["mode"] == mode].groupby("model"):
            axis.step(group.fpr,group.recall,where="post",label=name)
        for cap in BUDGETS.values():
            axis.axvline(cap/348, color="gray", linestyle=":", linewidth=1)
        axis.set(xlim=(0,.35),ylim=(0,1),xlabel="Tỷ lệ cảnh báo nhầm (FPR)",
                 title="Có sapo" if mode == "full" else "Che sapo trên cùng ID")
    axes[0].set_ylabel("Recall clickbait")
    axes[1].legend(loc="lower right",fontsize=8)
    fig.savefig(output/"recall_fpr.png",dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    with no_fit(), threadpool_limits(limits=1):
        run(run_dir(parser.parse_args().run_id))
