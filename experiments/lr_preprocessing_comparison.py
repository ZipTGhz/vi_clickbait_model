"""Reconstruct frozen train/validation and compare two preprocessing versions for LR."""
import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
from importlib.metadata import version
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.feature_ablation import FAMILIES, Spec, fit, save
from experiments.feature_ablation_analysis import BUDGETS, operating, select
from experiments.tfidf_vocab_sweep import HC, ROOT, metrics, run_dir, sha, splits
from src.preprocess import (D04_PREPROCESSING, LEGACY_PREPROCESSING, HAS_PYVI,
                            clean_lead_paragraph, clean_title, extract_handcrafted_features,
                            prepare_article_text)
from src.research import check_splits, grouped_splits, write_json

VERSIONS = (LEGACY_PREPROCESSING, D04_PREPROCESSING)
P2 = run_dir("rq02-06-20261213-1707-01")
TEXT = ["title_clean","lead_clean","title_seg","lead_seg","input_option_b"]
FIXED = {"full": .4, "masked": .53}


def verify_raw(path, frames):
    wanted = {i for frame in frames for i in frame.id}
    found = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["id"] in wanted:
                if row["id"] in found:
                    raise ValueError("Duplicate raw ID")
                found[row["id"]] = row["title"], row["lead_paragraph"], row["label"]
    if set(found) != wanted:
        raise ValueError("Missing raw ID")
    for frame in frames:
        np.testing.assert_array_equal(frame[["title","lead_paragraph","label"]].fillna("").to_numpy(),
                                      [found[i] for i in frame.id])


def prepare(frame, preprocessing, empty=False):
    output = frame.copy()
    lead = [""]*len(frame) if empty else frame.lead_paragraph.fillna("")
    values = [prepare_article_text(t,l,version=preprocessing)
              for t,l in zip(frame.title.fillna(""), lead, strict=True)]
    output[TEXT] = pd.DataFrame(values,columns=TEXT,index=frame.index)
    output["input_option_a"] = output.title_seg
    output[HC] = extract_handcrafted_features(output)[HC]
    return output


def verify_legacy(raw, processed, split):
    mismatches = {}
    for col in [*TEXT,"input_option_a",*HC]:
        a,b = raw[col].fillna(""),processed[col]
        equal = a.eq(b) if col not in HC else np.isclose(a,b,atol=1e-12,rtol=0)
        if not np.all(equal):
            mismatches[col] = raw.loc[~equal,"id"].tolist()
    if mismatches:
        raise ValueError(f"BLOCKED legacy reconstruction {split}: {mismatches}")
    print("Legacy reproduction PASS",split,len(raw),flush=True)


def preprocess_comparison(data, out):
    words, articles, counters, idempotence = [], [], [], []
    for mode in ("train","full","masked"):
        before,after = (data[p][mode] for p in VERSIONS)
        changed = before[TEXT+HC].ne(after[TEXT+HC])
        counters.append(dict(mode=mode,articles=int(changed.any(axis=1).sum()),
                             **changed.sum().to_dict()))
        for i in np.flatnonzero(changed.any(axis=1)):
            articles.append(dict(mode=mode,id=after.id.iloc[i],group_id=after.group_id.iloc[i],
                                 fields=" ".join(changed.columns[changed.iloc[i]])))
        for col in ("title_seg","lead_seg"):
            for i in np.flatnonzero(changed[col]):
                old,new = before[col].iloc[i].split(),after[col].iloc[i].split()
                for tag,s,e,t,u in SequenceMatcher(None,old,new,autojunk=False).get_opcodes():
                    if tag != "equal":
                        words.append(dict(mode=mode,id=after.id.iloc[i],field=col,kind=tag,
                                          old_tokens=" ".join(old[s:e]),new_tokens=" ".join(new[t:u]),
                                          old_count=e-s,new_count=u-t))
        for version_name in VERSIONS:
            frame = data[version_name][mode]
            for col,clean in (("title_clean",clean_title),("lead_clean",clean_lead_paragraph)):
                altered = frame[col].ne(frame[col].map(lambda s: clean(s,version=version_name)))
                idempotence.append(dict(preprocessing=version_name,mode=mode,field=col,
                                        ids=frame.loc[altered,"id"].tolist()))
    save(pd.DataFrame(words,columns=["mode","id","field","kind","old_tokens","new_tokens","old_count","new_count"]),
         out/"token_changes.csv")
    save(pd.DataFrame(articles,columns=["mode","id","group_id","fields"]),out/"article_changes.csv")
    save(pd.DataFrame(counters),out/"preprocessing.csv")
    return counters,idempotence


def threshold_tables(val,scores,dimensions):
    y = val.label_id.to_numpy()
    rows = [dict(preprocessing=prep,model=name,mode=mode,order=list(FAMILIES).index(name),
                 dimensions=dimensions[prep,name],**operating(y,p,i/100))
            for prep,run in scores.items() for (name,mode),p in run.items() for i in range(101)]
    sweep = pd.DataFrame(rows)
    ranked = [select(part,cap).assign(budget=b,cap=cap)
              for _,part in sweep.groupby("preprocessing",sort=False) for b,cap in BUDGETS.items()]
    return sweep,pd.concat(ranked,ignore_index=True)


def prefer_compact(ranks):
    bal = ranks[(ranks.preprocessing==D04_PREPROCESSING)&(ranks.budget=="Balanced")]
    h = bal[bal.model=="H"].set_index("mode")
    eligible = []
    for name in ("C","R","M"):
        x = bal[bal.model==name].set_index("mode")
        if (x.tp.ge(h.tp)&x.fp.le(h.fp)).all():
            eligible.append(name)
    return eligible,eligible[0] if eligible else "M"


def run(folder):
    if sys.version_info[:3]!=(3,12,10) or not HAS_PYVI or not (folder/"protocol.txt").is_file():
        raise RuntimeError("Requires CPython 3.12.10, PyVi and protocol")
    out = folder/"confirmation"
    out.mkdir(exist_ok=False)
    train,val,hashes = splits()
    raw_path = ROOT/"clickbait_dataset_vietnamese.csv"
    verify_raw(raw_path,(train,val))
    old_path = P2/"ablation/predictions.csv"
    old = pd.read_csv(old_path,dtype={"id":str,"group_id":str},converters={"probability":float})
    for path in (raw_path,old_path,folder/"protocol.txt",Path(__file__),ROOT/"src/preprocess.py",
                 ROOT/"src/inference.py",ROOT/"experiments/feature_ablation.py",ROOT/"experiments/feature_ablation_analysis.py"):
        hashes[path.relative_to(ROOT).as_posix()] = sha(path)
    data = {p:{"train":prepare(train,p),"full":prepare(val,p),"masked":prepare(val,p,True)} for p in VERSIONS}
    verify_legacy(train,data[VERSIONS[0]]["train"],"train")
    verify_legacy(val,data[VERSIONS[0]]["full"],"validation")
    for p in VERSIONS:
        check_splits(data[p]["train"],data[p]["full"])
        assert data[p]["masked"][["id","group_id","label_id"]].equals(val[["id","group_id","label_id"]])
        assert data[p]["masked"][["lead_char_len","lead_word_count"]].eq(0).all().all()
    counters,idempotence = preprocess_comparison(data,out)
    y = val.label_id.to_numpy()
    fixed,raw,vocab,transitions = [],[],[],[]
    dimensions,scores,terms,reproduction = {},{},{},{}
    for prep in VERSIONS:
        scores[prep] = {}
        for model,limits in FAMILIES.items():
            enc,lr,info = fit(data[prep]["train"],Spec(*limits))
            dimensions[prep,model] = info["dimensions"]
            for branch,vec in (("shared",enc.shared),("title",enc.title)):
                current = set(vec.vocabulary_) if vec else set()
                if prep==LEGACY_PREPROCESSING:
                    terms[model,branch] = current
                else:
                    ref = terms[model,branch]
                    vocab.append(dict(model=model,branch=branch,old_size=len(ref),new_size=len(current),
                                      added=sorted(current-ref),removed=sorted(ref-current)))
            for mode in FIXED:
                p = lr.predict_proba(enc.transform(data[prep][mode]))[:,1]
                scores[prep][model,mode] = p
                if prep==LEGACY_PREPROCESSING:
                    record = old[(old.model==model)&(old["mode"]==mode)]
                    for col in ("id","group_id","label_id"):
                        np.testing.assert_array_equal(record[col],val[col])
                    np.testing.assert_allclose(p,record.probability,atol=1e-12,rtol=0)
                    np.testing.assert_array_equal(p>=.5,record.prediction.astype(bool))
                    reproduction[model+"_"+mode] = float(np.max(np.abs(p-record.probability)))
                quality,_ = metrics(y,p)
                for th in (.5,FIXED[mode]):
                    fixed.append(dict(preprocessing=prep,model=model,mode=mode,**info,ap=quality["average_precision"],
                                      roc_auc=quality["roc_auc"],**operating(y,p,th)))
                raw.append(val[["id","group_id","label_id"]].assign(preprocessing=prep,model=model,mode=mode,probability=p))
        print("Measured",prep,flush=True)
    grid,ranks = threshold_tables(val,scores,dimensions)
    deltas = {}
    for (model,mode),a in scores[VERSIONS[0]].items():
        b = scores[VERSIONS[1]][model,mode]
        deltas[model+"_"+mode] = dict(count=int((a!=b).sum()),max_abs=float(np.max(np.abs(a-b))))
        for th in (.5,FIXED[mode]):
            for i in np.flatnonzero((a>=th)!=(b>=th)):
                state = ("TN","FP","FN","TP")
                transitions.append([model,mode,th,val.id.iloc[i],val.group_id.iloc[i],int(y[i]),a[i],b[i],
                                    state[2*y[i]+int(a[i]>=th)],state[2*y[i]+int(b[i]>=th)]])
    eligible,alt = prefer_compact(ranks)
    t = pd.DataFrame(transitions,columns=["model","mode","threshold","id","group_id","label","old_prob","new_prob","before","after"])
    for name,table in (("fixed",pd.DataFrame(fixed)),("sweep",grid),("budgets",ranks),
                       ("predictions",pd.concat(raw)),("transitions",t)):
        save(table,out/(name+".csv"))
    pools = [(p["internal_api"],p["num_threads"]) for p in threadpool_info()]
    assert all(n==1 for _,n in pools)
    write_json(out/"results.json",dict(versions=list(VERSIONS),hashes=hashes,reproduction=reproduction,
               configurations=FAMILIES,python=sys.version,packages={k:version(k) for k in ("numpy","pandas","scikit-learn","pyvi")},
               threadpools=pools,preprocessing=counters,idempotence=idempotence,vocab=vocab,
               fixed=fixed,budget_metrics=ranks.to_dict("records"),deltas=deltas,eligible=eligible,cv_alt=alt))
    print("Confirmation complete",len(t),"fixed threshold flips. Compact eligible:",eligible,flush=True)


def run_cv(folder):
    evidence = folder/"confirmation/results.json"
    res = json.loads(evidence.read_text("utf-8"))
    for name,digest in res["hashes"].items():
        if sha(ROOT/name)!=digest:
            raise ValueError(name)
    out = folder/"stability"
    out.mkdir(exist_ok=False)
    points = [r for r in res["budget_metrics"] if r["budget"]=="Balanced" and r["model"] in ("H",res["cv_alt"])]
    write_json(out/"selection.json",dict(confirmation_sha256=sha(evidence),points=points))
    if not any(r["count"] for r in res["deltas"].values()):
        print("Identical predictions in both versions")
        return
    base_train,base_val,_ = splits()
    rows,assignments = [],[]
    for p in VERSIONS:
        train,val,empty = prepare(base_train,p),prepare(base_val,p),prepare(base_train,p,True)
        for fold,(a,b) in enumerate(grouped_splits(train,5),1):
            tr,held = train.iloc[a],train.iloc[b]
            check_splits(tr,held,val)
            if p==VERSIONS[0]:
                assignments.append(held[["id","group_id","label_id"]].assign(fold=fold))
            for model in ("H",res["cv_alt"]):
                enc,lr,info = fit(tr,Spec(*FAMILIES[model]))
                for pt in points:
                    if (pt["preprocessing"],pt["model"])!=(p,model):
                        continue
                    mode = pt["mode"]
                    prob = lr.predict_proba(enc.transform(held if mode=="full" else empty.iloc[b]))[:,1]
                    row = operating(held.label_id.to_numpy(),prob,pt["threshold"])
                    rows.append(dict(preprocessing=p,model=model,mode=mode,fold=fold,n_train=len(a),n_held=len(b),
                                     dimensions=info["dimensions"],fpr_excess=row["fpr"]-70/348,**row))
            print("CV fold",p,fold,len(tr),len(held),flush=True)
    table = pd.DataFrame(rows)
    folds = pd.concat(assignments)
    assert folds.id.is_unique and set(folds.id)==set(base_train.id) and folds.groupby("group_id").fold.nunique().max()==1
    save(folds,out/"assignments.csv")
    save(table,out/"folds.csv")
    groups = table.groupby(["preprocessing","model","mode","threshold"])
    summary = groups[["recall","precision","macro_f1","fpr","fpr_excess"]].agg(["mean","std","min","max"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary["folds_over_budget"] = groups.fpr_excess.apply(lambda s:int((s>0).sum()))
    save(summary.reset_index(),out/"summary.csv")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--cv",action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        (run_cv if args.cv else run)(run_dir(args.run_id))
