"""Build local LR assets once and check both deserialized LR pipelines."""
import argparse
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
import json
import sys
import warnings
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.lr_preprocessing_comparison import FAMILIES, FIXED, VERSIONS, prepare, verify_legacy, verify_raw
from experiments.feature_ablation import Spec, fit, save
from experiments.tfidf_vocab_sweep import HC, ROOT, run_dir, splits
from src.research import write_json
from src.lr_bundle import BUNDLE_DIR, MODEL_VERSION, PACKAGES, digest, load_production, load_asset, matrix
from src.models_dl import Vocabulary

LR_REFERENCE = run_dir("phase3a-20261213-02")


@contextmanager
def staging_directory(parent):
    """Create with the artifact parent's ordinary access inheritance."""
    staging = parent / (".phase3b-" + uuid4().hex)
    staging.mkdir()
    try:
        yield staging
    finally:
        if staging.exists():
            for name in ("production.joblib","legacy.joblib","metadata.json"):
                (staging/name).unlink(missing_ok=True)
            staging.rmdir()


def build(run, destination):
    if destination.exists():
        raise FileExistsError(f"{destination} đã tồn tại. Dùng verify để kiểm lại.")
    if not (run/"protocol.txt").is_file() or sys.version_info[:3]!=(3,12,10):
        raise RuntimeError("Cần protocol và CPython 3.12.10")
    train,val,hashes = splits()
    verify_raw(ROOT/"clickbait_dataset_vietnamese.csv",(train,val))
    source = LR_REFERENCE/"confirmation/predictions.csv"
    reference = pd.read_csv(source,dtype={"id":str,"group_id":str},converters={"probability":float})
    destination.parent.mkdir(parents=True,exist_ok=True)
    # Fit only in this offline operation. Publish the directory after all checks.
    with staging_directory(destination.parent) as staging:
        dimensions = {}
        for prep, name in zip(VERSIONS,("legacy.joblib","production.joblib"),strict=True):
            data = prepare(train,prep)
            if prep==VERSIONS[0]:
                verify_legacy(train,data,"train")
            enc,lr,info = fit(data,Spec(*FAMILIES["H"]))
            dimensions[prep] = info["dimensions"]
            asset = dict(shared=enc.shared,title=enc.title,scaler=enc.scaler,alpha=enc.alpha,lr=lr)
            if prep==VERSIONS[0]:
                vocab = Vocabulary()
                vocab.build_vocab(data.input_option_b.tolist())
                asset["dl_words"] = vocab.word2idx
                asset["dl_scaler"] = StandardScaler().fit(data[HC].to_numpy())
            joblib.dump(asset,staging/name,compress=3)
            print("Offline LR fit",prep,info["dimensions"],flush=True)
        meta = dict(schema=1,model_version=MODEL_VERSION,legacy_lr_version="lr-h-legacy-v1-1",
                    created=datetime.now().astimezone().isoformat(),preprocessing=VERSIONS[1],
                    dimensions=dimensions[VERSIONS[1]],legacy_dimensions=dimensions[VERSIONS[0]],
                    hc_order=HC,alpha=1.,threshold_policy=dict(name="Balanced",full=.4,masked=.53),
                    parameters=dict(shared=10000,title=6000,ngram_range=[1,2],min_df=2,
                                    C=1.5,penalty="l2",class_weight="balanced",solver="lbfgs",seed=42),
                    dependencies={k:version(k) for k in PACKAGES},python=sys.version,
                    source_sha256={**hashes,str(source.relative_to(ROOT).as_posix()):digest(source)},
                    protocol_sha256=digest(run/"protocol.txt"),reference_atol=1e-12,
                    files={name:dict(bytes=(staging/name).stat().st_size,sha256=digest(staging/name))
                           for name in ("production.joblib","legacy.joblib")})
        write_json(staging/"metadata.json",meta)
        parity = verify(staging,reference,val)
        staging.rename(destination)
    save(pd.DataFrame(parity),run/"serialization_parity.csv")
    print("Published",destination,meta["files"])


def verify(directory, reference, val):
    meta,production = load_production(directory)
    legacy = load_asset(directory,meta,"legacy.joblib")
    rows = []
    for prep,asset in zip(VERSIONS,(legacy,production),strict=True):
        for mode,th in FIXED.items():
            frame = prepare(val,prep,mode=="masked")
            estimate = asset["lr"].predict_proba(matrix(asset,frame,meta["hc_order"]))[:,1]
            ref = reference[(reference.preprocessing==prep)&(reference.model=="H")&(reference["mode"]==mode)]
            for key in ("id","group_id","label_id"):
                np.testing.assert_array_equal(ref[key],val[key])
            np.testing.assert_allclose(estimate,ref.probability,atol=meta["reference_atol"],rtol=0)
            np.testing.assert_array_equal(estimate>=th,ref.probability>=th)
            rows.append(dict(preprocessing=prep,mode=mode,threshold=th,n=len(val),decisions_equal=True,
                             max_abs_delta=float(np.max(np.abs(estimate-ref.probability)))))
    print("Verified serialized LR",rows,flush=True)
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    folder = run_dir(args.run_id)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        if args.verify:
            _,val,_ = splits()
            reference = pd.read_csv(LR_REFERENCE/"confirmation/predictions.csv",dtype={"id":str,"group_id":str},
                                    converters={"probability":float})
            verify(BUNDLE_DIR,reference,val)
        else:
            build(folder,BUNDLE_DIR)
