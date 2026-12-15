"""Run real local inference, parity and startup measurements. No fit or test split."""
import argparse
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

from experiments.tfidf_vocab_sweep import ROOT, run_dir
from experiments.feature_ablation import save
from src.lr_bundle import BUNDLE_DIR, LR_NAME, MODEL_VERSION
from src.research import write_json

LR_REFERENCE = run_dir("phase3a-20261213-02")
TOL = 1e-12


@contextmanager
def no_fit():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    with ExitStack() as stack:
        for cls in (TfidfVectorizer,LogisticRegression,MinMaxScaler,StandardScaler):
            for method in ("fit","fit_transform","partial_fit"):
                if hasattr(cls,method):
                    stack.enter_context(patch.object(cls,method,side_effect=AssertionError(f"Unexpected {cls.__name__}.{method}")))
        yield


def serve():
    from threading import Thread
    import uvicorn
    with no_fit():
        from app import app
        print("Startup fit guard active",flush=True)
        server = uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=0,access_log=False))
        def wait_for_parent():
            sys.stdin.readline()
            server.should_exit = True
        Thread(target=wait_for_parent,daemon=True).start()
        server.run()


@contextmanager
def local_server(out, cold):
    log = out/f"server_{cold}.txt"
    env = dict(os.environ,PYTHONUTF8="1",GRADIO_ANALYTICS_ENABLED="False",OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    with log.open("xb") as stream, requests.Session() as http:
        http.trust_env = False
        start = time.perf_counter()
        proc = subprocess.Popen([sys.executable,"-X","utf8","-B","-m","experiments.lr_runtime_benchmark","--serve"],
                                cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT)
        try:
            while time.perf_counter()-start<75:
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text("utf-8"))
                s = log.read_text("utf-8",errors="replace")
                match = re.search(r"Uvicorn running on http://127\.0\.0\.1:(\d+)",s)
                if match:
                    url = f"http://127.0.0.1:{match[1]}"
                    try:
                        health = http.get(url+"/api/health",timeout=2)
                        health.raise_for_status()
                        break
                    except requests.ConnectionError:
                        pass
                time.sleep(.03)
            else:
                raise TimeoutError(log)
            startup = (time.perf_counter()-start)*1000
            assert "Startup fit guard active" in log.read_text("utf-8")
            health = health.json()
            assert health["model_version"]==MODEL_VERSION
            server_pid = int(re.search(r"Started server process \[(\d+)\]",s)[1])
            yield http,url,server_pid,startup,health
        finally:
            if proc.poll() is None:
                proc.stdin.close()  # EOF requests shutdown from the actual server subprocess
            code = proc.wait(timeout=15)
            print("Stopped owned launcher",proc.pid,"exit",code,flush=True)
            if code != 0:
                raise RuntimeError(f"Server exit {code}. See {log}")


def post(http,url,path,payload):
    r = http.post(url+path,json=payload,timeout=20)
    r.raise_for_status()
    return r.json()


def verify_result(out,score,mode,th,model=LR_NAME):
    assert abs(out["score"]-score)<=TOL
    assert out["is_clickbait"] == (score>=th)
    assert out["effective_threshold"]==th and out["input_mode"]==mode
    assert out["effective_model"]==out["requested_model"]==model
    if model==LR_NAME:
        assert out["model_version"]==MODEL_VERSION and out["preprocessing_version"]=="vi-v2"
        xai = out["xai"]
        assert abs(sum(v["contribution"] for v in xai["positive"]+xai["negative"])+xai["intercept"]-xai["logit"])<=1e-10
        np.testing.assert_allclose(1/(1+np.exp(-xai["logit"])),score,atol=TOL,rtol=0)


def check_routes(out):
    val = pd.read_csv(ROOT/"data/processed/val.csv",dtype={"id":str}).fillna("")
    ref = pd.read_csv(LR_REFERENCE/"confirmation/predictions.csv",dtype={"id":str},converters={"probability":float})
    ref = ref[(ref.preprocessing=="d04-v2")&(ref.model=="H")]
    from app import ENGINE, gradio_app
    analyze = next(fn.fn for fn in gradio_app.fns.values() if getattr(fn.fn, "__name__", None) == "analyze_selected")
    rows,smoke = [],{}
    with local_server(out,1) as (http,url,pid,startup,health):
        write_json(out/"health.json",health)
        for mode,th in (("full",.4),("masked",.53)):
            reference = ref[ref["mode"]==mode].set_index("id").probability.to_dict()
            articles = [dict(id=r.id,title=r.title,lead_paragraph=r.lead_paragraph if mode=="full" else "")
                        for r in val.itertuples(index=False)]
            for i in range(0,len(articles),16):
                batch = articles[i:i+16]
                a = ENGINE.predict_batch(batch)
                b = post(http,url,"/api/predict_batch",{"items":batch})["results"]
                for item,batch_local,batch_http in zip(batch,a,b,strict=True):
                    single = {"title":item["title"],"lead_paragraph":item["lead_paragraph"]}
                    expected = reference[item["id"]]
                    local = ENGINE.predict_single(**single)
                    api = post(http,url,"/api/predict",single)
                    assert batch_local["id"]==batch_http["id"]==item["id"]
                    for name,result in (("engine_single",local),("engine_batch",batch_local),
                                        ("api_single",api),("api_batch",batch_http)):
                        verify_result(result,expected,mode,th)
                        assert result["threshold_source"]=="model_default"
                        rows.append(dict(id=item["id"],mode=mode,path=name,expected=expected,
                                         score=result["score"],absolute_delta=abs(result["score"]-expected),
                                         threshold=result["effective_threshold"],decision=result["is_clickbait"],
                                         preprocessing=result["preprocessing_version"],model=result["effective_model"],
                                         model_version=result["model_version"]))
            item = articles[0]
            with patch.object(ENGINE,"_response",wraps=ENGINE._response) as render:
                verdict = analyze(item["title"], item["lead_paragraph"], 40, LR_NAME, 53, False)
            args = render.call_args.args
            assert args[0:4]==(LR_NAME,"vi-v2",mode,reference[item["id"]]) and args[4]==th
            assert len(args[8]) == 12 and "Điểm chưa hiệu chỉnh" in verdict
            assert MODEL_VERSION in verdict and "Đóng góp có dấu vào logit" in verdict
            smoke["web_"+mode] = dict(score=args[3],threshold=args[4],mode=args[2],model=args[0])
        base = post(http,url,"/api/predict",{"title":"Quỹ quý?"})
        null = post(http,url,"/api/predict",{"title":"Quỹ quý?","lead_paragraph":None,"sensitivity":None})
        over = post(http,url,"/api/predict",{"title":"Quỹ quý?","lead_paragraph":"\u2003","sensitivity":.50})
        assert base["score"]==null["score"]==over["score"] and base["effective_threshold"]==null["effective_threshold"]==.53
        assert over["effective_threshold"]==.5 and over["threshold_source"]=="explicit_override"
        smoke.update(default=base,override=over)
        for route, payload in (("predict",{"title":"\u2003"}),("predict",{"title":"x","sensitivity":.19}),
                               ("predict_batch",{"items":[]}),("predict_batch",{"items":[{"id":"x","title":None}]})):
            response = http.post(url+"/api/"+route,json=payload,timeout=10)
            assert response.status_code==422
            smoke[route+str(len(smoke))] = dict(status=response.status_code,body=response.json())
        bad = http.post(url+"/api/predict",json={"title":"Quỹ quý?","model_choice":"unknown"},timeout=10)
        assert bad.status_code==503 and bad.json()["effective_model"] is None
        smoke["unknown"] = dict(status=bad.status_code,body=bad.json())
        table = pd.DataFrame(rows)
        save(table,out/"prediction_parity.csv")
        write_json(out/"smoke.json",smoke)
        print("Parity rows",len(rows),"max abs",table.absolute_delta.max(),flush=True)
        return startup,health


def percentile_table(rows):
    report = []
    for name in dict.fromkeys(r["metric"] for r in rows):
        values = [r["value"] for r in rows if r["metric"]==name]
        report.append(dict(metric=name,n=len(values),median=float(np.median(values)),p95=float(np.percentile(values,95)),
                           minimum=min(values),maximum=max(values)))
    return report


def measure(folder):
    out = folder/"runtime_verified"
    out.mkdir(exist_ok=False)
    from app import ENGINE
    # Parity uses its own server, benchmark each cold start with a fresh process.
    check_routes(out)
    cases = [{"id":str(i),"title":"Quỹ hỗ trợ học sinh có gì mới?",
              "lead_paragraph":"Ban tổ chức công bố danh sách hỗ trợ học sinh." if i%2 else ""}
             for i in range(16)]
    one = {k:v for k,v in cases[0].items() if k!="id"}
    batch = {"items":cases}
    marks = []
    def add(metric,value):
        marks.append(dict(metric=metric,value=value))
    for cold in (2,3,4):
        with local_server(out,cold) as (http,url,pid,startup,health):
            add("cold_startup_ms",startup)
            add("model_load_ms",health["model_load_ms"])
            add("startup_fit_calls",0)
            if cold!=4:
                continue
            try:
                import psutil
                add("server_rss_after_startup_bytes",psutil.Process(pid).memory_info().rss)
            except ImportError:
                print("RSS unavailable without psutil")
            methods = {"engine_single_ms":lambda:ENGINE.predict_single(**one),
                       "engine_batch16_ms":lambda:ENGINE.predict_batch(cases),
                       "http_single_ms":lambda:post(http,url,"/api/predict",one),
                       "http_batch16_ms":lambda:post(http,url,"/api/predict_batch",batch)}
            for call in methods.values():
                for _ in range(3):
                    call()
            for i in range(30):
                for metric,call in methods.items():
                    t = time.perf_counter_ns()
                    call()
                    add(metric,(time.perf_counter_ns()-t)/1e6)
            try:
                import psutil
                add("server_rss_after_warm_bytes",psutil.Process(pid).memory_info().rss)
            except ImportError:
                pass
    for name in ("production.joblib","dl_features.joblib","metadata.json"):
        add(name+"_bytes",(BUNDLE_DIR/name).stat().st_size)
    summary = percentile_table(marks)
    save(pd.DataFrame(marks),out/"timings.csv")
    save(pd.DataFrame(summary),out/"benchmark.csv")
    write_json(out/"benchmark.json",dict(platform=platform.platform(),cpu=platform.processor(),
              logical_cpus=os.cpu_count(),python=sys.version,versions={k:version(k) for k in ("gradio","fastapi","uvicorn","numpy","scikit-learn")},
              iterations=30,cold_runs=3,warmup=3,batch_size=16,threads=1,
              fit_guard="TfidfVectorizer, LogisticRegression, MinMaxScaler, StandardScaler",
              summary=summary))
    print("Benchmark",summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id",nargs="?")
    parser.add_argument("--serve",action="store_true")
    args = parser.parse_args()
    if args.serve:
        serve()
    else:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1),no_fit():
            measure(run_dir(args.run_id))
