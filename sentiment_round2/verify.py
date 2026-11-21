"""Verify exported round-two predictions against cached CV encoder outputs and HTTP."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

import numpy as np
import psutil
from run import ROOT, data, dump
from r2_models import positive_probability, make_model, clear_model_cache
from threadpoolctl import threadpool_limits


def payload_probabilities(payload, texts, vectors):
    selection = payload["selection"]
    if selection["stage"] == "R5_blend":
        a = positive_probability(payload["lexical"], texts)
        b = positive_probability(payload["semantic"], vectors)
        return (1-selection["semantic_weight"])*a + selection["semantic_weight"]*b
    X = vectors if selection["stage"] == "R4_semantic" else texts
    return positive_probability(payload["model"], X)


def timing(values):
    return {"n": len(values), "total_seconds": float(sum(values)),
            "mean_ms": float(np.mean(values)*1000), "p95_ms": float(np.percentile(values,95)*1000)}


def validate_response(result):
    assert set(result) == {"sentiment", "probability"}
    assert type(result["sentiment"]) is int and result["sentiment"] in (-1,1)
    assert type(result["probability"]) is float and 0 <= result["probability"] <= 1


def offline(texts, labels, vectors):
    original_connect, original_connect_ex = socket.socket.connect, socket.socket.connect_ex
    def reject(*args, **kwargs):
        raise AssertionError("Network connection attempted")
    socket.socket.connect = reject
    socket.socket.connect_ex = reject
    try:
        from predict import Round2Predictor
        started = time.perf_counter()
        predictor = Round2Predictor()
        load_seconds = time.perf_counter()-started
        expected_p = payload_probabilities(predictor.payload, texts, vectors)
        durations, responses, actual_p = [], [], []
        process = psutil.Process()
        peak = process.memory_info().rss
        for i,text in enumerate(texts):
            started = time.perf_counter()
            result = predictor.predict(text)
            durations.append(time.perf_counter()-started)
            validate_response(result)
            responses.append(result)
            actual_p.append(result["probability"] if result["sentiment"] == 1 else 1-result["probability"])
            if i % 100 == 0:
                peak = max(peak, process.memory_info().rss)
        np.testing.assert_allclose(actual_p, expected_p, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal([r["sentiment"] for r in responses], np.where(expected_p > predictor.threshold,1,-1))
        for bad in (None,1,[],{},""," \n"):
            try:
                predictor.predict(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid input accepted")
        # Retrain selected classifiers without feature cache, then compare all probabilities.
        selection = predictor.selection
        retrained = {"selection": selection}
        started = time.perf_counter()
        with threadpool_limits(limits=1):
            if selection["stage"] == "R5_blend":
                for name,config,X in (("lexical",selection["lexical_config"],texts),
                                      ("semantic",selection["semantic_config"],vectors)):
                    retrained[name] = make_model(config)
                    retrained[name].fit(X,labels)
                    clear_model_cache(retrained[name])
            else:
                config = selection["config"]
                retrained["model"] = make_model(config)
                retrained["model"].fit(vectors if config["style"] == "semantic" else texts,labels)
                clear_model_cache(retrained["model"])
            reproduced_p = payload_probabilities(retrained,texts,vectors)
        np.testing.assert_allclose(reproduced_p,expected_p,rtol=1e-10,atol=1e-12)
        report = {"offline_socket_connections_blocked": True, "checked_rows": len(texts),
                  "encoder_and_cached_probability_max_difference": float(np.max(np.abs(np.asarray(actual_p)-expected_p))),
                  "refit_probability_max_difference": float(np.max(np.abs(reproduced_p-expected_p))),
                  "refit_and_check_seconds": time.perf_counter()-started,
                  "startup_seconds": load_seconds, "direct": timing(durations),
                  "sampled_direct_process_rss_mib": peak/1024**2}
        del predictor, retrained
        gc.collect()
        from fastapi.testclient import TestClient
        from app import app
        with TestClient(app) as client:
            for text, expected in zip(texts[:10], responses[:10]):
                response = client.post("/predict_sentiment", json={"news_text": text})
                assert response.status_code == 200 and response.json() == expected
            for payload in ({},{"news_text":None},{"news_text":""},{"news_text":1},{"news_text":"  "}):
                assert client.post("/predict_sentiment",json=payload).status_code==422
        report["in_process_api_passed"] = True
        return report, responses
    finally:
        socket.socket.connect, socket.socket.connect_ex = original_connect, original_connect_ex


def http_check(texts, expected):
    import httpx
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 5020))
    with (ROOT / "results/http.log").open("w") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
             "--port", "5020", "--workers", "1", "--no-access-log"],
            cwd=ROOT, stdout=log, stderr=log,
        )
        try:
            with httpx.Client(base_url="http://127.0.0.1:5020",trust_env=False,timeout=30) as client:
                for _ in range(200):
                    if child.poll() is not None:
                        raise RuntimeError((ROOT/"results/http.log").read_text())
                    try:
                        response=client.post("/predict_sentiment",json={"news_text":texts[0]})
                        if response.status_code==200:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(.1)
                else:
                    raise RuntimeError("Server startup timed out")
                server = psutil.Process(child.pid)
                peak = server.memory_info().rss
                durations = []
                for i,(text,value) in enumerate(zip(texts,expected)):
                    started = time.perf_counter()
                    response = client.post("/predict_sentiment", json={"news_text": text})
                    durations.append(time.perf_counter()-started)
                    assert response.status_code==200 and response.json()==value
                    if i%100==0:
                        peak=max(peak,server.memory_info().rss)
                return {"timing":timing(durations),"sampled_server_rss_mib":peak/1024**2,
                        "all_predictions_match":True,"startup_excluded":True,"port":5020}
        finally:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true")
    args = parser.parse_args()
    _, texts, labels = data()
    vectors = np.load(ROOT / "assets/embeddings.npy")
    metadata = json.loads((ROOT / "results/final_selection.json").read_text())
    assert hashlib.sha256((ROOT/"models/sentiment_round2.joblib").read_bytes()).hexdigest()==metadata["model_sha256"]
    report,responses=offline(texts,labels,vectors)
    report["platform"] = platform.platform()
    report["scope"] = "Local sentiment-only process; combined Linux Docker remains unverified"
    dump(ROOT/"results/verification.json",report)
    if args.http:
        report["http"]=http_check(texts,responses)
        dump(ROOT/"results/verification.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
