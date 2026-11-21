"""Export the already-evaluated R3 family as a low-memory deployment alternative."""
import argparse
import hashlib
import os
import socket
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from run import ROOT, data, dump, protocol
from r2_models import make_model, positive_probability
from verify import http_check, validate_response, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true")
    args = parser.parse_args()
    import json
    signature = protocol(ROOT / "results")
    state = json.loads((ROOT / "results/checkpoints/search_full_R3_nb.json").read_text())
    assert state["signature"] == signature
    selected = max(state["scores"], key=lambda row: row["inner_f1"])
    selection = {"stage": "R3_nb", **{k: selected[k] for k in ("config", "threshold", "inner_f1")}}
    _, texts, labels = data()
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model = make_model(selection["config"])
        model.fit(texts, labels)
    refit_seconds = time.perf_counter()-started
    expected = positive_probability(model, texts)
    path = ROOT / "models/sentiment_lightweight.joblib"
    joblib.dump({"selection": selection, "classes": [-1, 1], "signature": signature, "model": model}, path, compress=3)
    dump(ROOT / "results/lightweight_selection.json", {"best": selection, "signature": signature,
         "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
         "refit_seconds": refit_seconds, "evaluation": "R3_nb outer five-fold mean F1 0.8469199848565336"})
    from predict import Round2Predictor
    original_connect, original_connect_ex = socket.socket.connect, socket.socket.connect_ex
    def reject(*args, **kwargs):
        raise AssertionError("Unexpected network connection")
    socket.socket.connect = reject
    socket.socket.connect_ex = reject
    durations, responses = [], []
    try:
        predictor = Round2Predictor(profile="lightweight")
        assert predictor.encoder is None
        for text in texts:
            start = time.perf_counter()
            value = predictor.predict(text)
            durations.append(time.perf_counter()-start)
            validate_response(value)
            responses.append(value)
        restored = [x["probability"] if x["sentiment"] == 1 else 1-x["probability"] for x in responses]
        np.testing.assert_allclose(restored, expected, rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal([x["sentiment"] for x in responses], np.where(expected > selection["threshold"], 1, -1))
    finally:
        socket.socket.connect, socket.socket.connect_ex = original_connect, original_connect_ex
    report = {"offline_connections_blocked": True, "all_predictions_match": True,
              "checked_rows": len(texts), "direct": timing(durations), "refit_seconds": refit_seconds}
    dump(ROOT / "results/lightweight_verification.json", report)
    if args.http:
        os.environ["SENTIMENT_PROFILE"] = "lightweight"
        report["http"] = http_check(texts, responses)
        dump(ROOT / "results/lightweight_verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
