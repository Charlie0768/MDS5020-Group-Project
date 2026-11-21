"""Round-two paired experiments. All tuning and blending uses inner-fold predictions."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
from openpyxl import load_workbook
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from r2_models import make_model, positive_probability, clear_model_cache

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "Subtask1-sentiment_analysis/training_news-sentiment.xlsx"
SEED = 20261121
THRESHOLDS = [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
BASE = {"style": "base", "model": "lr", "C": 2.0, "weight": "balanced"}
SEARCH = {
    "R0_fixed_v1": [BASE],
    "R1_weight_threshold": [dict(style="base", model="lr", C=c, weight=w)
        for c in (0.5, 2., 8.) for w in ("none", "balanced", "neg1.4", "neg1.8", "neg2.2")],
    "R2_text": [dict(style=s, model=m, C=c, weight=w)
        for s in ("finance", "negation", "trigram", "signals") for m in ("lr", "svm")
        for c in (0.5, 2., 8.) for w in ("none", "balanced")],
    "R3_nb": [dict(style="nb", model="lr", C=c, weight=w, alpha=a)
        for a in (0.5, 1.) for c in (0.5, 2., 8.) for w in ("none", "balanced")],
    "R4_semantic": [dict(style="semantic", model="lr", C=c, weight=w)
        for c in (0.5, 2., 8., 32.) for w in ("none", "balanced")],
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def data():
    workbook = load_workbook(DATA, read_only=True, data_only=True)
    rows = list(workbook["train"].values)[1:]
    workbook.close()
    ids, texts, labels = zip(*rows)
    assert all(isinstance(t, str) and t.strip() for t in texts)
    assert set(labels) == {-1, 1}
    return np.asarray(ids), np.asarray(texts, dtype=object), np.asarray(labels, dtype=int)


def metrics(y, p, threshold):
    predicted = np.where(p > threshold, 1, -1)
    return {"weighted_f1": float(f1_score(y, predicted, average="weighted")),
            "macro_f1": float(f1_score(y, predicted, average="macro")),
            "confusion_matrix": confusion_matrix(y, predicted, labels=[-1, 1]).tolist(),
            "classification_report": classification_report(y, predicted, output_dict=True, zero_division=0),
            "brier": float(brier_score_loss(y == 1, p)),
            "log_loss": float(log_loss(y, np.column_stack([1-p, p]), labels=[-1, 1]))}


def mean_fold_f1(y, p, fold_ids, threshold):
    return float(np.mean([f1_score(y[fold_ids == i], np.where(p[fold_ids == i] > threshold, 1, -1),
                                   average="weighted") for i in range(3)]))


def choose_threshold(y, p, fold_ids, thresholds=THRESHOLDS):
    scores = [(mean_fold_f1(y, p, fold_ids, t), t) for t in thresholds]
    return max(scores, key=lambda pair: (pair[0], -abs(pair[1] - 0.5)))


def protocol(output):
    files = [ROOT / name for name in ("run.py", "r2_models.py", "sentiment_features.py")]
    encoder = json.loads((ROOT / "assets/encoder/provenance.json").read_text())
    spec = {"seed": SEED, "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest(),
            "outer": "stratified 5 folds, same seed as v1", "inner": "stratified 3 folds",
            "search": SEARCH, "thresholds": THRESHOLDS, "blend_semantic_weights": [0.25, 0.5, 0.75],
            "semantic_encoder": "paraphrase-multilingual-MiniLM-L12-v2, frozen qint8 ONNX, 128 tokens, mean pool + L2",
            "encoder_revision": encoder["revision"],
            "encoder_model_sha256": encoder["files"]["onnx/model_qint8_arm64.onnx"]["sha256"],
            "embedding_batch_size": 1,
            "selection": "maximum mean inner-fold weighted F1; exact tie prefers earlier candidate",
            "evaluation_caveat": "Round 2 was designed after inspecting v1 errors; outer scores are development estimates.",
            "versions": {p: importlib.metadata.version(p) for p in ("numpy", "scikit-learn", "scipy", "onnxruntime")}}
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    path = output / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text())["signature"] == signature, "Use a new output directory for changed experiments"
    dump(path, {"signature": signature, **spec})
    return signature


def search(stage, X, y, seed, cache, output, key, signature):
    path = output / "checkpoints" / f"search_{key}_{stage}.json"
    state = json.loads(path.read_text()) if path.exists() else {"signature": signature, "scores": []}
    assert state["signature"] == signature
    splits = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y))
    fold_ids = np.zeros(len(y), dtype=int)
    for i, (_, valid) in enumerate(splits):
        fold_ids[valid] = i
    for config in SEARCH[stage][len(state["scores"]):]:
        started = time.perf_counter()
        p = np.zeros(len(y))
        for train, valid in splits:
            estimator = make_model(config, cache, seed)
            estimator.fit(X[train], y[train])
            p[valid] = positive_probability(estimator, X[valid])
        assert np.isfinite(p).all()
        thresholds = [0.5] if stage == "R0_fixed_v1" else THRESHOLDS
        score, threshold = choose_threshold(y, p, fold_ids, thresholds)
        state["scores"].append({"config": config, "threshold": threshold, "inner_f1": score,
                                "inner_probabilities": p.tolist(), "seconds": time.perf_counter() - started})
        dump(path, state)
        print(f"{key} {stage} {len(state['scores'])}/{len(SEARCH[stage])} F1={score:.5f} t={threshold}", flush=True)
    best = max(state["scores"], key=lambda row: row["inner_f1"])
    return {"stage": stage, **best, "inner_fold_ids": fold_ids.tolist()}


def fit_outer(stage, train, valid, texts, labels, vectors, cache, output, fold, signature):
    path = output / "checkpoints" / f"outer_{fold}_{stage}.json"
    if path.exists():
        result = json.loads(path.read_text())
        assert result["signature"] == signature
        return result
    started = time.perf_counter()
    X = vectors if stage == "R4_semantic" else texts
    best = search(stage, X[train], labels[train], SEED + fold, cache, output, fold, signature)
    model = make_model(best["config"], cache, SEED + fold)
    model.fit(X[train], labels[train])
    p = positive_probability(model, X[valid])
    result = {"signature": signature, "fold": fold, "valid_indices": valid.tolist(), "best": best,
              "positive_probabilities": p.tolist(), "metrics": metrics(labels[valid], p, best["threshold"]),
              "seconds": time.perf_counter() - started}
    dump(path, result)
    print(f"OUTER {fold} {stage} F1={result['metrics']['weighted_f1']:.6f} {best['config']} t={best['threshold']}", flush=True)
    return result


def blend_choice(lexical, semantic, y):
    fold_ids = np.asarray(lexical["inner_fold_ids"])
    assert lexical["inner_fold_ids"] == semantic["inner_fold_ids"]
    choices = []
    for weight in (0.25, 0.5, 0.75):
        p = (1-weight)*np.asarray(lexical["inner_probabilities"]) + weight*np.asarray(semantic["inner_probabilities"])
        score, threshold = choose_threshold(y, p, fold_ids)
        choices.append({"stage": "R5_blend", "inner_f1": score, "threshold": threshold,
                        "semantic_weight": weight, "lexical_stage": lexical["stage"],
                        "lexical_config": lexical["config"], "semantic_config": semantic["config"],
                        "inner_fold_ids": fold_ids.tolist(), "inner_probabilities": p.tolist()})
    return max(choices, key=lambda row: row["inner_f1"])


def aggregate(output, labels, ids, texts):
    stages = list(SEARCH) + ["R5_blend", "R6_selected"]
    summary = []
    for stage in stages:
        paths = [output / "checkpoints" / f"outer_{fold}_{stage}.json" for fold in range(1, 6)]
        if not all(path.exists() for path in paths):
            continue
        results = [json.loads(path.read_text()) for path in paths]
        rows, scores = [], []
        p = np.zeros(len(labels)); predictions = np.zeros(len(labels), dtype=int)
        for result in results:
            index = np.asarray(result["valid_indices"])
            values = np.asarray(result["positive_probabilities"])
            threshold = result["best"]["threshold"]
            predicted = np.where(values > threshold, 1, -1)
            p[index] = values; predictions[index] = predicted
            scores.append(result["metrics"]["weighted_f1"])
            rows.extend({"doc_id": int(ids[i]), "fold": result["fold"], "text": texts[i],
                         "true_label": int(labels[i]), "predicted_label": int(pred),
                         "positive_probability": float(prob), "threshold": threshold}
                        for i, pred, prob in zip(index, predicted, values))
        save_csv(output / f"{stage}_oof.csv", rows)
        summary.append({"stage": stage, "fold_f1": scores, "mean_f1": float(np.mean(scores)),
                        "std_f1": float(np.std(scores, ddof=1)),
                        "confusion_matrix": confusion_matrix(labels, predictions, labels=[-1, 1]).tolist(),
                        "classification_report": classification_report(labels, predictions, output_dict=True, zero_division=0),
                        "seconds": sum(row["seconds"] for row in results)})
    dump(output / "comparison.json", summary)
    if summary:
        save_csv(output / "comparison.csv", [{"stage": x["stage"], "mean_weighted_f1": x["mean_f1"],
                 "std": x["std_f1"], **{f"fold_{i}": s for i, s in enumerate(x["fold_f1"], 1)}} for x in summary])


def learning_curves(texts, labels, output, signature):
    path = output / "learning_curve.json"
    if path.exists():
        assert json.loads(path.read_text())["signature"] == signature
        return
    rows = []
    for fold, (train, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(texts, labels), 1):
        for fraction in (0.25, 0.5, 0.75, 1.):
            subset = train
            if fraction < 1:
                subset, _ = train_test_split(train, train_size=fraction, stratify=labels[train], random_state=SEED + fold)
            model = make_model(BASE)
            model.fit(texts[subset], labels[subset])
            rows.append({"fold": fold, "fraction": fraction, "train_n": len(subset),
                         "train_f1": metrics(labels[subset], positive_probability(model, texts[subset]), .5)["weighted_f1"],
                         "valid_f1": metrics(labels[valid], positive_probability(model, texts[valid]), .5)["weighted_f1"]})
            print("LEARNING", rows[-1], flush=True)
    dump(path, {"signature": signature, "rows": rows})
    save_csv(output / "learning_curve.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("learning", "lexical", "semantic", "final", "all"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    signature = protocol(output)
    ids, texts, labels = data()
    vectors = None
    if args.stage in ("semantic", "final", "all"):
        vectors = np.load(ROOT / "assets/embeddings.npy")
        embedding_info = json.loads((ROOT / "assets/embeddings.json").read_text())
        assert embedding_info["data_sha256"] == hashlib.sha256(DATA.read_bytes()).hexdigest()
        assert vectors.shape == (len(texts), 384) and np.isfinite(vectors).all()
    cache = joblib.Memory(ROOT / ".training_cache", verbose=0)
    with threadpool_limits(limits=1):
        if args.stage in ("learning", "all"):
            learning_curves(texts, labels, output, signature)
        if args.stage in ("lexical", "semantic", "all"):
            for fold, (train, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(texts, labels), 1):
                if args.stage in ("lexical", "all"):
                    for stage in list(SEARCH)[:4]:
                        fit_outer(stage, train, valid, texts, labels, vectors, cache, output, fold, signature)
                if args.stage in ("semantic", "all"):
                    semantic = fit_outer("R4_semantic", train, valid, texts, labels, vectors, cache, output, fold, signature)
                    lexical_results = [json.loads((output / f"checkpoints/outer_{fold}_{s}.json").read_text()) for s in list(SEARCH)[:4]]
                    lexical = max(lexical_results, key=lambda row: row["best"]["inner_f1"])
                    best = blend_choice(lexical["best"], semantic["best"], labels[train])
                    w = best["semantic_weight"]
                    p = (1-w)*np.asarray(lexical["positive_probabilities"]) + w*np.asarray(semantic["positive_probabilities"])
                    blend = {"signature": signature, "fold": fold, "best": best, "valid_indices": valid.tolist(),
                             "positive_probabilities": p.tolist(), "metrics": metrics(labels[valid], p, best["threshold"]), "seconds": 0}
                    dump(output / f"checkpoints/outer_{fold}_R5_blend.json", blend)
                    selected = max(lexical_results + [semantic, blend], key=lambda row: row["best"]["inner_f1"])
                    selected = {**selected, "seconds": sum(row["seconds"] for row in lexical_results + [semantic])}
                    dump(output / f"checkpoints/outer_{fold}_R6_selected.json", selected)
                    print(f"OUTER {fold} selected={selected['best']['stage']} F1={selected['metrics']['weighted_f1']:.6f}", flush=True)
                aggregate(output, labels, ids, texts)
                cache.clear(warn=False)
        if args.stage in ("final", "all"):
            bests = []
            for stage in SEARCH:
                X = vectors if stage == "R4_semantic" else texts
                bests.append(search(stage, X, labels, SEED, cache, output, "full", signature))
            lexical = max(bests[:4], key=lambda row: row["inner_f1"])
            bests.append(blend_choice(lexical, bests[4], labels))
            selected = max(bests, key=lambda row: row["inner_f1"])
            payload = {"selection": selected, "classes": [-1, 1], "signature": signature}
            if selected["stage"] == "R5_blend":
                for name, config, X in (("lexical", selected["lexical_config"], texts), ("semantic", selected["semantic_config"], vectors)):
                    model = make_model(config, cache)
                    model.fit(X, labels)
                    clear_model_cache(model)
                    payload[name] = model
            else:
                X = vectors if selected["config"]["style"] == "semantic" else texts
                model = make_model(selected["config"], cache)
                model.fit(X, labels)
                clear_model_cache(model)
                payload["model"] = model
            # Inner predictions remain in results, keeping the runtime artifact compact.
            payload["selection"] = {k: v for k, v in selected.items() if k not in ("inner_probabilities", "inner_fold_ids")}
            model_path = output.parent / "models/sentiment_round2.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(payload, model_path, compress=3)
            dump(output / "final_selection.json", {"best": payload["selection"], "signature": signature,
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(), "bytes": model_path.stat().st_size,
                "all_stage_inner_scores": [{"stage": row["stage"], "inner_f1": row["inner_f1"], "threshold": row["threshold"]} for row in bests]})
            cache.clear(warn=False)
            print("FINAL", payload["selection"], flush=True)


if __name__ == "__main__":
    main()
