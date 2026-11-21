"""Supplementary vector-retrieval baseline; every index contains training rows only.

This is nearest-neighbor voting, without an LLM. It is reported separately from
the prespecified R0-R6 model-selection procedure.
"""
import json
import time
import numpy as np
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from run import ROOT, SEED, data, dump, save_csv, choose_threshold, metrics


def nearest(vectors, train, query):
    similarity = vectors[query] @ vectors[train].T
    best = np.argpartition(-similarity, 20, axis=1)[:, :21]
    values = np.take_along_axis(similarity, best, axis=1)
    order = np.argsort(-values, axis=1)
    return train[np.take_along_axis(best, order, axis=1)], np.take_along_axis(values, order, axis=1)


def predict(neighbors, similarities, labels, k, temperature):
    weights = softmax(similarities[:, :k].astype(np.float64) / temperature, axis=1)
    return np.clip(np.sum(weights * (labels[neighbors[:, :k]] == 1), axis=1), 0.0, 1.0)


def main():
    ids, texts, labels = data()
    vectors = np.load(ROOT / "assets/embeddings.npy")
    records, folds = [], []
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for fold, (train, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(vectors, labels), 1):
            inner = []
            fold_ids = np.zeros(len(train), dtype=int)
            for i, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=SEED+fold).split(vectors[train], labels[train])):
                assert not set(train[a]) & set(train[b])
                neighbors, similarities = nearest(vectors, train[a], train[b])
                inner.append((b, neighbors, similarities)); fold_ids[b] = i
            candidates = []
            for k in (3, 9, 21):
                for temperature in (0.05, 0.1, 0.2):
                    p = np.zeros(len(train))
                    for b, neighbors, similarities in inner:
                        p[b] = predict(neighbors, similarities, labels, k, temperature)
                    score, threshold = choose_threshold(labels[train], p, fold_ids)
                    candidates.append({"k": k, "temperature": temperature, "threshold": threshold, "inner_f1": score})
            best = max(candidates, key=lambda row: row["inner_f1"])
            assert not set(train) & set(valid)
            neighbors, similarities = nearest(vectors, train, valid)
            p = predict(neighbors, similarities, labels, best["k"], best["temperature"])
            result = {"fold": fold, "config": best, "metrics": metrics(labels[valid], p, best["threshold"])}
            folds.append(result)
            records.extend({"doc_id": int(ids[i]), "fold": fold, "true_label": int(labels[i]),
                            "predicted_label": 1 if prob > best["threshold"] else -1,
                            "positive_probability": float(prob)} for i, prob in zip(valid, p))
            print(f"Retrieval fold {fold}: {result['metrics']['weighted_f1']:.6f}", flush=True)
    dump(ROOT / "results/retrieval_comparison.json", {"folds": folds,
        "mean_f1": float(np.mean([row["metrics"]["weighted_f1"] for row in folds])),
        "seconds": time.perf_counter()-started, "index_scope": "training fold only; validation indices never indexed",
        "llm_used": False, "included_in_R6_selection": False})
    save_csv(ROOT / "results/retrieval_oof.csv", records)


if __name__ == "__main__":
    main()
