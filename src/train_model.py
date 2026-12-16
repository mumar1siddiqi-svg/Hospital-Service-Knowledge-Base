r"""
Training & Rigorous Evaluation Pipeline for Hospital NLP ML Router (KRR-A02).

Follows ML best practices:
  1. Stratified Group Split (70% Train / 15% Validation / 15% Held-Out Test)
     grouped by `group_id` so augmented/typo variants of a base query NEVER
     leak across train, validation, and test partitions.
  2. Strict Featurization Ordering: TF-IDF vectorizer is fitted ONLY on the
     training partition for every experiment and CV fold.
  3. Multi-Model Comparison across 3 tasks (Intent, Department, Service):
     - Model A: Multinomial Naive Bayes (Generative Baseline)
     - Model B: L2-Regularized Softmax Logistic Regression (Discriminative)
     - Model C: Calibrated Weighted Ensemble (LR + NB, weight tuned on Val)
  4. 5-Fold Stratified Group Cross-Validation on Train + Validation.
  5. Final evaluation on completely unseen Held-Out Test set with Accuracy,
     Macro-F1, Weighted-F1, Per-Class Precision/Recall/F1, and Confusion Matrix.
  6. Exports production weights (`models/hospital_nlp_router.npz`),
     metadata (`models/hospital_nlp_router_meta.json`), and full evaluation
     report (`models/model_evaluation_report.json`).

Run:
    .\.venv\Scripts\python.exe src\train_model.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml_router import (
    HybridEnsembleClassifier,
    MultinomialNaiveBayesModel,
    SoftmaxLogisticRegressionModel,
    TfidfHybridVectorizer,
)

DATASET_PATH = PROJECT_ROOT / "data" / "training_queries.json"
MODEL_DIR = PROJECT_ROOT / "models"


def compute_metrics(y_true: List[str], y_pred: List[str], classes: List[str]) -> Dict[str, Any]:
    """Compute accuracy, macro/weighted F1, per-class P/R/F1, and confusion matrix."""
    c_to_i = {c: i for i, c in enumerate(classes)}
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in c_to_i and p in c_to_i:
            cm[c_to_i[t], c_to_i[p]] += 1

    total = max(len(y_true), 1)
    accuracy = float(np.trace(cm)) / total

    per_class: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    supports: List[int] = []
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        support = int(np.sum(cm[i, :]))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1s.append(f1)
            supports.append(support)

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = (
        float(np.sum([f * s for f, s in zip(f1s, supports)]) / max(sum(supports), 1))
        if f1s
        else 0.0
    )

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "classes": classes,
        "confusion_matrix": cm.tolist(),
    }


def stratified_group_split(
    samples: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split by `group_id` stratified on `(intent, department_id)` so no augmented
    or typo variants leak across train/val/test sets.
    """
    rng = random.Random(seed)
    groups_by_stratum: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    samples_by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for s in samples:
        gid = s["group_id"]
        samples_by_group[gid].append(s)

    for gid, grp in samples_by_group.items():
        stratum = (grp[0]["intent"], grp[0]["department_id"])
        groups_by_stratum[stratum].append(gid)

    train_s: List[Dict[str, Any]] = []
    val_s: List[Dict[str, Any]] = []
    test_s: List[Dict[str, Any]] = []

    for stratum, gids in sorted(groups_by_stratum.items()):
        gids = list(gids)
        rng.shuffle(gids)
        n = len(gids)
        n_test = max(1, round(n * (1.0 - train_ratio - val_ratio))) if n >= 3 else 0
        n_val = max(1, round(n * val_ratio)) if n >= 4 else 0
        n_train = max(1, n - n_val - n_test)
        for gid in gids[:n_train]:
            train_s.extend(samples_by_group[gid])
        for gid in gids[n_train : n_train + n_val]:
            val_s.extend(samples_by_group[gid])
        for gid in gids[n_train + n_val :]:
            test_s.extend(samples_by_group[gid])

    rng.shuffle(train_s)
    rng.shuffle(val_s)
    rng.shuffle(test_s)
    return train_s, val_s, test_s


def stratified_group_kfold(
    samples: List[Dict[str, Any]], k: int = 5, seed: int = 42
) -> List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Create k stratified group folds with zero group leakage."""
    rng = random.Random(seed)
    samples_by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    groups_by_stratum: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    for s in samples:
        samples_by_group[s["group_id"]].append(s)
    for gid, grp in samples_by_group.items():
        groups_by_stratum[(grp[0]["intent"], grp[0]["department_id"])].append(gid)

    fold_groups: List[List[str]] = [[] for _ in range(k)]
    for _, gids in sorted(groups_by_stratum.items()):
        gids = list(gids)
        rng.shuffle(gids)
        for idx, gid in enumerate(gids):
            fold_groups[idx % k].append(gid)

    folds: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    for f_i in range(k):
        val_gids = set(fold_groups[f_i])
        tr = [s for s in samples if s["group_id"] not in val_gids]
        va = [s for s in samples if s["group_id"] in val_gids]
        folds.append((tr, va))
    return folds


def evaluate_task(
    task_name: str,
    label_key: str,
    X_train: np.ndarray,
    y_train: List[str],
    X_val: np.ndarray,
    y_val: List[str],
    X_test: np.ndarray,
    y_test: List[str],
) -> Dict[str, Any]:
    """Compare Naive Bayes, Logistic Regression, and Tuned Ensemble on a task."""
    classes = sorted(set(y_train) | set(y_val) | set(y_test))

    # Model A: Multinomial Naive Bayes
    nb = MultinomialNaiveBayesModel(alpha=0.12, temperature=1.6).fit(X_train, y_train)
    nb_val = compute_metrics(y_val, nb.predict(X_val), classes)
    nb_test = compute_metrics(y_test, nb.predict(X_test), classes)

    # Model B: L2-Regularized Softmax Logistic Regression
    lr = SoftmaxLogisticRegressionModel(l2_reg=2e-4, lr=0.15, epochs=180, patience=25).fit(
        X_train, y_train, X_val=X_val, y_val_labels=y_val
    )
    lr_val = compute_metrics(y_val, lr.predict(X_val), classes)
    lr_test = compute_metrics(y_test, lr.predict(X_test), classes)

    # Model C: Tune Ensemble weight on Validation Macro-F1
    best_w = 0.72
    best_val_f1 = -1.0
    p_lr_val = lr.predict_proba(X_val)
    p_nb_val = nb.predict_proba(X_val)
    for w in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85):
        p_mix = w * p_lr_val + (1.0 - w) * p_nb_val
        preds = [lr.classes[int(i)] for i in np.argmax(p_mix, axis=1)]
        m = compute_metrics(y_val, preds, classes)
        if m["macro_f1"] > best_val_f1:
            best_val_f1 = m["macro_f1"]
            best_w = w

    p_mix_val = best_w * p_lr_val + (1.0 - best_w) * p_nb_val
    ens_val = compute_metrics(y_val, [lr.classes[int(i)] for i in np.argmax(p_mix_val, axis=1)], classes)

    p_mix_test = best_w * lr.predict_proba(X_test) + (1.0 - best_w) * nb.predict_proba(X_test)
    ens_test = compute_metrics(y_test, [lr.classes[int(i)] for i in np.argmax(p_mix_test, axis=1)], classes)

    print(
        f"  [{task_name:10s}] Val F1 -> NB: {nb_val['macro_f1']:.4f} | LR: {lr_val['macro_f1']:.4f} | "
        f"Ensemble(w={best_w:.2f}): {ens_val['macro_f1']:.4f}  ||  "
        f"Held-Out Test -> Acc: {ens_test['accuracy']:.4f}, Macro-F1: {ens_test['macro_f1']:.4f}"
    )

    return {
        "task": task_name,
        "best_ensemble_lr_weight": best_w,
        "model_comparison": {
            "multinomial_naive_bayes": {
                "val_accuracy": nb_val["accuracy"],
                "val_macro_f1": nb_val["macro_f1"],
                "test_accuracy": nb_test["accuracy"],
                "test_macro_f1": nb_test["macro_f1"],
            },
            "softmax_logistic_regression": {
                "val_accuracy": lr_val["accuracy"],
                "val_macro_f1": lr_val["macro_f1"],
                "test_accuracy": lr_test["accuracy"],
                "test_macro_f1": lr_test["macro_f1"],
            },
            "hybrid_ensemble_lr_nb": {
                "val_accuracy": ens_val["accuracy"],
                "val_macro_f1": ens_val["macro_f1"],
                "test_accuracy": ens_test["accuracy"],
                "test_macro_f1": ens_test["macro_f1"],
            },
        },
        "held_out_test_detailed": ens_test,
    }


def run_5fold_cv(
    trainval_samples: List[Dict[str, Any]],
    ensemble_weights: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """5-fold stratified group CV fitting TF-IDF strictly inside each fold."""
    folds = stratified_group_kfold(trainval_samples, k=5, seed=42)
    task_map = [
        ("intent", "intent"),
        ("department", "department_id"),
        ("service", "service_id"),
    ]
    scores: Dict[str, Dict[str, List[float]]] = {
        t: {"acc": [], "macro_f1": []} for t, _ in task_map
    }

    for tr_fold, va_fold in folds:
        vec = TfidfHybridVectorizer(min_df=2, max_features=5500)
        X_tr = vec.fit_transform([s["text"] for s in tr_fold])
        X_va = vec.transform([s["text"] for s in va_fold])

        for t_name, key in task_map:
            y_tr = [s[key] for s in tr_fold]
            y_va = [s[key] for s in va_fold]
            classes = sorted(set(y_tr) | set(y_va))
            ens = HybridEnsembleClassifier(lr_weight=ensemble_weights[t_name]).fit(X_tr, y_tr)
            m = compute_metrics(y_va, ens.predict(X_va), classes)
            scores[t_name]["acc"].append(m["accuracy"])
            scores[t_name]["macro_f1"].append(m["macro_f1"])

    summary: Dict[str, Dict[str, float]] = {}
    for t_name, d in scores.items():
        summary[t_name] = {
            "cv5_accuracy_mean": round(float(np.mean(d["acc"])), 4),
            "cv5_accuracy_std": round(float(np.std(d["acc"])), 4),
            "cv5_macro_f1_mean": round(float(np.mean(d["macro_f1"])), 4),
            "cv5_macro_f1_std": round(float(np.std(d["macro_f1"])), 4),
        }
        print(
            f"  [5-Fold CV | {t_name:10s}] Acc = {summary[t_name]['cv5_accuracy_mean']:.4f} "
            f"(±{summary[t_name]['cv5_accuracy_std']:.4f}) | "
            f"Macro-F1 = {summary[t_name]['cv5_macro_f1_mean']:.4f} "
            f"(±{summary[t_name]['cv5_macro_f1_std']:.4f})"
        )
    return summary


def train_and_export() -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATASET_PATH}. Run data/build_training_data.py first.")

    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    samples = raw["samples"]
    print("=" * 80)
    print("KRR-A02: TRAINING MULTI-TASK HOSPITAL NLP ML ROUTER")
    print("=" * 80)
    print(f"Loaded {len(samples)} labeled queries from {DATASET_PATH.name}")

    # 1. Zero-leakage Stratified Group Split
    train_s, val_s, test_s = stratified_group_split(samples, train_ratio=0.70, val_ratio=0.15, seed=42)
    train_gids = {s["group_id"] for s in train_s}
    val_gids = {s["group_id"] for s in val_s}
    test_gids = {s["group_id"] for s in test_s}
    assert train_gids.isdisjoint(val_gids) and train_gids.isdisjoint(test_gids) and val_gids.isdisjoint(test_gids)
    print(f"Zero-Leakage Group Split -> Train: {len(train_s)} | Val: {len(val_s)} | Held-Out Test: {len(test_s)}")

    # 2. Strict Featurization Ordering: fit TF-IDF strictly on Train
    eval_vec = TfidfHybridVectorizer(min_df=2, max_features=5500)
    X_train = eval_vec.fit_transform([s["text"] for s in train_s])
    X_val = eval_vec.transform([s["text"] for s in val_s])
    X_test = eval_vec.transform([s["text"] for s in test_s])
    print(f"TF-IDF Vocabulary (Train-only): {len(eval_vec.vocab)} word+char features")

    # 3. Model Comparison & Held-Out Test Evaluation
    print("\n--- Step 1: Model Comparison (Naive Bayes vs Logistic Regression vs Hybrid Ensemble) ---")
    intent_eval = evaluate_task(
        "intent", "intent",
        X_train, [s["intent"] for s in train_s],
        X_val, [s["intent"] for s in val_s],
        X_test, [s["intent"] for s in test_s],
    )
    dept_eval = evaluate_task(
        "department", "department_id",
        X_train, [s["department_id"] for s in train_s],
        X_val, [s["department_id"] for s in val_s],
        X_test, [s["department_id"] for s in test_s],
    )
    svc_eval = evaluate_task(
        "service", "service_id",
        X_train, [s["service_id"] for s in train_s],
        X_val, [s["service_id"] for s in val_s],
        X_test, [s["service_id"] for s in test_s],
    )

    ensemble_weights = {
        "intent": intent_eval["best_ensemble_lr_weight"],
        "department": dept_eval["best_ensemble_lr_weight"],
        "service": svc_eval["best_ensemble_lr_weight"],
    }

    # 4. 5-Fold Stratified Group Cross-Validation
    print("\n--- Step 2: 5-Fold Stratified Group Cross-Validation (Train + Val) ---")
    cv_summary = run_5fold_cv(train_s + val_s, ensemble_weights)

    # 5. Fit Final Production Model on All Curated Data (using tuned hyperparameters)
    print("\n--- Step 3: Fitting Final Production Model & Saving Artifacts ---")
    prod_vec = TfidfHybridVectorizer(min_df=2, max_features=5500)
    X_all = prod_vec.fit_transform([s["text"] for s in samples])

    intent_prod = HybridEnsembleClassifier(lr_weight=ensemble_weights["intent"]).fit(
        X_all, [s["intent"] for s in samples]
    )
    dept_prod = HybridEnsembleClassifier(lr_weight=ensemble_weights["department"]).fit(
        X_all, [s["department_id"] for s in samples]
    )
    svc_prod = HybridEnsembleClassifier(lr_weight=ensemble_weights["service"]).fit(
        X_all, [s["service_id"] for s in samples]
    )

    elapsed_sec = round(time.perf_counter() - t0, 2)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save numpy weights cleanly (portable, fast, safe — no unsafe pickle needed)
    np.savez_compressed(
        MODEL_DIR / "hospital_nlp_router.npz",
        idf=prod_vec.idf,
        intent_lr_W=intent_prod.lr_model.W,
        intent_lr_b=intent_prod.lr_model.b,
        intent_nb_prior=intent_prod.nb_model.class_log_prior,
        intent_nb_feat=intent_prod.nb_model.feature_log_prob,
        dept_lr_W=dept_prod.lr_model.W,
        dept_lr_b=dept_prod.lr_model.b,
        dept_nb_prior=dept_prod.nb_model.class_log_prior,
        dept_nb_feat=dept_prod.nb_model.feature_log_prob,
        svc_lr_W=svc_prod.lr_model.W,
        svc_lr_b=svc_prod.lr_model.b,
        svc_nb_prior=svc_prod.nb_model.class_log_prior,
        svc_nb_feat=svc_prod.nb_model.feature_log_prob,
    )

    training_summary = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_seconds": elapsed_sec,
        "architecture": "Hybrid Word(1-2)+Char(3-5) TF-IDF + Calibrated Ensemble (L2 Softmax LR + Multinomial NB)",
        "total_samples": len(samples),
        "split_sizes": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "vocab_size": len(prod_vec.vocab),
        "zero_group_leakage_verified": True,
        "held_out_test_metrics": {
            "intent": {
                "accuracy": intent_eval["held_out_test_detailed"]["accuracy"],
                "macro_f1": intent_eval["held_out_test_detailed"]["macro_f1"],
            },
            "department": {
                "accuracy": dept_eval["held_out_test_detailed"]["accuracy"],
                "macro_f1": dept_eval["held_out_test_detailed"]["macro_f1"],
            },
            "service": {
                "accuracy": svc_eval["held_out_test_detailed"]["accuracy"],
                "macro_f1": svc_eval["held_out_test_detailed"]["macro_f1"],
            },
        },
        "cv5_metrics": cv_summary,
    }

    meta_payload = {
        "vocab": prod_vec.vocab,
        "nb_temperature": 1.6,
        "intent_classes": intent_prod.classes,
        "dept_classes": dept_prod.classes,
        "svc_classes": svc_prod.classes,
        "ensemble_weights": {
            "intent": ensemble_weights["intent"],
            "dept": ensemble_weights["department"],
            "svc": ensemble_weights["service"],
        },
        "training_summary": training_summary,
    }
    (MODEL_DIR / "hospital_nlp_router_meta.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False), encoding="utf-8"
    )

    report = {
        "summary": training_summary,
        "tasks": {
            "intent": intent_eval,
            "department": dept_eval,
            "service": svc_eval,
        },
        "cv5": cv_summary,
    }
    (MODEL_DIR / "model_evaluation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n[OK] Saved trained model to {MODEL_DIR / 'hospital_nlp_router.npz'}")
    print(f"[OK] Saved evaluation report to {MODEL_DIR / 'model_evaluation_report.json'}")
    print(f"[DONE] Training & evaluation finished in {elapsed_sec}s.")
    return report


if __name__ == "__main__":
    train_and_export()
