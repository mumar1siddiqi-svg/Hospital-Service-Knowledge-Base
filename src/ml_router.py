"""
Multi-Task Neuro-Symbolic ML/NLP Router for Hospital Service KB (KRR-A02).

Implements a lightweight, production-ready, zero-external-ML-dependency
Machine Learning NLP pipeline powered by NumPy:
  1. Hybrid Word (1-2 gram) + Character (3-5 gram) Sublinear TF-IDF Vectorizer
     (captures medical/administrative phrases AND handles spelling typos).
  2. Three supervised ML tasks trained on curated hospital desk queries:
     - Intent / Safety Classifier (ROUTINE_ROUTING | DIAGNOSTIC_REFUSAL | EMERGENCY_REDIRECT)
     - Department Routing Classifier (all 12 hospital departments with calibrated probabilities)
     - Service Classifier (all 16 services + NONE)
  3. Ensemble combining L2-Regularized Softmax Logistic Regression + Class-Balanced
     Multinomial Naive Bayes for both discriminative sharpness and typo resilience.
  4. Structured NLU Entity Extractor (age, day, language, hour, wheelchair, walk-in,
     referral, insurance, doctor name, inpatient visit, facility).

Strictly non-diagnostic: predicts administrative routing & safety intent only.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


def _normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\-']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "need",
    "want", "please", "hello", "could", "would", "today", "there", "where",
    "what", "when", "which", "about", "into", "your", "their", "excuse",
    "visiting", "hospital", "appointment", "book", "schedule", "looking",
    "direct", "help", "desk",
}


def _extract_tokens(text: str) -> List[str]:
    norm = _normalize_text(text)
    if not norm:
        return []
    words = [w for w in norm.split() if len(w) >= 2 or w.isdigit()]
    feats: List[str] = []

    # Word unigrams (keep all words so Intent words like "what", "diagnose", "help" stay available!)
    for w in words:
        feats.append(f"w:{w}")

    # Word bigrams
    for i in range(len(words) - 1):
        feats.append(f"b:{words[i]}_{words[i + 1]}")

    # Character n-grams (3 to 5) ONLY on informative non-stopword content words!
    for w in words:
        if len(w) >= 3 and w.isalpha() and w not in _STOPWORDS:
            padded = f"<{w}>"
            for n in (3, 4, 5):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        feats.append(f"c{n}:{padded[i : i + n]}")
    return feats


class TfidfHybridVectorizer:
    """Pure-NumPy sublinear Word+Char TF-IDF Vectorizer with L2 normalization."""

    def __init__(self, min_df: int = 2, max_features: int = 8000) -> None:
        self.min_df = min_df
        self.max_features = max_features
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float32)

    def fit(self, texts: List[str]) -> "TfidfHybridVectorizer":
        n_docs = len(texts)
        df: Dict[str, int] = {}
        for txt in texts:
            seen = set(_extract_tokens(txt))
            for tok in seen:
                df[tok] = df.get(tok, 0) + 1

        # Keep ALL word unigrams (df>=1) and word bigrams (df>=2) first so rare
        # high-signal clinical/service terms are never crowded out by generic char n-grams!
        word_feats = [
            (tok, cnt)
            for tok, cnt in df.items()
            if (tok.startswith("w:") and cnt >= 1) or (tok.startswith("b:") and cnt >= 2)
        ]
        # Prefer informative domain char n-grams (not ultra-generic stems appearing everywhere)
        char_feats = [
            (tok, cnt)
            for tok, cnt in df.items()
            if tok.startswith("c") and cnt >= self.min_df and cnt <= int(0.25 * n_docs)
        ]
        word_feats.sort(key=lambda x: (-x[1], x[0]))
        # Score char n-grams by tf-idf informativeness: medium df with preference for 4-5 grams
        char_feats.sort(
            key=lambda x: (
                -(math.log((1.0 + n_docs) / (1.0 + x[1])) * min(x[1], 18) * (1.2 if x[0].startswith("c4:") or x[0].startswith("c5:") else 0.9)),
                x[0],
            )
        )

        remaining = max(0, self.max_features - len(word_feats))
        filtered = word_feats + char_feats[:remaining]
        if len(filtered) > self.max_features:
            filtered = filtered[: self.max_features]

        self.vocab = {tok: idx for idx, (tok, _) in enumerate(filtered)}
        idf = np.zeros(len(self.vocab), dtype=np.float32)
        for tok, idx in self.vocab.items():
            idf_val = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
            if tok.startswith("w:"):
                idf_val *= 1.65
            elif tok.startswith("b:"):
                idf_val *= 1.45
            else:
                idf_val *= 0.85
            idf[idx] = idf_val
        self.idf = idf
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        vocab = self.vocab
        for row_i, txt in enumerate(texts):
            counts: Dict[int, int] = {}
            for tok in _extract_tokens(txt):
                idx = vocab.get(tok)
                if idx is not None:
                    counts[idx] = counts.get(idx, 0) + 1
            if not counts:
                continue
            for idx, c in counts.items():
                # Sublinear TF: 1 + log(tf)
                mat[row_i, idx] = (1.0 + math.log(c)) * self.idf[idx]
            norm = float(np.linalg.norm(mat[row_i]))
            if norm > 1e-12:
                mat[row_i] /= norm
        return mat

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        self.fit(texts)
        return self.transform(texts)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class MultinomialNaiveBayesModel:
    """Smoothed TF-IDF Multinomial Naive Bayes with temperature-calibrated probabilities."""

    def __init__(self, alpha: float = 0.12, temperature: float = 1.6) -> None:
        self.alpha = alpha
        self.temperature = temperature
        self.classes: List[str] = []
        self.class_log_prior: np.ndarray = np.array([], dtype=np.float32)
        self.feature_log_prob: np.ndarray = np.array([], dtype=np.float32)

    def fit(self, X: np.ndarray, y_labels: List[str]) -> "MultinomialNaiveBayesModel":
        self.classes = sorted(set(y_labels))
        c_to_i = {c: i for i, c in enumerate(self.classes)}
        y = np.array([c_to_i[lbl] for lbl in y_labels], dtype=np.int32)
        n_classes = len(self.classes)
        n_features = X.shape[1]

        class_counts = np.zeros(n_classes, dtype=np.float64)
        feature_counts = np.zeros((n_classes, n_features), dtype=np.float64)
        for ci in range(n_classes):
            mask = y == ci
            class_counts[ci] = np.sum(mask)
            if class_counts[ci] > 0:
                feature_counts[ci] = np.sum(X[mask], axis=0)

        # Mildly dampened prior so minority classes (Emergency / Diagnostic) stay sensitive
        prior = (class_counts + 1.0) / (np.sum(class_counts) + n_classes)
        self.class_log_prior = (0.35 * np.log(prior)).astype(np.float32)

        smoothed = feature_counts + self.alpha
        totals = np.sum(smoothed, axis=1, keepdims=True)
        self.feature_log_prob = np.log(smoothed / totals).astype(np.float32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        jll = X @ self.feature_log_prob.T + self.class_log_prior
        return _softmax(jll / self.temperature)

    def predict(self, X: np.ndarray) -> List[str]:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return [self.classes[i] for i in idx]


class SoftmaxLogisticRegressionModel:
    """
    L2-Regularized Multinomial Logistic Regression trained with Adam optimizer,
    class-balanced loss weighting, and optional validation early stopping.
    """

    def __init__(
        self,
        l2_reg: float = 2e-4,
        lr: float = 0.15,
        epochs: int = 180,
        patience: int = 25,
    ) -> None:
        self.l2_reg = l2_reg
        self.lr = lr
        self.epochs = epochs
        self.patience = patience
        self.classes: List[str] = []
        self.W: np.ndarray = np.array([], dtype=np.float32)
        self.b: np.ndarray = np.array([], dtype=np.float32)

    def fit(
        self,
        X: np.ndarray,
        y_labels: List[str],
        X_val: Optional[np.ndarray] = None,
        y_val_labels: Optional[List[str]] = None,
    ) -> "SoftmaxLogisticRegressionModel":
        self.classes = sorted(set(y_labels))
        c_to_i = {c: i for i, c in enumerate(self.classes)}
        y = np.array([c_to_i[lbl] for lbl in y_labels], dtype=np.int32)
        n_samples, n_features = X.shape
        n_classes = len(self.classes)

        X32 = X.astype(np.float32, copy=False)
        X_val32 = X_val.astype(np.float32, copy=False) if X_val is not None else None

        # Class weights (sqrt inverse frequency to balance recall & precision)
        counts = np.bincount(y, minlength=n_classes).astype(np.float32)
        raw_cw = n_samples / (n_classes * np.maximum(counts, np.float32(1.0)))
        class_w = np.sqrt(raw_cw)
        sample_w = class_w[y]
        sample_w /= np.sum(sample_w)

        Y_onehot = np.zeros((n_samples, n_classes), dtype=np.float32)
        Y_onehot[np.arange(n_samples), y] = 1.0

        W = np.zeros((n_features, n_classes), dtype=np.float32)
        b = np.zeros(n_classes, dtype=np.float32)

        # Adam state (float32 for fast BLAS SGEMM)
        mW = np.zeros_like(W)
        vW = np.zeros_like(W)
        mb = np.zeros_like(b)
        vb = np.zeros_like(b)
        beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)

        best_val_loss = float("inf")
        best_W = W.copy()
        best_b = b.copy()
        no_improve = 0

        y_val_idx = None
        if X_val32 is not None and y_val_labels is not None:
            y_val_idx = np.array([c_to_i.get(lbl, 0) for lbl in y_val_labels], dtype=np.int32)

        for epoch in range(1, self.epochs + 1):
            logits = X32 @ W + b
            probs = _softmax(logits)
            diff = (probs - Y_onehot) * sample_w[:, None]

            grad_W = X32.T @ diff + np.float32(self.l2_reg) * W
            grad_b = np.sum(diff, axis=0)

            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * (grad_W * grad_W)
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * (grad_b * grad_b)

            mW_hat = mW / np.float32(1.0 - 0.9**epoch)
            vW_hat = vW / np.float32(1.0 - 0.999**epoch)
            mb_hat = mb / np.float32(1.0 - 0.9**epoch)
            vb_hat = vb / np.float32(1.0 - 0.999**epoch)

            step_lr = np.float32(
                max(self.lr * (0.5 * (1.0 + math.cos(math.pi * epoch / self.epochs))), self.lr * 0.08)
            )

            W -= step_lr * mW_hat / (np.sqrt(vW_hat) + eps)
            b -= step_lr * mb_hat / (np.sqrt(vb_hat) + eps)

            if X_val32 is not None and y_val_idx is not None and epoch % 5 == 0:
                val_probs = _softmax(X_val32 @ W + b)
                val_loss = -float(
                    np.mean(np.log(np.clip(val_probs[np.arange(len(y_val_idx)), y_val_idx], 1e-9, 1.0)))
                )
                if val_loss < best_val_loss - 1e-4:
                    best_val_loss = val_loss
                    best_W = W.copy()
                    best_b = b.copy()
                    no_improve = 0
                else:
                    no_improve += 5
                    if no_improve >= self.patience:
                        break

        if X_val32 is not None and y_val_idx is not None:
            W, b = best_W, best_b

        self.W = W
        self.b = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(X @ self.W + self.b)

    def predict(self, X: np.ndarray) -> List[str]:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return [self.classes[i] for i in idx]


class HybridEnsembleClassifier:
    """Probability-weighted ensemble of Logistic Regression + Multinomial Naive Bayes."""

    def __init__(self, lr_weight: float = 0.72) -> None:
        self.lr_weight = lr_weight
        self.nb_weight = 1.0 - lr_weight
        self.lr_model = SoftmaxLogisticRegressionModel()
        self.nb_model = MultinomialNaiveBayesModel()
        self.classes: List[str] = []

    def fit(
        self,
        X: np.ndarray,
        y_labels: List[str],
        X_val: Optional[np.ndarray] = None,
        y_val_labels: Optional[List[str]] = None,
    ) -> "HybridEnsembleClassifier":
        self.lr_model.fit(X, y_labels, X_val=X_val, y_val_labels=y_val_labels)
        self.nb_model.fit(X, y_labels)
        self.classes = list(self.lr_model.classes)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_lr = self.lr_model.predict_proba(X)
        p_nb = self.nb_model.predict_proba(X)
        return self.lr_weight * p_lr + self.nb_weight * p_nb

    def predict(self, X: np.ndarray) -> List[str]:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return [self.classes[i] for i in idx]


class StructuredEntityExtractor:
    """
    Extracts structured administrative context (age, day, language, hour,
    wheelchair, referral, walk-in, insurance, doctor, facility) from free text.
    """

    DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    LANGUAGES = ["Urdu", "Arabic", "Punjabi", "Pashto", "Sindhi"]

    INSURANCE_PATTERNS: List[Tuple[str, str]] = [
        (r"\bstate\s*life\b", "State Life Health Insurance"),
        (r"\befu\b", "EFU Health Care"),
        (r"\bjubilee\b", "Jubilee Life Health Panel"),
        (r"\bsehat(\s+sahulat)?(\s+card)?\b", "Sehat Sahulat Program Card"),
    ]

    SPECIALIST_PATTERNS: List[Tuple[str, str]] = [
        (r"\b(dr\.?\s*)?(tariq\s+)?farooq\b", "SPEC_DR_FAROOQ"),
        (r"\b(dr\.?\s*)?sana(\s+qureshi)?\b", "SPEC_DR_SANA"),
        (r"\b(dr\.?\s*)?amna(\s+malik)?\b", "SPEC_DR_AMNA"),
        (r"\b(dr\.?\s*)?bilal(\s+siddiqui)?\b", "SPEC_DR_BILAL"),
        (r"\b(dr\.?\s*)?kamran(\s+haider)?\b", "SPEC_DR_KAMRAN"),
        (r"\b(dr\.?\s*)?hina(\s+nawaz)?\b", "SPEC_DR_HINA"),
        (r"\b(dr\.?\s*)?zafar(\s+iqbal)?\b", "SPEC_DR_ZAFAR"),
        (r"\b(dr\.?\s*)?nadia(\s+rehman)?\b", "SPEC_DR_NADIA"),
        (r"\b(dr\.?\s*)?omar(\s+rasheed)?\b", "SPEC_DR_OMAR"),
        (r"\b(dr\.?\s*)?mehwish(\s+tariq)?\b", "SPEC_DR_MEHWISH"),
        (r"\b(dr\.?\s*)?salman(\s+ashraf)?\b", "SPEC_DR_SALMAN"),
        (r"\b(dr\.?\s*)?faisal(\s+mehmood)?\b", "SPEC_DR_FAISAL"),
        (r"\b(dr\.?\s*)?imran(\s+javed)?\b", "SPEC_DR_IMRAN"),
        (r"\b(dr\.?\s*)?ayesha(\s+khan)?\b", "SPEC_DR_AYESHA"),
        (r"\b(dr\.?\s*)?saad(ullah)?(\s+baig)?\b", "SPEC_DR_SAAD"),
        (r"\b(dr\.?\s*)?rabia(\s+shah)?\b", "SPEC_DR_RABIA"),
    ]

    FACILITY_PATTERNS: List[Tuple[str, str]] = [
        (r"\bnicu\b|\bneonatal\s+intensive\b", "FAC_NICU"),
        (r"\bicu\b|\bintensive\s+care\b", "FAC_ICU"),
        (r"\bpharmacy\b|\bchemist\b|\bmedicine\s+store\b", "FAC_PHARMACY_247"),
        (r"\bblood\s+bank\b|\bdonate\s+blood\b|\bblood\s+donor\b", "FAC_BLOOD_BANK"),
        (r"\boperating\s+theater\b|\bsurgery\s+theater\b|\boperation\s+theatre\b", "FAC_OPERATING_THEATER"),
        (r"\bcentral\s+lab\b|\blaboratory\b|\bpathology\s+lab\b", "FAC_CENTRAL_LAB"),
        (r"\bimaging\s+suite\b|\bscan\s+center\b", "FAC_IMAGING_SUITE"),
        (r"\brehab(\s+center)?\b|\brehabilitation\s+center\b", "FAC_REHAB_CENTER"),
    ]

    def extract(self, query_text: str) -> Dict[str, Any]:
        if not query_text:
            return {}
        q = query_text.lower()
        extracted: Dict[str, Any] = {}

        # Age extraction: "72 year old", "5-year-old", "age 68", "aged 70", "6 yrs old"
        age_patterns = [
            r"\b(?:age|aged)\s*[:=]?\s*(\d{1,3})\b",
            r"\b(\d{1,3})[\s\-]*(?:year|yr)s?[\s\-]*old\b",
            r"\b(\d{1,3})\s*(?:yo|y/o)\b",
        ]
        for pat in age_patterns:
            m = re.search(pat, q)
            if m:
                age_val = int(m.group(1))
                if 0 <= age_val <= 115:
                    extracted["visitor_age"] = age_val
                    break

        # Preferred day
        for day in self.DAYS:
            if re.search(rf"\b{day.lower()}\b", q):
                extracted["preferred_day"] = day
                break

        # Preferred language
        for lang in self.LANGUAGES:
            if re.search(rf"\b{lang.lower()}\b", q):
                extracted["preferred_language"] = lang
                break

        # Visit hour extraction: "at 21:00", "at 9 pm", "at 10 am", "late night", "after hours"
        m24 = re.search(r"\b(?:at\s+)?([01]?\d|2[0-3]):[0-5]\d\b", q)
        m12 = re.search(r"\b(?:at\s+)?(1[0-2]|0?[1-9])\s*(am|pm)\b", q)
        if m24:
            extracted["visit_hour"] = int(m24.group(1))
        elif m12:
            h = int(m12.group(1))
            ampm = m12.group(2)
            if ampm == "pm" and h != 12:
                h += 12
            elif ampm == "am" and h == 12:
                h = 0
            extracted["visit_hour"] = h
        elif re.search(r"\b(late\s+night|midnight|after\s+hours|at\s+night|tonight)\b", q):
            extracted["visit_hour"] = 21

        # Wheelchair / mobility accessibility
        if re.search(r"\b(wheelchair|step[\-\s]?free|mobility\s+aid|cannot\s+climb\s+stairs|need\s+elevator|ramp\s+access)\b", q):
            extracted["wheelchair_needed"] = True

        # Walk-in request
        if re.search(r"\b(walk[\-\s]?in|without\s+(an\s+)?appointment|same[\-\s]?day\s+token)\b", q):
            extracted["walk_in"] = True

        # Referral status
        if re.search(r"\b(no\s+referral|without\s+(a\s+)?referral|don't\s+have\s+(a\s+)?referral)\b", q):
            extracted["has_referral"] = False
        elif re.search(r"\b(have\s+(a\s+)?referral|with\s+(my\s+|a\s+)?referral|referral\s+slip|doctor'?s\s+slip|requisition\s+slip)\b", q):
            extracted["has_referral"] = True

        # Follow-up consultation sequencing
        if re.search(r"\b(before\s+(my\s+)?specialist|follow[\-\s]?up\s+consultation|then\s+see\s+(the\s+)?doctor|before\s+clinic\s+visit)\b", q):
            extracted["needs_followup_consultation"] = True

        # Inpatient / critical care visiting
        if re.search(r"\b(visiting\s+(my|an|a)?\s*(inpatient|patient|father|mother|relative|brother|sister|friend)|visiting\s+hours|visitor\s+pass)\b", q):
            extracted["visiting_inpatient"] = True

        # Insurance provider
        for pat, ins_name in self.INSURANCE_PATTERNS:
            if re.search(pat, q):
                extracted["insurance_provider"] = ins_name
                break

        # Preferred specialist
        for pat, sp_id in self.SPECIALIST_PATTERNS:
            if re.search(pat, q):
                extracted["preferred_specialist"] = sp_id
                break

        # Target facility
        for pat, fid in self.FACILITY_PATTERNS:
            if re.search(pat, q):
                extracted["target_facility"] = fid
                break

        return extracted


class HospitalMLRouter:
    """
    Production Neuro-Symbolic ML Router loading saved weights trained by
    `src/train_model.py`. Provides calibrated predictions for Intent,
    Department, Service, and NLU-extracted administrative entities.
    """

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.vectorizer = TfidfHybridVectorizer()
        self.intent_clf = HybridEnsembleClassifier()
        self.dept_clf = HybridEnsembleClassifier()
        self.svc_clf = HybridEnsembleClassifier()
        self.entity_extractor = StructuredEntityExtractor()
        self.metadata: Dict[str, Any] = {}
        self.is_loaded: bool = False
        self.load()

    def load(self) -> bool:
        weights_path = self.model_dir / "hospital_nlp_router.npz"
        meta_path = self.model_dir / "hospital_nlp_router_meta.json"
        if not weights_path.exists() or not meta_path.exists():
            self.is_loaded = False
            return False

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arrays = np.load(weights_path)

        self.vectorizer.vocab = meta["vocab"]
        self.vectorizer.idf = arrays["idf"]

        def _restore_ensemble(prefix: str, classes: List[str], lr_w: float) -> HybridEnsembleClassifier:
            ens = HybridEnsembleClassifier(lr_weight=lr_w)
            ens.classes = classes
            ens.lr_model.classes = classes
            ens.lr_model.W = arrays[f"{prefix}_lr_W"]
            ens.lr_model.b = arrays[f"{prefix}_lr_b"]
            ens.nb_model.classes = classes
            ens.nb_model.class_log_prior = arrays[f"{prefix}_nb_prior"]
            ens.nb_model.feature_log_prob = arrays[f"{prefix}_nb_feat"]
            ens.nb_model.temperature = float(meta.get("nb_temperature", 2.0))
            return ens

        self.intent_clf = _restore_ensemble("intent", meta["intent_classes"], meta["ensemble_weights"]["intent"])
        self.dept_clf = _restore_ensemble("dept", meta["dept_classes"], meta["ensemble_weights"]["dept"])
        self.svc_clf = _restore_ensemble("svc", meta["svc_classes"], meta["ensemble_weights"]["svc"])
        self.metadata = meta.get("training_summary", {})
        self.is_loaded = True
        return True

    def predict(self, query_text: str) -> Dict[str, Any]:
        """Run full multi-task ML inference + structured NLU extraction."""
        extracted = self.entity_extractor.extract(query_text)
        if not self.is_loaded or not query_text or not query_text.strip():
            return {
                "model_active": self.is_loaded,
                "intent": "ROUTINE_ROUTING",
                "intent_confidence": 0.0,
                "intent_probabilities": {},
                "predicted_department": None,
                "department_confidence": 0.0,
                "top_departments": [],
                "predicted_service": None,
                "service_confidence": 0.0,
                "extracted_entities": extracted,
            }

        X = self.vectorizer.transform([query_text])
        has_signal = float(np.sum(np.abs(X))) > 1e-6
        if not has_signal:
            return {
                "model_active": True,
                "intent": "ROUTINE_ROUTING",
                "intent_confidence": 0.0,
                "intent_probabilities": {},
                "predicted_department": None,
                "department_confidence": 0.0,
                "top_departments": [],
                "predicted_service": None,
                "service_confidence": 0.0,
                "extracted_entities": extracted,
            }

        # Task 1: Intent / Safety classification
        i_probs = self.intent_clf.predict_proba(X)[0]
        i_idx = int(np.argmax(i_probs))
        pred_intent = self.intent_clf.classes[i_idx]
        intent_conf = float(i_probs[i_idx])
        intent_prob_map = {
            c: round(float(p), 4) for c, p in zip(self.intent_clf.classes, i_probs)
        }

        # Task 2: Department classification (top-3 ranked)
        d_probs = self.dept_clf.predict_proba(X)[0]
        top_d_idx = np.argsort(d_probs)[::-1][:3]
        top_depts = [
            {
                "department_id": self.dept_clf.classes[int(idx)],
                "confidence": round(float(d_probs[int(idx)]), 4),
            }
            for idx in top_d_idx
        ]
        pred_dept = top_depts[0]["department_id"] if top_depts[0]["confidence"] >= 0.22 else None
        dept_conf = top_depts[0]["confidence"]

        # Task 3: Service classification
        s_probs = self.svc_clf.predict_proba(X)[0]
        s_idx = int(np.argmax(s_probs))
        raw_svc = self.svc_clf.classes[s_idx]
        svc_conf = float(s_probs[s_idx])
        pred_svc = raw_svc if (raw_svc != "NONE" and svc_conf >= 0.35) else None

        return {
            "model_active": True,
            "intent": pred_intent,
            "intent_confidence": round(intent_conf, 4),
            "intent_probabilities": intent_prob_map,
            "predicted_department": pred_dept,
            "department_confidence": round(dept_conf, 4),
            "top_departments": top_depts,
            "predicted_service": pred_svc,
            "service_confidence": round(svc_conf, 4),
            "extracted_entities": extracted,
        }
