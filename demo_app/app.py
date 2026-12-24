"""
LaQris (Feedback) — Demo Prediksi Multinomial Naive Bayes (BoW vs TF-IDF)
Server lokal mandiri berbasis Python stdlib + Scikit-learn (tanpa IndoBERT).
Membaca dataset secara otomatis dari folder induk:
  - Hanya Tubes/: qris_train_80pct.csv & qris_test_short_20pct.csv
  - Repo GitHub : dataset/data_latih_80persen.csv & dataset/data_uji_komentar_pendek_20persen.csv
"""

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json
import os
import random
import re
import threading
import webbrowser
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

def _resolve_csv(*candidates):
    for rel in candidates:
        full = os.path.join(PARENT_DIR, rel)
        if os.path.exists(full):
            return full
    raise FileNotFoundError(f"File dataset tidak ditemukan. Dicari: {candidates}")


TRAIN_CSV = _resolve_csv("qris_train_80pct.csv", os.path.join("dataset", "data_latih_80persen.csv"))
TEST_CSV = _resolve_csv("qris_test_short_20pct.csv", os.path.join("dataset", "data_uji_komentar_pendek_20persen.csv"))
INDEX_HTML = os.path.join(BASE_DIR, "index.html")

LABELS_ORDER = ["POSITIVE", "NEUTRAL", "NEGATIVE"]
RANDOM_STATE = 42

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "pada", "untuk", "dengan",
    "adalah", "atau", "juga", "sudah", "saya", "aku", "kami", "kita", "anda",
    "dia", "mereka", "nya", "dalam", "oleh", "karena", "saat", "ketika", "sebagai",
    "agar", "supaya", "jika", "bila", "kalau", "tapi", "tetapi", "namun", "serta",
    "pun", "lagi", "masih", "telah", "akan", "bisa", "dapat", "harus", "ada",
    "hal", "tersebut", "saja", "kok", "sih", "deh", "dong", "nih", "tuh", "ya",
    "yg", "dgn", "utk", "pd", "dr", "sebuah", "suatu", "para",
}


def preprocess_steps(text: str) -> dict:
    raw = str(text)
    lowered = raw.lower()
    cleaned = re.sub(r"[^a-z\s]", " ", lowered)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    tokens = cleaned.split()
    filtered = [t for t in tokens if t not in STOPWORDS_ID and len(t) > 1]
    return {
        "raw": raw,
        "case_folding": lowered,
        "cleaning": cleaned,
        "tokens": tokens,
        "filtered_tokens": filtered,
        "final_text": " ".join(filtered),
    }


def load_and_train():
    print(f"[LaQris Demo] Memuat dataset: {os.path.relpath(TRAIN_CSV, PARENT_DIR)} & {os.path.relpath(TEST_CSV, PARENT_DIR)} ...")
    df_train = pd.read_csv(TRAIN_CSV).dropna(subset=["text", "sentiment"]).reset_index(drop=True)
    df_test = pd.read_csv(TEST_CSV).dropna(subset=["text", "sentiment"]).reset_index(drop=True)

    df_train["clean_text"] = df_train["text"].apply(lambda s: preprocess_steps(s)["final_text"])
    df_test["clean_text"] = df_test["text"].apply(lambda s: preprocess_steps(s)["final_text"])

    X_train, y_train = df_train["clean_text"], df_train["sentiment"]
    X_test, y_test = df_test["clean_text"], df_test["sentiment"]

    # BoW + Multinomial NB (alpha=1.0)
    bow_vec = CountVectorizer()
    X_tr_bow = bow_vec.fit_transform(X_train)
    X_te_bow = bow_vec.transform(X_test)
    nb_bow = MultinomialNB(alpha=1.0).fit(X_tr_bow, y_train)
    pred_bow = nb_bow.predict(X_te_bow)

    # TF-IDF + Multinomial NB (alpha=1.0)
    tfidf_vec = TfidfVectorizer()
    X_tr_tf = tfidf_vec.fit_transform(X_train)
    X_te_tf = tfidf_vec.transform(X_test)
    nb_tfidf = MultinomialNB(alpha=1.0).fit(X_tr_tf, y_train)
    pred_tf = nb_tfidf.predict(X_te_tf)

    # 5-Fold Stratified CV on train
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_bow = float(cross_val_score(Pipeline([("v", CountVectorizer()), ("c", MultinomialNB(alpha=1.0))]), X_train, y_train, cv=skf, scoring="f1_macro").mean())
    cv_tf = float(cross_val_score(Pipeline([("v", TfidfVectorizer()), ("c", MultinomialNB(alpha=1.0))]), X_train, y_train, cv=skf, scoring="f1_macro").mean())

    def eval_block(y_true, y_pred, cv_score):
        cm = confusion_matrix(y_true, y_pred, labels=LABELS_ORDER)
        per_class = []
        total = int(cm.sum())
        for i, cls in enumerate(LABELS_ORDER):
            tp = int(cm[i, i])
            fn = int(cm[i, :].sum() - tp)
            fp = int(cm[:, i].sum() - tp)
            tn = int(total - (tp + fp + fn))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            per_class.append({
                "label": cls, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            })
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_precision": round(float(precision_score(y_true, y_pred, average="macro")), 4),
            "macro_recall": round(float(recall_score(y_true, y_pred, average="macro")), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "cv_f1": round(cv_score, 4),
            "correct": int((y_true.values == y_pred).sum()),
            "wrong": int((y_true.values != y_pred).sum()),
            "total": total,
            "labels": LABELS_ORDER,
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
        }

    metrics = {
        "train_count": int(len(df_train)),
        "test_count": int(len(df_test)),
        "vocab_size": int(len(bow_vec.vocabulary_)),
        "priors": {str(c): round(float(np.exp(lp)), 4) for c, lp in zip(nb_bow.classes_, nb_bow.class_log_prior_)},
        "bow": eval_block(y_test, pred_bow, cv_bow),
        "tfidf": eval_block(y_test, pred_tf, cv_tf),
    }

    print(
        f"[LaQris Demo] Siap! Vocab={metrics['vocab_size']} | "
        f"BoW={metrics['bow']['accuracy']*100:.2f}% | "
        f"TF-IDF={metrics['tfidf']['accuracy']*100:.2f}%"
    )
    return {
        "df_test": df_test,
        "bow_vec": bow_vec,
        "nb_bow": nb_bow,
        "tfidf_vec": tfidf_vec,
        "nb_tfidf": nb_tfidf,
        "pred_bow": pred_bow,
        "pred_tf": pred_tf,
        "metrics": metrics,
    }


STATE = load_and_train()
LOCK = threading.Lock()


def initial_merchants():
    return {
        "warung_kopi": {
            "id": "warung_kopi",
            "name": "Warung Kopi Nusantara",
            "nmid": "ID1024300881234",
            "city": "Bandung",
            "feedbacks": [
                {"text": "Pembayaran QRIS cepat dan nama toko sesuai.", "sentiment": "POSITIVE", "model": "tfidf", "confidence": 91.2},
                {"text": "Struk digital langsung masuk, aman tanpa biaya tambahan.", "sentiment": "POSITIVE", "model": "tfidf", "confidence": 96.8},
                {"text": "Kasir ramah, proses scan QRIS lancar.", "sentiment": "POSITIVE", "model": "tfidf", "confidence": 94.5},
                {"text": "Tadi agak buru-buru jadi lupa cek detail struknya.", "sentiment": "NEUTRAL", "model": "tfidf", "confidence": 99.1},
            ],
        },
        "toko_x": {
            "id": "toko_x",
            "name": "Toko Elektronik X",
            "nmid": "ID1024999004321",
            "city": "Jakarta",
            "feedbacks": [
                {"text": "Stiker QRIS terkelupas dan seperti ditimpa stiker baru!", "sentiment": "NEGATIVE", "model": "tfidf", "confidence": 99.9},
                {"text": "Nama rekening yang muncul rekening pribadi bukan nama toko.", "sentiment": "NEGATIVE", "model": "tfidf", "confidence": 99.8},
                {"text": "Pembeli dikenakan biaya tambahan saat bayar pakai QRIS.", "sentiment": "NEGATIVE", "model": "tfidf", "confidence": 99.5},
                {"text": "Agak bingung dengan status pembayarannya tadi.", "sentiment": "NEUTRAL", "model": "tfidf", "confidence": 98.7},
            ],
        },
        "mie_aceh": {
            "id": "mie_aceh",
            "name": "Kedai Mie Aceh Makassar",
            "nmid": "ID1024555123456",
            "city": "Bandung",
            "feedbacks": [
                {"text": "Scan QRIS lancar, suara soundbox langsung bunyi.", "sentiment": "POSITIVE", "model": "tfidf", "confidence": 95.3},
                {"text": "Tadi agak bingung sama tampilan konfirmasi setelah bayar.", "sentiment": "NEUTRAL", "model": "tfidf", "confidence": 98.9},
            ],
        },
    }


MERCHANTS = initial_merchants()


def compute_merchant_summary(m: dict) -> dict:
    fbs = m["feedbacks"]
    total = len(fbs)
    pos = sum(1 for f in fbs if f["sentiment"] == "POSITIVE")
    neu = sum(1 for f in fbs if f["sentiment"] == "NEUTRAL")
    neg = sum(1 for f in fbs if f["sentiment"] == "NEGATIVE")
    index_score = round(((pos + 0.5 * neu) / total * 100.0), 1) if total > 0 else 50.0
    if index_score >= 75:
        status = "TERPERCAYA (AMAN)"
        level = "safe"
    elif index_score >= 45:
        status = "PERLU PENINJAUAN"
        level = "warn"
    else:
        status = "BERISIKO TINGGI (WASPADA)"
        level = "danger"
    return {
        "id": m["id"],
        "name": m["name"],
        "nmid": m["nmid"],
        "city": m["city"],
        "total": total,
        "positive": pos,
        "neutral": neu,
        "negative": neg,
        "index_score": index_score,
        "status": status,
        "level": level,
        "feedbacks": list(reversed(fbs[-12:])),
    }


def predict_with_model(clean_text: str, vec, clf) -> dict:
    mat = vec.transform([clean_text])
    classes = [str(c) for c in clf.classes_]
    probs = clf.predict_proba(mat)[0]
    joint = clf._joint_log_likelihood(mat)[0]
    log_priors = clf.class_log_prior_
    log_liks = joint - log_priors

    pred_idx = int(np.argmax(probs))
    pred_label = classes[pred_idx]

    # Top matched tokens & dominant class evidence
    vocab_inv = {idx: tok for tok, idx in vec.vocabulary_.items()}
    nz_indices = mat.nonzero()[1]
    token_evidence = []
    for idx in nz_indices:
        tok = vocab_inv[idx]
        scores_per_cls = {classes[ci]: float(clf.feature_log_prob_[ci, idx]) for ci in range(len(classes))}
        best_cls = max(scores_per_cls, key=scores_per_cls.get)
        other_vals = [v for k, v in scores_per_cls.items() if k != best_cls]
        margin = scores_per_cls[best_cls] - max(other_vals)
        token_evidence.append({
            "token": tok,
            "dominant_class": best_cls,
            "margin": round(margin, 3),
            "log_prob": {k: round(v, 3) for k, v in scores_per_cls.items()},
        })
    token_evidence.sort(key=lambda x: x["margin"], reverse=True)

    return {
        "prediction": pred_label,
        "confidence": round(float(probs[pred_idx]) * 100, 2),
        "probabilities": {classes[i]: round(float(probs[i]) * 100, 2) for i in range(len(classes))},
        "trace": [
            {
                "class": classes[i],
                "log_likelihood": round(float(log_liks[i]), 4),
                "log_prior": round(float(log_priors[i]), 4),
                "joint_log": round(float(joint[i]), 4),
                "posterior_pct": round(float(probs[i]) * 100, 2),
            }
            for i in range(len(classes))
        ],
        "matched_tokens": len(nz_indices),
        "top_tokens": token_evidence[:8],
    }


class LaQrisHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[HTTP] {args[0]}")

    def _send_json(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, path):
        with open(path, "rb") as f:
            raw = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            return self._send_html(INDEX_HTML)
        if parsed.path == "/api/metrics":
            return self._send_json(STATE["metrics"])
        if parsed.path == "/api/merchants":
            with LOCK:
                return self._send_json([compute_merchant_summary(m) for m in MERCHANTS.values()])
        if parsed.path == "/api/sample":
            df_t = STATE["df_test"]
            idx = random.randrange(len(df_t))
            row = df_t.iloc[idx]
            return self._send_json({
                "id": str(row["id"]),
                "text": str(row["text"]),
                "actual": str(row["sentiment"]),
                "bow_pred": str(STATE["pred_bow"][idx]),
                "tfidf_pred": str(STATE["pred_tf"][idx]),
            })
        self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            payload = json.loads(body)
        except Exception:
            return self._send_json({"error": "JSON tidak valid"}, 400)

        if parsed.path == "/api/merchants/reset":
            with LOCK:
                MERCHANTS.clear()
                MERCHANTS.update(initial_merchants())
                return self._send_json([compute_merchant_summary(m) for m in MERCHANTS.values()])

        if parsed.path == "/api/predict":
            raw_text = str(payload.get("text", "")).strip()
            active_model = str(payload.get("model", "tfidf")).lower()
            merchant_id = str(payload.get("merchant_id", "warung_kopi"))
            record_to_merchant = bool(payload.get("record", True))

            if not raw_text:
                return self._send_json({"error": "Teks feedback tidak boleh kosong."}, 400)

            steps = preprocess_steps(raw_text)
            res_bow = predict_with_model(steps["final_text"], STATE["bow_vec"], STATE["nb_bow"])
            res_tf = predict_with_model(steps["final_text"], STATE["tfidf_vec"], STATE["nb_tfidf"])
            active_res = res_tf if active_model == "tfidf" else res_bow

            prev_summary = None
            new_summary = None
            with LOCK:
                if merchant_id in MERCHANTS:
                    m = MERCHANTS[merchant_id]
                    prev_summary = compute_merchant_summary(m)
                    if record_to_merchant:
                        m["feedbacks"].append({
                            "text": raw_text,
                            "sentiment": active_res["prediction"],
                            "model": active_model,
                            "confidence": active_res["confidence"],
                        })
                    new_summary = compute_merchant_summary(m)

            return self._send_json({
                "steps": steps,
                "active_model": active_model,
                "active": active_res,
                "bow": res_bow,
                "tfidf": res_tf,
                "merchant_before": prev_summary,
                "merchant_after": new_summary,
            })

        self._send_json({"error": "Not found"}, 404)


def main():
    host = "127.0.0.1"
    server = None
    port = None
    for candidate in (5055, 5056, 8765, 8888, 0):
        try:
            server = ThreadingHTTPServer((host, candidate), LaQrisHandler)
            port = server.server_address[1]
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError("Tidak ada port lokal yang tersedia untuk menjalankan demo.")
    url = f"http://{host}:{port}"
    print(f"\n==============================================")
    print(f"  LaQris Feedback Demo (Multinomial NB) Aktif")
    print(f"  Buka di browser : {url}")
    print(f"  Tekan Ctrl+C untuk menghentikan server")
    print(f"==============================================\n")
    if os.environ.get("LAQRIS_NO_BROWSER") != "1":
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LaQris Demo] Server dihentikan.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
