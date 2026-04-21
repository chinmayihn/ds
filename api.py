"""
SentinelEngine — Phase 5
api.py — FastAPI Backend

HOW TO RUN:
1. Make sure sentinel_model.pkl and clean_dataset.csv
   are in the same folder as this file
2. Install: pip install fastapi uvicorn python-multipart vaderSentiment lightgbm scikit-learn pandas scipy
3. Run: python api.py
4. Open browser at: http://localhost:8000
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

warnings.filterwarnings("ignore")

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ── Config ───────────────────────────────────────────────────

MODEL_PATH   = "sentinel_model.pkl"
DATASET_PATH = "clean_dataset.csv"

FAKE_THRESHOLD       = 0.50
SUSPICIOUS_THRESHOLD = 0.35
MISMATCH_THRESHOLD   = 2.0
MIN_WORD_COUNT       = 10
GENERIC_PHRASE_LIMIT = 1

GENERIC_PHRASES = [
    "highly recommend", "exceeded my expectations", "truly exceptional",
    "outstanding service", "five stars", "5 stars", "would definitely",
    "amazing experience", "absolutely wonderful", "best in the city",
    "world class", "top notch", "second to none", "without a doubt",
]
PRONOUNS = {"i", "me", "my", "we", "us", "our", "myself"}

HIGH_INTEGRITY = 80
LOW_INTEGRITY  = 50

# ── Global state ─────────────────────────────────────────────

vader  = SentimentIntensityAnalyzer()
bundle = {}

# ── Startup ──────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global bundle
    print("Loading SentinelEngine model...")

    if not Path(MODEL_PATH).exists():
        print(f"ERROR: {MODEL_PATH} not found. Run Phase 3 first.")
        sys.exit(1)
    if not Path(DATASET_PATH).exists():
        print(f"ERROR: {DATASET_PATH} not found.")
        sys.exit(1)

    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    df = pd.read_csv(DATASET_PATH)
    df["review_date"] = pd.to_datetime(df["review_date"], dayfirst=True, errors="coerce")

    bundle["df"] = df
    bundle["biz_stats"] = (
        df.groupby("business_name")
        .agg(biz_total_reviews=("review_text","count"),
             biz_avg_rating=("rating","mean"),
             biz_fake_rate=("label_int","mean"))
        .reset_index()
    )
    bundle["type_stats"] = (
        df.groupby("business_type")
        .agg(type_fake_rate=("label_int","mean"))
        .reset_index()
    )
    bundle["reviewer_stats"] = (
        df.groupby("reviewer_id")
        .agg(reviewer_total_reviews=("review_text","count"),
             reviewer_avg_rating=("rating","mean"),
             reviewer_unique_businesses=("business_name","nunique"),
             reviewer_fake_rate=("label_int","mean"))
        .reset_index()
    )
    bundle["businesses"] = sorted(df["business_name"].unique().tolist())
    bundle["business_types"] = sorted(df["business_type"].unique().tolist())

    print(f"Model loaded. {len(df)} reviews, {df['business_name'].nunique()} businesses.")
    yield
    print("Shutting down.")

app = FastAPI(title="SentinelEngine API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ── Request/response models ───────────────────────────────────

class ReviewRequest(BaseModel):
    text: str
    rating: float
    business_name: str
    business_type: str
    reviewer_id: Optional[str] = "UNKNOWN"
    review_date: Optional[str] = None

class BusinessRequest(BaseModel):
    business_name: str

# ── Feature extraction ────────────────────────────────────────

def extract_features(text, rating, business_name, business_type,
                     reviewer_id, review_date):
    word_vec = bundle["word_vectorizer"]
    char_vec = bundle["char_vectorizer"]

    X_word  = word_vec.transform([text])
    X_char  = char_vec.transform([text])
    X_tfidf = sp.hstack([X_word, X_char])

    words        = text.split()
    word_count   = len(words)
    char_count   = len(text)
    avg_word_len = np.mean([len(w) for w in words]) if words else 0
    lex_div      = len(set(text.lower().split())) / word_count if word_count > 0 else 0
    punct_ratio  = sum(1 for c in text if c in "!?,;.") / word_count if word_count > 0 else 0
    pronoun_cnt  = sum(1 for w in text.lower().split() if w in PRONOUNS)
    has_pronouns = int(pronoun_cnt > 0)
    upper_ratio  = sum(1 for c in text if c.isupper()) / char_count if char_count > 0 else 0
    generic_cnt  = sum(1 for p in GENERIC_PHRASES if p in text.lower())
    has_generic  = int(generic_cnt >= GENERIC_PHRASE_LIMIT)

    vs = vader.polarity_scores(text)
    vader_compound = vs["compound"]
    vader_pos      = vs["pos"]
    vader_neg      = vs["neg"]
    sent_rating    = (vader_compound + 1) * 2 + 1
    mismatch       = abs(sent_rating - rating)
    high_mismatch  = int(mismatch > MISMATCH_THRESHOLD)

    text_feats = [
        char_count, word_count, avg_word_len, lex_div,
        punct_ratio, pronoun_cnt, has_pronouns, upper_ratio,
        generic_cnt, has_generic, vader_compound, vader_pos,
        vader_neg, sent_rating, mismatch, high_mismatch,
    ]

    rev_stats = bundle["reviewer_stats"]
    rev_row   = rev_stats[rev_stats["reviewer_id"] == reviewer_id]
    if not rev_row.empty:
        rev_total    = rev_row["reviewer_total_reviews"].values[0]
        rev_avg_rat  = rev_row["reviewer_avg_rating"].values[0]
        rev_unique   = rev_row["reviewer_unique_businesses"].values[0]
        rev_fake_rate = rev_row["reviewer_fake_rate"].values[0]
        rev_single   = int(rev_unique == 1)
    else:
        rev_total, rev_avg_rat, rev_unique = 1, rating, 1
        rev_fake_rate, rev_single = 0.5, 1

    biz_stats = bundle["biz_stats"]
    biz_row   = biz_stats[biz_stats["business_name"] == business_name]
    if not biz_row.empty:
        biz_total    = biz_row["biz_total_reviews"].values[0]
        biz_avg_rat  = biz_row["biz_avg_rating"].values[0]
        biz_fake_rate = biz_row["biz_fake_rate"].values[0]
    else:
        biz_total, biz_avg_rat, biz_fake_rate = 0, rating, 0.5

    type_stats = bundle["type_stats"]
    type_row   = type_stats[type_stats["business_type"] == business_type]
    type_fake_rate = type_row["type_fake_rate"].values[0] if not type_row.empty else 0.5

    df = bundle["df"]
    burst_count = 1
    if review_date:
        try:
            date_only = pd.to_datetime(review_date, dayfirst=True).date()
            df_b = df[df["business_name"] == business_name].copy()
            df_b["date_only"] = df_b["review_date"].dt.date
            burst_count = int((df_b["date_only"] == date_only).sum())
        except Exception:
            burst_count = 1

    is_burst = int(burst_count > 3)

    behavioral_feats = [
        rev_total, rev_avg_rat, rev_unique, rev_fake_rate, rev_single,
        biz_total, biz_avg_rat, biz_fake_rate, type_fake_rate,
        burst_count, is_burst,
    ]

    tabular = np.array(text_feats + behavioral_feats, dtype=float).reshape(1, -1)

    diagnostics = {
        "word_count": word_count,
        "mismatch": round(float(mismatch), 3),
        "high_mismatch": high_mismatch,
        "generic_count": generic_cnt,
        "pronoun_count": pronoun_cnt,
        "lexical_diversity": round(float(lex_div), 3),
        "vader_compound": round(float(vader_compound), 3),
        "burst_count": burst_count,
        "biz_fake_rate": round(float(biz_fake_rate), 3),
        "rev_fake_rate": round(float(rev_fake_rate), 3),
        "rev_single": rev_single,
    }

    return X_tfidf, tabular, diagnostics


def predict_proba(X_tfidf, tabular):
    lgbm    = bundle["lgbm"]
    lr_text = bundle["lr_text"]
    lr_full = bundle["lr_full"]
    meta    = bundle["meta"]

    lgbm_p    = float(lgbm.predict_proba(tabular)[0][1])
    lr_text_p = float(lr_text.predict_proba(X_tfidf)[0][1])
    X_full    = sp.hstack([X_tfidf, sp.csr_matrix(tabular)])
    lr_full_p = float(lr_full.predict_proba(X_full)[0][1])

    meta_input = np.array([[lgbm_p, lr_text_p, lr_full_p]])
    fake_prob  = float(meta.predict_proba(meta_input)[0][1])

    return fake_prob, lgbm_p, lr_text_p, lr_full_p


def build_result(text, rating, business_name, fake_prob,
                 lgbm_p, lr_text_p, lr_full_p, diagnostics):
    flags = []
    if fake_prob > 0.60:
        flags.append(f"ML confidence: {fake_prob*100:.1f}% fake")
    if diagnostics["high_mismatch"] or (diagnostics["mismatch"] > 1.5 and diagnostics["word_count"] >= 3):
        flags.append(f"Sentiment mismatch: text feels {diagnostics['vader_compound']:+.2f} but rated {rating}★")
    if diagnostics["generic_count"] >= GENERIC_PHRASE_LIMIT:
        flags.append(f"Generic AI phrasing ({diagnostics['generic_count']} phrases)")
    if diagnostics["word_count"] < MIN_WORD_COUNT:
        flags.append(f"Too short ({diagnostics['word_count']} words)")
    if diagnostics["pronoun_count"] == 0 and diagnostics["word_count"] > 20:
        flags.append("No personal pronouns — impersonal voice")
    if diagnostics["lexical_diversity"] < 0.50 and diagnostics["word_count"] > 20:
        flags.append(f"Low lexical diversity ({diagnostics['lexical_diversity']:.2f})")
    if diagnostics["burst_count"] > 3:
        flags.append(f"Burst: {diagnostics['burst_count']} reviews same day")
    if diagnostics["biz_fake_rate"] > 0.70:
        flags.append(f"High-risk business ({diagnostics['biz_fake_rate']*100:.0f}% fake)")
    if diagnostics["rev_single"]:
        flags.append("Reviewer only reviewed one business")
    if diagnostics["rev_fake_rate"] > 0.70:
        flags.append(f"Suspicious reviewer ({diagnostics['rev_fake_rate']*100:.0f}% fake history)")

    if fake_prob >= FAKE_THRESHOLD:
        verdict = "FAKE"
    elif fake_prob >= SUSPICIOUS_THRESHOLD:
        verdict = "SUSPICIOUS"
    else:
        verdict = "REAL"

    trust = max(0.0, min(100.0, (1 - fake_prob) * 100 - len(flags) * 3))

    return {
        "verdict"         : verdict,
        "fake_prob"       : round(fake_prob * 100, 1),
        "trust_score"     : round(trust, 1),
        "flags"           : flags,
        "model_breakdown" : {
            "lgbm"    : round(lgbm_p * 100, 1),
            "lr_text" : round(lr_text_p * 100, 1),
            "lr_full" : round(lr_full_p * 100, 1),
        },
        "diagnostics": diagnostics,
    }


# ── Routes ────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    html_path = Path("index.html")
    if html_path.exists():
        return FileResponse("index.html")
    return HTMLResponse("<h1>index.html not found</h1>")

@app.get("/api/meta")
async def get_meta():
    return {
        "businesses"     : bundle.get("businesses", []),
        "business_types" : bundle.get("business_types", []),
        "model_auc"      : bundle.get("roc_auc", "N/A"),
        "trained_at"     : bundle.get("trained_at", "N/A"),
        "total_reviews"  : len(bundle.get("df", [])),
    }

@app.post("/api/analyze/review")
async def analyze_review(req: ReviewRequest):
    if not req.text.strip():
        raise HTTPException(400, "Review text cannot be empty")
    if not 1 <= req.rating <= 5:
        raise HTTPException(400, "Rating must be between 1 and 5")

    X_tfidf, tabular, diagnostics = extract_features(
        req.text, req.rating, req.business_name,
        req.business_type, req.reviewer_id, req.review_date
    )
    fake_prob, lgbm_p, lr_text_p, lr_full_p = predict_proba(X_tfidf, tabular)
    return build_result(req.text, req.rating, req.business_name,
                        fake_prob, lgbm_p, lr_text_p, lr_full_p, diagnostics)

@app.post("/api/analyze/business")
async def analyze_business(req: BusinessRequest):
    df = bundle["df"]
    biz_df = df[df["business_name"].str.lower() == req.business_name.lower()]

    if biz_df.empty:
        matches = df[df["business_name"].str.lower().str.contains(
            req.business_name.lower(), na=False
        )]["business_name"].unique().tolist()
        if not matches:
            raise HTTPException(404, f"Business '{req.business_name}' not found")
        biz_df = df[df["business_name"] == matches[0]]

    results = []
    for _, row in biz_df.iterrows():
        X_tfidf, tabular, diagnostics = extract_features(
            str(row["review_text"]), float(row["rating"]),
            str(row["business_name"]), str(row["business_type"]),
            str(row.get("reviewer_id", "UNKNOWN")),
            str(row.get("review_date", ""))
        )
        fake_prob, lgbm_p, lr_text_p, lr_full_p = predict_proba(X_tfidf, tabular)
        res = build_result(
            str(row["review_text"]), float(row["rating"]),
            str(row["business_name"]), fake_prob,
            lgbm_p, lr_text_p, lr_full_p, diagnostics
        )
        res["review_text"] = str(row["review_text"])
        res["rating"]      = float(row["rating"])
        results.append(res)

    verdicts   = [r["verdict"] for r in results]
    total      = len(results)
    real_count = verdicts.count("REAL")
    susp_count = verdicts.count("SUSPICIOUS")
    fake_count = verdicts.count("FAKE")
    integrity  = round(real_count / total * 100, 1)

    if integrity >= HIGH_INTEGRITY:
        recommendation = "VERIFIED ORGANIC"
    elif integrity >= LOW_INTEGRITY:
        recommendation = "FILTERED TRUST"
    else:
        recommendation = "HIGH MANIPULATION"

    return {
        "business"       : req.business_name,
        "total_reviews"  : total,
        "integrity_score": integrity,
        "recommendation" : recommendation,
        "breakdown"      : {"REAL": real_count, "SUSPICIOUS": susp_count, "FAKE": fake_count},
        "reviews"        : results,
    }

@app.get("/api/health")
async def health():
    return {"status": "ok", "model_loaded": bool(bundle)}


# ── Run ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*50)
    print("  SentinelEngine — starting server")
    print("  Open: http://localhost:8000")
    print("="*50 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")