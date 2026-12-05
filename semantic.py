import pandas as pd
import re
from sentence_transformers import SentenceTransformer, util

# ============================================================
# AI FALLBACK
# ============================================================

_model = SentenceTransformer("all-MiniLM-L6-v2")

SEMANTIC_MAP = {
    "demographic": [
        "age", "gender", "income", "occupation", "education"
    ],

    "behavioral": [
        "loyalty", "satisfaction", "rating",
        "review", "engagement"
    ],

    "monetary": [
        "revenue", "sales", "income",
        "price", "cost", "profit",
        "discount", "amount"
    ],

    "temporal": [
        "date", "time", "month",
        "year", "timestamp", "period"
    ],

    "product": [
        "product", "sku", "brand",
        "category", "inventory", "item"
    ],

    "transaction": [
        "order", "invoice",
        "transaction", "payment"
    ],

    "quantity": [
        "quantity", "qty",
        "units", "count"
    ],

    "geographic": [
        "state", "city",
        "country", "region",
        "location"
    ],

    "marketing": [
        "campaign",
        "promotion",
        "advertisement"
    ]
}

# AI embeddings
AI_EMB = {
    label: _model.encode(words, convert_to_tensor=True)
    for label, words in SEMANTIC_MAP.items()
}


def ai_detect(col_name):
    emb = _model.encode(col_name, convert_to_tensor=True)

    best_label = None
    best_score = 0

    for label, embeddings in AI_EMB.items():
        score = util.cos_sim(emb, embeddings).max().item()

        if score > best_score:
            best_score = score
            best_label = label

    return best_label, best_score


# ============================================================
# SUFFIX RULES
# ============================================================

_SUFFIX_PATTERNS = {
    "temporal": [
        r"_date$",
        r"_time$",
        r"_timestamp$"
    ],

    "monetary": [
        r"_amount$",
        r"_price$",
        r"_cost$"
    ],

    "quantity": [
        r"_qty$",
        r"_quantity$",
        r"_count$"
    ]
}


# ============================================================
# HELPERS
# ============================================================

def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "_", str(name).lower())


def _is_numeric_col(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return True

    sample = (
        series.dropna()
        .head(50)
        .astype(str)
        .str.replace(r"[\$,€£¥,\s]", "", regex=True)
    )

    converted = pd.to_numeric(sample, errors="coerce")

    return len(sample) > 0 and converted.notna().mean() > 0.8


def _is_date_col(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    sample = series.dropna().head(20)

    if len(sample) == 0:
        return False

    parsed = pd.to_datetime(sample, errors="coerce")

    return parsed.notna().mean() > 0.8


# ============================================================
# MAIN DETECTION
# ============================================================

def detect_column_types(df: pd.DataFrame,
                        ai_threshold: float = 0.45) -> dict:

    detected = {}

    for col in df.columns:

        col_norm = _normalize(col)
        matched_type = None

        # ----------------------------------------------------
        # 1. Exact keyword match
        # ----------------------------------------------------
        for sem_type, keywords in SEMANTIC_MAP.items():
            if col_norm in keywords:
                matched_type = sem_type
                break

        # ----------------------------------------------------
        # 2. Suffix match
        # ----------------------------------------------------
        if not matched_type:

            for sem_type, patterns in _SUFFIX_PATTERNS.items():

                if any(re.search(p, col_norm)
                       for p in patterns):

                    matched_type = sem_type
                    break

        # ----------------------------------------------------
        # 3. Substring match
        # ----------------------------------------------------
        if not matched_type:

            for sem_type, keywords in SEMANTIC_MAP.items():

                if any(keyword in col_norm
                       for keyword in keywords):

                    if sem_type == "monetary" and not _is_numeric_col(df[col]):
                        continue

                    if sem_type == "temporal" and not _is_date_col(df[col]):
                        continue

                    matched_type = sem_type
                    break

        # ----------------------------------------------------
        # 4. AI fallback
        # ----------------------------------------------------
        if not matched_type:

            ai_type, score = ai_detect(col)

            if score >= ai_threshold:
                print(
                    f"[AI USED] {col} → {ai_type} "
                    f"(score={score:.2f})"
                )
                matched_type = ai_type

        # ----------------------------------------------------
        # 5. Smart heuristics
        # ----------------------------------------------------
        if not matched_type:

            if "cust" in col_norm:
                matched_type = "customer_id"

            elif "amt" in col_norm:
                matched_type = "monetary"

            elif "disc" in col_norm:
                matched_type = "discount"

        # ----------------------------------------------------
        # 6. Final fallback
        # ----------------------------------------------------
        if not matched_type:

            if _is_date_col(df[col]):
                matched_type = "temporal"

            elif _is_numeric_col(df[col]):
                matched_type = "numeric"

            else:
                matched_type = "category"

        detected[col] = matched_type

    return detected


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def get_type_summary(detected: dict) -> dict:

    summary = {}

    for col, sem_type in detected.items():
        summary.setdefault(sem_type, []).append(col)

    return summary


def get_columns_of_type(detected: dict,
                        sem_type: str) -> list:

    return [
        col
        for col, detected_type in detected.items()
        if detected_type == sem_type
    ]


def detected_has(detected: dict, *types) -> bool:

    values = set(detected.values())

    return all(t in values for t in types)


def count_numeric_vars(detected: dict) -> int:

    numeric_types = {
        "numeric",
        "monetary",
        "quantity"
    }

    return sum(
        1
        for t in detected.values()
        if t in numeric_types
    )


def first_of_type(detected: dict,
                  sem_type: str):

    return next(
        (
            col
            for col, t in detected.items()
            if t == sem_type
        ),
        None
    )