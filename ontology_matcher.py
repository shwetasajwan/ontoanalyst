"""
===========================================================
Ontology Matcher
Dissertation Version

Pipeline:

1. Exact Match
2. Synonym Match
3. Semantic Match (Sentence-BERT)
4. Confidence Estimation
5. Unknown Detection

===========================================================
"""

from sentence_transformers import SentenceTransformer, util
from ontology import ONTOLOGY
import torch

# ===========================================================
# Configuration
# ===========================================================

MODEL_NAME = "all-MiniLM-L6-v2"

# Recommended threshold for rich ontology
THRESHOLD = 0.60

# Number of alternative matches to keep
TOP_K = 3

# ===========================================================
# Load Sentence Transformer
# ===========================================================

print("Loading Sentence Transformer...")

model = SentenceTransformer(MODEL_NAME)

print("Model Loaded Successfully")

# ===========================================================
# Synonym Dictionary
# (Highest Priority after Exact Match)
# ===========================================================

SYNONYMS = {

    # ---------------- Identifier ----------------

    "id": "IdentifierFeature",
    "identifier": "IdentifierFeature",
    "record_id": "IdentifierFeature",
    "reference_id": "IdentifierFeature",
    "transaction_id": "IdentifierFeature",
    "order_id": "IdentifierFeature",
    "invoice_id": "IdentifierFeature",
    "customer_id": "IdentifierFeature",
    "product_id": "IdentifierFeature",
    "payment_id": "IdentifierFeature",
    "tracking_id": "IdentifierFeature",
    "uuid": "IdentifierFeature",

    # ---------------- Organization ----------------

    "company": "OrganizationFeature",
    "vendor": "OrganizationFeature",
    "supplier": "OrganizationFeature",
    "manufacturer": "OrganizationFeature",
    "retailer": "OrganizationFeature",
    "merchant": "OrganizationFeature",

    # ---------------- Customer ----------------

    "customer": "CustomerFeature",
    "buyer": "CustomerFeature",
    "consumer": "CustomerFeature",

    # ---------------- Demographic ----------------

    "age": "DemographicFeature",
    "customer_age": "DemographicFeature",
    "gender": "DemographicFeature",
    "customer_gender": "DemographicFeature",
    "occupation": "DemographicFeature",

    # ---------------- Geography ----------------

    "city": "GeographicFeature",
    "state": "GeographicFeature",
    "country": "GeographicFeature",
    "region": "GeographicFeature",
    "zone": "GeographicFeature",

    # ---------------- Temporal ----------------

    "date": "TemporalFeature",
    "order_date": "TemporalFeature",
    "invoice_date": "TemporalFeature",
    "transaction_date": "TemporalFeature",

    # ---------------- Monetary ----------------

    "revenue": "MonetaryFeature",
    "sales": "MonetaryFeature",
    "income": "MonetaryFeature",
    "order_value": "MonetaryFeature",
    "amount": "MonetaryFeature",
     "price": "MonetaryFeature",
    "base_price": "MonetaryFeature",
    "final_price": "MonetaryFeature",
    "selling_price": "MonetaryFeature",

   

    # ---------------- Discount ----------------

    "discount": "DiscountFeature",
    "discount_percent": "DiscountFeature",
    "discount_applied": "DiscountFeature",
    "coupon": "DiscountFeature",

    # ---------------- Payment ----------------

    "payment": "PaymentFeature",
    "payment_method": "PaymentFeature",
    "payment_mode": "PaymentFeature",
    "upi": "PaymentFeature",

    # ---------------- Quantity ----------------

    "quantity": "QuantityFeature",
    "units": "QuantityFeature",
    "units_sold": "QuantityFeature",
    "items_count": "QuantityFeature",

    # ---------------- Inventory ----------------

    "inventory": "InventoryFeature",
    "stock": "InventoryFeature",
    "warehouse": "InventoryFeature",

    # ---------------- Logistics ----------------

    "delivery_time": "LogisticsFeature",
    "delivery_time_min": "LogisticsFeature",
    "distance": "LogisticsFeature",
    "distance_km": "LogisticsFeature",
    "shipping": "LogisticsFeature",

    # ---------------- Rating ----------------

    "rating": "RatingFeature",
    "customer_rating": "RatingFeature",
    "delivery_partner_rating": "RatingFeature",

    # ---------------- Marketing ----------------

    "campaign": "MarketingFeature",
    "campaign_click": "MarketingFeature",
    "sales_event": "MarketingFeature",
    "promotion": "MarketingFeature",

    # ---------------- Market ----------------

    "competition": "MarketFeature",
    "competition_intensity": "MarketFeature",

    # ---------------- Behaviour ----------------

    "loyalty_score": "BehaviorFeature",
    "purchase_pattern": "BehaviorFeature",
    "engagement": "BehaviorFeature",
    "activity": "BehaviorFeature",

}

# ===========================================================
# Build Ontology Embeddings
# (Only once)
# ===========================================================

print("Creating Ontology Embeddings...")

ONTOLOGY_EMB = {}

CONCEPT_NAMES = list(ONTOLOGY.keys())

for concept, description in ONTOLOGY.items():

    rich_text = f"""
Concept Name:
{concept}

Concept Description:
{description}
"""

    ONTOLOGY_EMB[concept] = model.encode(
        rich_text,
        convert_to_tensor=True
    )

print(f"Loaded {len(ONTOLOGY_EMB)} ontology concepts.")

# ===========================================================
# Helper Function
# ===========================================================

def normalize(text: str) -> str:
    """
    Normalize column names before matching.
    """

    return (
        text.lower()
            .replace("_", " ")
            .replace("-", " ")
            .strip()
    )
# ===========================================================
# Exact Match
# ===========================================================

def exact_match(column_name):
    """
    Checks whether the column exactly appears
    inside the ontology description.
    """

    col = normalize(column_name)

    for concept, description in ONTOLOGY.items():

        import re

        words = re.findall(r"[a-zA-Z0-9_]+", normalize(description))

        if col in words:

            return {

                "status": "KNOWN",

                "method": "Exact Match",

                "concept": concept,

                "score": 1.000,

                "confidence": "VERY HIGH"

            }

    return None


# ===========================================================
# Synonym Match
# ===========================================================

def synonym_match(column_name):

    col = normalize(column_name).replace(" ", "_")

    if col in SYNONYMS:

        return {

            "status": "KNOWN",

            "method": "Synonym Match",

            "concept": SYNONYMS[col],

            "score": 1.000,

            "confidence": "VERY HIGH"

        }

    return None


# ===========================================================
# Confidence Level
# ===========================================================

def confidence_level(score):

    if score >= 0.90:
        return "VERY HIGH"

    elif score >= 0.75:
        return "HIGH"

    elif score >= THRESHOLD:
        return "MEDIUM"

    return "LOW"


# ===========================================================
# Semantic Matching
# ===========================================================

def semantic_match(column_name):

    column_text = f"""
Dataset Column:

{normalize(column_name)}

This dataset column represents
{normalize(column_name)}.
"""

    column_embedding = model.encode(
        column_text,
        convert_to_tensor=True
    )

    scores = []

    for concept, embedding in ONTOLOGY_EMB.items():

        similarity = util.cos_sim(
            column_embedding,
            embedding
        ).item()

        scores.append(
            (
                concept,
                similarity
            )
        )

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    best_concept, best_score = scores[0]

    top_matches = []

    for concept, score in scores[:TOP_K]:

        top_matches.append({

            "concept": concept,

            "score": round(score,3)

        })

    if best_score >= THRESHOLD:

        return {

            "status": "KNOWN",

            "method": "Semantic Match",

            "concept": best_concept,

            "score": round(best_score,3),

            "confidence": confidence_level(best_score),

            "top_matches": top_matches

        }

    return {

        "status": "UNKNOWN",

        "method": "Semantic Match",

        "concept": None,

        "score": round(best_score,3),

        "confidence": "LOW",

        "top_matches": top_matches

    }
# ===========================================================
# Match One Column
# ===========================================================

def match_column_to_ontology(column_name):

    # -----------------------------
    # Step 1 : Exact Match
    # -----------------------------

    result = exact_match(column_name)

    if result:

        return result


    # -----------------------------
    # Step 2 : Synonym Match
    # -----------------------------

    result = synonym_match(column_name)

    if result:

        return result


    # -----------------------------
    # Step 3 : Semantic Match
    # -----------------------------

    result = semantic_match(column_name)

    return result


# ===========================================================
# Match Entire Dataset
# ===========================================================

def match_dataset_columns(columns):

    results = {}

    known = {}

    unknown = []

    statistics = {

        "total_columns": len(columns),

        "known_columns": 0,

        "unknown_columns": 0,

        "exact_matches": 0,

        "synonym_matches": 0,

        "semantic_matches": 0

    }

    for column in columns:

        result = match_column_to_ontology(column)

        results[column] = result

        if result["status"] == "KNOWN":

            known[column] = result

            statistics["known_columns"] += 1

            if result["method"] == "Exact Match":

                statistics["exact_matches"] += 1

            elif result["method"] == "Synonym Match":

                statistics["synonym_matches"] += 1

            else:

                statistics["semantic_matches"] += 1

        else:

            unknown.append(column)

            statistics["unknown_columns"] += 1

    accuracy = (
        statistics["known_columns"]
        /
        statistics["total_columns"]
    ) * 100

    statistics["matching_accuracy"] = round(
        accuracy,
        2
    )

    return {

        "results": results,

        "known": known,

        "unknown": unknown,

        "statistics": statistics

    }


# ===========================================================
# Pretty Print Results
# ===========================================================

def print_results(output):

    print("\n")
    print("="*70)
    print("ONTOLOGY MATCHING RESULTS")
    print("="*70)

    for column, info in output["results"].items():

        print(f"\nColumn : {column}")

        print(f"Status : {info['status']}")

        print(f"Method : {info['method']}")

        print(f"Concept: {info['concept']}")

        print(f"Score  : {info['score']}")

        print(f"Confidence : {info['confidence']}")

        if "top_matches" in info:

            print("Top Matches:")

            for candidate in info["top_matches"]:

                print(
                    f"   {candidate['concept']} "
                    f"({candidate['score']})"
                )

    print("\n")
    print("="*70)
    print("SUMMARY")
    print("="*70)

    for key, value in output["statistics"].items():

        print(f"{key} : {value}")

    print("="*70)
    # ===========================================================
# Testing
# ===========================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 80)
    print("      DISSERTATION ONTOLOGY MATCHER")
    print("=" * 80)

    # -------------------------------------------------------
    # Example Dataset Columns
    # -------------------------------------------------------

    test_columns = [

        # Identifier
        "order_id",
        "transaction_id",

        # Organization
        "company",

        # Customer
        "customer_age",
        "customer_gender",

        # Geography
        "city",
        "state",

        # Monetary
        "revenue",
        "order_value",

        # Pricing
        "base_price",
        "final_price",

        # Discount
        "discount_percent",

        # Logistics
        "delivery_time_min",
        "distance_km",

        # Quantity
        "items_count",

        # Payment
        "payment_method",

        # Category
        "product_category",

        # Rating
        "customer_rating",

        # Marketing
        "campaign_click",

        # Market
        "competition_intensity",

        # Behaviour
        "loyalty_score",

        # Unknown Columns
        "weather_condition",
        "air_quality_index",
        "delivery_robot_speed"

    ]

    # -------------------------------------------------------
    # Match Dataset
    # -------------------------------------------------------

    output = match_dataset_columns(test_columns)

    # -------------------------------------------------------
    # Print Detailed Results
    # -------------------------------------------------------

    print_results(output)

    # -------------------------------------------------------
    # Unknown Concepts
    # -------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("UNKNOWN COLUMNS")
    print("=" * 80)

    if len(output["unknown"]) == 0:

        print("\nNo Unknown Concepts Found.")

    else:

        for col in output["unknown"]:

            result = output["results"][col]

            print(f"\nColumn : {col}")

            print(f"Best Similarity : {result['score']}")

            print("Top Suggestions:")

            for candidate in result["top_matches"]:

                print(
                    f"   {candidate['concept']} "
                    f"({candidate['score']})"
                )

    # -------------------------------------------------------
    # Statistics
    # -------------------------------------------------------

    stats = output["statistics"]

    print("\n")
    print("=" * 80)
    print("MATCHING STATISTICS")
    print("=" * 80)

    print(f"Total Columns        : {stats['total_columns']}")
    print(f"Known Columns        : {stats['known_columns']}")
    print(f"Unknown Columns      : {stats['unknown_columns']}")
    print(f"Exact Matches        : {stats['exact_matches']}")
    print(f"Synonym Matches      : {stats['synonym_matches']}")
    print(f"Semantic Matches     : {stats['semantic_matches']}")
    print(f"Matching Accuracy    : {stats['matching_accuracy']} %")

    print("=" * 80)

    # -------------------------------------------------------
    # Recommendation
    # -------------------------------------------------------

    if stats["unknown_columns"] > 0:

        print("\nRecommendation:")
        print("These unknown columns should be passed to:")
        print("  1. Clustering")
        print("  2. Topic Modeling")
        print("  3. Concept Naming")
        print("  4. Neo4j Dynamic Ontology Extension")

    else:

        print("\nAll columns successfully mapped to the ontology.")

    print("\n")
    print("=" * 80)
    print("END OF TEST")
    print("=" * 80)