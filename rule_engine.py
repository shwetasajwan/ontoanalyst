from core.akb import AKB
from core.semantic import detected_has, count_numeric_vars


def _check_conditions(conditions: dict, detected: dict, parsed: dict) -> tuple[bool, list]:
    """Returns (all_met, list_of_unmet_reasons)"""
    unmet = []

    if "min_rows" in conditions:
        if parsed.get("min_rows", 0) < conditions["min_rows"]:
            unmet.append(f"Needs ≥ {conditions['min_rows']} rows")

    if "min_numeric_vars" in conditions:
        n = count_numeric_vars(detected)  # already counts monetary/quantity/satisfaction
        if n < conditions["min_numeric_vars"]:
            unmet.append(f"Needs ≥ {conditions['min_numeric_vars']} numeric columns (found {n})")

    if "has_target" in conditions and conditions["has_target"]:
        if not parsed.get("has_target"):
            unmet.append("Needs a clearly defined target variable")

    if "has_repeat_customers" in conditions and conditions["has_repeat_customers"]:
        if not parsed.get("has_repeat_customers"):
            unmet.append("Needs customers appearing more than once")

    if "multiple_periods" in conditions and conditions["multiple_periods"]:
        if not parsed.get("multiple_periods"):
            unmet.append("Needs data across multiple time periods")

    if "min_time_points" in conditions:
        if parsed.get("min_time_points", 1) < conditions["min_time_points"]:
            unmet.append(f"Needs ≥ {conditions['min_time_points']} distinct time points")

    if "granularity" in conditions:
        if conditions["granularity"] == "transaction_level":
            if not parsed.get("transaction_level"):
                unmet.append("Needs transaction-level data (one row per purchase event)")
            if not parsed.get("has_basket"):
                unmet.append("Needs multiple products per transaction (basket data)")

    if "needs_price_variance" in conditions and conditions["needs_price_variance"]:
        if not parsed.get("needs_price_variance"):
            unmet.append("Needs price variation across rows")

    return len(unmet) == 0, unmet


def recommend_analyses(detected: dict, parsed: dict) -> dict:
    detected_types = set(detected.values())

    high, possible, not_applicable = [], [], []

    for key, spec in AKB.items():
        required_met = all(t in detected_types for t in spec["required"])

        if not required_met:
            missing = [t for t in spec["required"] if t not in detected_types]
            not_applicable.append({
                "key":    key,
                "label":  spec["label"],
                "tier":   spec["tier"],
                "reason": f"Missing columns: {', '.join(missing)}",
            })
            continue

        conditions_met, unmet_reasons = _check_conditions(spec["conditions"], detected, parsed)

        optional_count = sum(1 for t in spec["optional"] if t in detected_types)
        score = len(spec["required"]) * 10 + optional_count * 2

        entry = {
            "key":          key,
            "label":        spec["label"],
            "tier":         spec["tier"],
            "why":          spec["why"],
            "methods":      spec["methods"],
            "questions":    spec["questions"],
            "score":        score,
            "optional_met": optional_count,
            "optional_total": len(spec["optional"]),
        }

        if conditions_met:
            high.append(entry)
        else:
            entry["limitations"] = unmet_reasons
            possible.append(entry)

    high.sort(key=lambda x: -x["score"])
    possible.sort(key=lambda x: -x["score"])

    return {
        "high":           high,
        "possible":       possible,
        "not_applicable": not_applicable,
    }
