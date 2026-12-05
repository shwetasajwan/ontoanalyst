import pandas as pd
from core.semantic import ai_detect

df = pd.read_csv(
    r"C:\Users\Shweta Sajwan\Downloads\indian_ecommerce_pricing_revenue_growth_36_months.csv"
)

print("\nAUTOMATIC SEMANTIC MAPPING\n")

for col in df.columns:
    sem_type, score = ai_detect(col)

    if score >= 0.8:
        confidence = "HIGH"
    elif score >= 0.5:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    print(
        f"{col:25} -> {sem_type:15} Score={score:.3f} ({confidence})"
    )