import pandas as pd

from core.semantic import ai_detect
from core.neo4j_loader import create_semantic_graph

df = pd.read_csv(
    r"C:\Users\Shweta Sajwan\Downloads\indian_ecommerce_pricing_revenue_growth_36_months.csv"
)

detected = {}

for col in df.columns:
    sem_type, score = ai_detect(col)

    detected[col] = {
        "type": sem_type,
        "score": round(score, 3)
    }

print("\nFINAL SEMANTIC MAPPINGS\n")

for col, info in detected.items():
    print(
        f"{col:25} -> {info['type']:15} score={info['score']}"
    )

create_semantic_graph(detected)