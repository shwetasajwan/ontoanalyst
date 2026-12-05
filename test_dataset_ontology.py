import pandas as pd

from dissertation.core.ontology_matcher import match_dataset_columns

df = pd.read_csv(
    r"C:\Users\Shweta Sajwan\Downloads\indian_ecommerce_pricing_revenue_growth_36_months.csv"
)

columns = df.columns.tolist()

print("\nDATASET COLUMNS\n")
print(columns)

results = match_dataset_columns(columns)

print("\nREAL DATASET ONTOLOGY MATCHING\n")

for col, info in results.items():

    print(
        f"{col:25} -> "
        f"{info['concept']} "
        f"(score={info['score']}) "
        f"[{info['status']}]"
    )