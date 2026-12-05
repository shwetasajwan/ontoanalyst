import pandas as pd

from ontology_matcher import match_dataset_columns
from neo4j_loader import create_ontology_graph

df = pd.read_csv(
    r"C:\Users\Shweta Sajwan\Downloads\indian_ecommerce_pricing_revenue_growth_36_months.csv"
)

results = match_dataset_columns(
    df.columns.tolist()
)

create_ontology_graph(results)