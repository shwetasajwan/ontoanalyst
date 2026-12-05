import os
import pandas as pd

from ontology_matcher import match_dataset_columns
from clustering import cluster_columns, print_clusters
from topic_modeling import discover_topics
from concept_naming import name_cluster
from neo4j_loader import (
    create_ontology_graph,
    add_new_concept
)
# =====================================================
# Dissertation Setting
# False = Initial Ontology
# True  = Ontology Evolution
# =====================================================

ENABLE_ONTOLOGY_EVOLUTION = False

def process_dataset(csv_path):

    # ==========================================
    # Read Dataset
    # ==========================================

    df = pd.read_csv(csv_path)

    dataset_name = os.path.basename(csv_path)

    print("\n==========================================")
    print("DATASET")
    print("==========================================")
    print(dataset_name)

    print("\n==========================================")
    print("DATASET COLUMNS")
    print("==========================================")

    print(df.columns.tolist())

    # ==========================================
    # Ontology Matching
    # ==========================================

    output = match_dataset_columns(
        df.columns.tolist()
    )

    known = output["known"]
    unknown = output["unknown"]

    print("\n==========================================")
    print("KNOWN COLUMNS")
    print("==========================================")

    for col, info in known.items():

        print(
            f"{col:30}"
            f"{info['concept']:30}"
            f"{info['score']}"
        )

    print("\n==========================================")
    print("UNKNOWN COLUMNS")
    print("==========================================")

    if len(unknown) == 0:

        print("None")

    else:

        for col in unknown:

            print(col)

    # ==========================================
    # Create Graph for Known Concepts
    # ==========================================

    create_ontology_graph(

        output["results"],

        dataset_name

    )

    # ==========================================
    # Stop if no unknown columns
    # ==========================================

    if len(unknown) == 0:

        print("\nNo Unknown Columns Found.")

        print("\nPipeline Finished Successfully.")

        return

    # ==========================================
    # Cluster Unknown Columns
    # ==========================================

    print("\n==========================================")
    print("UNKNOWN COLUMN CLUSTERING")
    print("==========================================")

    clusters = cluster_columns(
        unknown
    )

    print_clusters(
        clusters
    )

    # ==========================================
    # Topic Modeling
    # ==========================================

    print("\n==========================================")
    print("TOPIC DISCOVERY")
    print("==========================================")

    discovered_concepts = []

    for cluster_id, cols in clusters.items():

        print(f"\nCluster {cluster_id}")

        print("\nColumns")

        print(cols)

        keywords = discover_topics(cols)

        print("\nTopic Keywords")

        print(keywords)

        concept = name_cluster(
            keywords
        )

        print("\nSuggested Ontology Concept")

        print(concept)

        # ----------------------------------
        # Store result
        # ----------------------------------

        discovered_concepts.append({

            "cluster": cluster_id,

            "columns": cols,

            "keywords": keywords,

            "concept": concept

        })

        # ----------------------------------
        # Ontology Evolution (Optional)
# ----------------------------------

        if concept["status"] == "NEW_CONCEPT":
            if ENABLE_ONTOLOGY_EVOLUTION:

             print("\n===================================")
             print("ONTOLOGY EVOLUTION")
             print("===================================")

             print(f"Adding New Concept : {concept['concept']}")

             add_new_concept(

                 cols,

                 concept["concept"]

            )

        else:
            print("\n===================================")
            print("ONTOLOGY EVOLUTION DISABLED")
            print("===================================")

            print(f"New Concept Detected : {concept['concept']}")
            print("Concept NOT added to ontology.")
        
    else:
        print(
            f"\nMapped to Existing Concept : "

            f"{concept['concept']}"

    )

    # ==========================================
    # Final Summary
    # ==========================================

    print("\n==========================================")
    print("PIPELINE SUMMARY")
    print("==========================================")

    print(f"Dataset : {dataset_name}")

    print(f"Known Columns : {len(known)}")

    print(f"Unknown Columns : {len(unknown)}")

    print(f"Clusters Formed : {len(clusters)}")

    print(f"Candidate Concepts : {len(discovered_concepts)}")

    print("\nPipeline Finished Successfully.")


# ==========================================
# Main
# ==========================================

if __name__ == "__main__":

    csv_path = input(
        "\nEnter CSV path : "
    ).strip().strip('"')

    process_dataset(csv_path)
    