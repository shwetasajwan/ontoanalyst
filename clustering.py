from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

# ---------------------------------------
# Load Sentence-BERT model
# ---------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------------------
# Cluster UNKNOWN columns
# ---------------------------------------

def cluster_columns(unknown_columns):

    if len(unknown_columns) == 0:

        print("\nNo unknown columns found.\n")

        return {}

    if len(unknown_columns) == 1:

        return {0: unknown_columns}

    # Generate embeddings
    embeddings = model.encode(
        unknown_columns
    )

    # Perform clustering
    clustering = AgglomerativeClustering(

        n_clusters=None,

        distance_threshold=1.0
    )

    labels = clustering.fit_predict(
        embeddings
    )

    clusters = {}

    for column, label in zip(
        unknown_columns,
        labels
    ):

        clusters.setdefault(label, []).append(column)

    return clusters


# ---------------------------------------
# Display clusters
# ---------------------------------------

def print_clusters(clusters):

    print("\nDISCOVERED UNKNOWN CLUSTERS\n")

    for cluster_id, cols in clusters.items():

        print(f"\nCluster {cluster_id}")

        for c in cols:

            print(f"   • {c}")


# ---------------------------------------
# Testing
# ---------------------------------------

if __name__ == "__main__":

    unknown_columns = [

        "coupon_used",

        "promotion_response",

        "campaign_click",

        "customer_retention",

        "loyalty_score",

        "customer_engagement",

        "warehouse_stock",

        "inventory_level"

    ]

    clusters = cluster_columns(
        unknown_columns
    )

    print_clusters(
        clusters
    )