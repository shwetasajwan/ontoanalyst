from neo4j import GraphDatabase
import csv

# ==============================
# NEO4J CONNECTION
# ==============================

URI = "neo4j://127.0.0.1:7687"
USERNAME = "neo4j"
PASSWORD = "neo4j123"

driver = GraphDatabase.driver(
    URI,
    auth=(USERNAME, PASSWORD)
)

# ==========================================
# EXACT NEO4J QUERY
# ==========================================

QUERY = """
MATCH (d:Dataset)
WITH d LIMIT 6

MATCH (o:OntologyConcept)
WITH d, o LIMIT 43

MATCH p=(d)-[:HAS_COLUMN]->(c:Column)-[:INSTANCE_OF]->(o)

OPTIONAL MATCH (o)-[:ENABLES]->(a:Analysis)

RETURN p, a
"""

# ==========================================
# STORAGE
# ==========================================

nodes = {}

# IMPORTANT:
# Use a LIST, NOT a SET.
# This preserves all relationships.
edges = []

# ==========================================
# RUN QUERY
# ==========================================

with driver.session() as session:

    result = session.run(QUERY)

    for record in result:

        # ======================================
        # DATASET -> COLUMN -> ONTOLOGYCONCEPT
        # ======================================

        path = record["p"]

        for node in path.nodes:

            node_id = str(node.element_id)

            labels = list(node.labels)

            if "Dataset" in labels:
                node_type = "Dataset"

            elif "Column" in labels:
                node_type = "Column"

            elif "OntologyConcept" in labels:
                node_type = "OntologyConcept"

            else:
                node_type = "Other"

            # ----------------------------------
            # Determine display label
            # ----------------------------------

            label = (
                node.get("name")
                or node.get("column_name")
                or node.get("dataset_name")
                or node.get("id")
                or node_id
            )

            nodes[node_id] = {
                "id": node_id,
                "label": str(label),
                "NodeType": node_type
            }

        # ======================================
        # PATH RELATIONSHIPS
        # ======================================

        for relationship in path.relationships:

            source = str(
                relationship.start_node.element_id
            )

            target = str(
                relationship.end_node.element_id
            )

            relationship_type = relationship.type

            # IMPORTANT:
            # append() preserves every relationship
            edges.append(
                (
                    source,
                    target,
                    relationship_type
                )
            )

        # ======================================
        # ANALYSIS NODE
        # ======================================

        analysis = record["a"]

        if analysis is not None:

            node_id = str(analysis.element_id)

            label = (
                analysis.get("name")
                or analysis.get("analysis_name")
                or analysis.get("id")
                or node_id
            )

            nodes[node_id] = {
                "id": node_id,
                "label": str(label),
                "NodeType": "Analysis"
            }

            # IMPORTANT:
            # We do NOT add ENABLES here.
            #
            # Your original Neo4j query returns
            # the Analysis node but does not return
            # the ENABLES relationship itself.

# ==========================================
# CLOSE NEO4J
# ==========================================

driver.close()

# ==========================================
# WRITE NODES CSV
# ==========================================

with open(
    "nodes_exact.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Id",
        "Label",
        "NodeType"
    ])

    for node in nodes.values():

        writer.writerow([
            node["id"],
            node["label"],
            node["NodeType"]
        ])

# ==========================================
# WRITE EDGES CSV
# ==========================================

with open(
    "edges_exact.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Source",
        "Target",
        "RelationshipType"
    ])

    for source, target, relationship_type in edges:

        writer.writerow([
            source,
            target,
            relationship_type
        ])

# ==========================================
# SUMMARY
# ==========================================

print()
print("===================================")
print("EXACT NEO4J EXPORT COMPLETED")
print("===================================")

print("Nodes:", len(nodes))
print("Edges:", len(edges))

print()
print("Node types:")

node_counts = {}

for node in nodes.values():

    node_type = node["NodeType"]

    node_counts[node_type] = (
        node_counts.get(node_type, 0) + 1
    )

for node_type, count in node_counts.items():

    print(f"  {node_type}: {count}")

print()
print("Relationship types:")

edge_counts = {}

for source, target, relationship_type in edges:

    edge_counts[relationship_type] = (
        edge_counts.get(relationship_type, 0) + 1
    )

for relationship_type, count in edge_counts.items():

    print(f"  {relationship_type}: {count}")

print()
print("Created:")
print("  nodes_exact.csv")
print("  edges_exact.csv")

print("===================================")