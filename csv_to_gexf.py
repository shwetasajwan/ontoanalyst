import csv
import networkx as nx

# ==========================================
# CREATE GRAPH
# ==========================================

G = nx.MultiDiGraph()

# ==========================================
# READ NODES
# ==========================================

with open(
    "nodes_exact.csv",
    "r",
    encoding="utf-8"
) as f:

    reader = csv.DictReader(f)

    for row in reader:

        G.add_node(
            row["Id"],
            label=row["Label"],
            NodeType=row["NodeType"]
        )

# ==========================================
# READ EDGES
# ==========================================

with open(
    "edges_exact.csv",
    "r",
    encoding="utf-8"
) as f:

    reader = csv.DictReader(f)

    for row in reader:

        G.add_edge(
            row["Source"],
            row["Target"],
            RelationshipType=row["RelationshipType"]
        )

# ==========================================
# EXPORT GEXF
# ==========================================

nx.write_gexf(
    G,
    "semantic_mapping_graph_exact.gexf"
)

# ==========================================
# SUMMARY
# ==========================================

print()
print("===================================")
print("GEXF EXPORT COMPLETED")
print("===================================")

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

print()
print("Created:")
print("  semantic_mapping_graph_exact.gexf")

print("===================================")