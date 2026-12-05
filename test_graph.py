from core.neo4j_loader import create_semantic_graph

detected = {
    "Revenue": "monetary",
    "Month": "temporal",
    "Region": "geographic"
}

create_semantic_graph(detected)