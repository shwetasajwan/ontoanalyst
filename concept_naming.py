from sentence_transformers import SentenceTransformer, util
from ontology import ONTOLOGY

# ==========================================================
# Load Sentence Transformer
# ==========================================================

model = SentenceTransformer("all-MiniLM-L6-v2")

# ==========================================================
# Build ontology embeddings once
# ==========================================================

ONTOLOGY_EMB = {}

for concept, description in ONTOLOGY.items():

    ONTOLOGY_EMB[concept] = model.encode(
        description,
        convert_to_tensor=True
    )

# ==========================================================
# Similarity Threshold
# ==========================================================

THRESHOLD = 0.60

# ==========================================================
# Name a discovered cluster
# ==========================================================

def name_cluster(topic_keywords):
    """
    Parameters
    ----------
    topic_keywords : list

    Example
    -------
    ["promotion","campaign","coupon"]

    Returns
    -------
    dict
    """

    text = " ".join(topic_keywords)

    cluster_embedding = model.encode(
        text,
        convert_to_tensor=True
    )

    scores = []

    # --------------------------------------------------
    # Compare against every ontology concept
    # --------------------------------------------------

    for concept, ontology_embedding in ONTOLOGY_EMB.items():

        similarity = util.cos_sim(
            cluster_embedding,
            ontology_embedding
        ).item()

        scores.append(
            (
                concept,
                similarity
            )
        )

    # --------------------------------------------------
    # Sort by similarity
    # --------------------------------------------------

    scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    best_concept = scores[0][0]
    best_score = scores[0][1]

    top_matches = []

    for concept, score in scores[:3]:

        top_matches.append({

            "concept": concept,

            "score": round(score,3)

        })

    # --------------------------------------------------
    # Existing ontology concept
    # --------------------------------------------------

    if best_score >= THRESHOLD:

        return {

            "status": "KNOWN",

            "concept": best_concept,

            "score": round(best_score,3),

            "top_matches": top_matches

        }

    # --------------------------------------------------
    # Create candidate concept
    # --------------------------------------------------

    candidate = "".join(

        word.capitalize()

        for word in topic_keywords[:2]

    ) + "Feature"

    return {

        "status": "NEW_CONCEPT",

        "concept": candidate,

        "score": round(best_score,3),

        "top_matches": top_matches

    }

# ==========================================================
# Testing
# ==========================================================

if __name__ == "__main__":

    tests = [

        ["promotion","campaign","coupon"],

        ["warehouse","load"],

        ["weather","temperature"],

        ["air","quality"],

        ["robot","delivery"],

        ["net","sales"],

        ["offer","rate"]

    ]

    print("="*70)
    print("ONTOLOGY CONCEPT NAMING")
    print("="*70)

    for topic in tests:

        print("\nTopic Keywords :", topic)

        result = name_cluster(topic)

        print("Status :", result["status"])
        print("Concept:", result["concept"])
        print("Score  :", result["score"])

        print("\nTop Matches")

        for match in result["top_matches"]:

            print(
                f"   {match['concept']:30} {match['score']}"
            )

        print("-"*70)