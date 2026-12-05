from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# ---------------------------------------------------
# Topic Modeling using LDA
# ---------------------------------------------------

def discover_topics(cluster_columns, n_words=5):
    """
    Discover representative topic words from a cluster
    of unknown columns.

    Parameters
    ----------
    cluster_columns : list
        List of column names belonging to one cluster.

    Returns
    -------
    list
        Top topic words.
    """

    # Convert:
    # customer_loyalty -> customer loyalty
    # campaign_click -> campaign click

    documents = [

        col.replace("_", " ").lower()

        for col in cluster_columns

    ]

    # Small clusters cannot be modeled properly

    if len(documents) <= 2:

        words = []

        for doc in documents:

            words.extend(doc.split())

        return list(dict.fromkeys(words))

    # Create document-term matrix

    vectorizer = CountVectorizer(
        stop_words="english"
    )

    X = vectorizer.fit_transform(documents)

    # LDA Topic Model

    lda = LatentDirichletAllocation(

        n_components=1,

        random_state=42

    )

    lda.fit(X)

    feature_names = vectorizer.get_feature_names_out()

    topic = lda.components_[0]

    top_indices = topic.argsort()[-n_words:][::-1]

    keywords = [

        feature_names[i]

        for i in top_indices

    ]

    return keywords


# ---------------------------------------------------
# Testing
# ---------------------------------------------------

if __name__ == "__main__":

    cluster = [

        "coupon_used",

        "promotion_response",

        "campaign_click",

        "marketing_offer"

    ]

    keywords = discover_topics(cluster)

    print("\nDISCOVERED TOPIC\n")

    print(keywords)