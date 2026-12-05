from neo4j import GraphDatabase

# ----------------------------------------
# Neo4j Connection
# ----------------------------------------

URI = "neo4j://127.0.0.1:7687"
USER = "neo4j"
PASSWORD = "neo4j123"

driver = GraphDatabase.driver(
    URI,
    auth=(USER, PASSWORD)
)

# --------------------------------------------------
# Feature-Based Analysis Recommendations
# --------------------------------------------------

ANALYSIS_MAP = {

    "IdentifierFeature": [
        "Transaction Analysis",
        "Duplicate Detection",
        "Record Lookup"
    ],

    "TemporalFeature": [
        "Trend Analysis",
        "Time Series Analysis",
        "Sales Forecasting",
        "Seasonality Analysis"
    ],

    "GeographicFeature": [
        "Geographical Analysis",
        "Regional Sales Analysis",
        "Location Performance Analysis"
    ],

    "CategoryFeature": [
        "Category Performance Analysis",
        "Category-wise Sales Analysis"
    ],

    "ProductFeature": [
        "Product Performance Analysis",
        "Product Recommendation Analysis",
        "Product Lifecycle Analysis"
    ],

    "DemographicFeature": [
        "Customer Segmentation",
        "Customer Profiling",
        "Customer Demographics Analysis"
    ],

    "MonetaryFeature": [
        "Revenue Analysis",
        "Profit Analysis",
        "Financial Performance Analysis",
        "Price Analysis"
    ],

    "DiscountFeature": [
        "Discount Impact Analysis",
        "Promotion Effectiveness Analysis",
        "Pricing Strategy Analysis"
    ],

    "QuantityFeature": [
        "Inventory Analysis",
        "Demand Analysis",
        "Sales Volume Analysis"
    ],

    "MarketingFeature": [
        "Campaign Analysis",
        "Marketing Performance Analysis",
        "Promotion Analysis"
    ],

    "MarketFeature": [
        "Competitor Analysis",
        "Market Trend Analysis",
        "Market Share Analysis"
    ],

    "InventoryFeature": [
        "Inventory Optimization",
        "Warehouse Analysis",
        "Stock Level Analysis"
    ]

}

# --------------------------------------------------
# Column-Based Analysis Recommendations
# --------------------------------------------------

COLUMN_ANALYSIS_MAP = {

    "order_id": [
        "Order Tracking",
        "Duplicate Order Detection"
    ],

    "order_date": [
        "Trend Analysis",
        "Monthly Sales Analysis",
        "Seasonality Analysis"
    ],

    "state": [
        "State-wise Sales Analysis",
        "Regional Comparison"
    ],

    "zone": [
        "Zone Performance Analysis"
    ],

    "category": [
        "Category Performance Analysis",
        "Category-wise Sales Analysis"
    ],

    "brand_type": [
        "Brand Performance Analysis",
        "Brand Comparison"
    ],

    "customer_gender": [
        "Gender Analysis",
        "Customer Segmentation"
    ],

    "customer_age": [
        "Age Distribution Analysis",
        "Age Group Analysis"
    ],

    "base_price": [
        "Price Analysis",
        "Pricing Strategy"
    ],

    "discount_percent": [
        "Discount Effectiveness Analysis",
        "Promotion Analysis"
    ],

    "final_price": [
        "Revenue Analysis",
        "Price Optimization"
    ],

    "units_sold": [
        "Sales Volume Analysis",
        "Demand Analysis"
    ],

    "revenue": [
        "Revenue Analysis",
        "Profit Analysis",
        "Financial KPI Analysis"
    ],

    "sales_event": [
        "Campaign Performance",
        "Promotion Effectiveness"
    ],

    "competition_intensity": [
        "Competitor Analysis",
        "Market Competition Analysis"
    ],

    "inventory_pressure": [
        "Inventory Optimization",
        "Warehouse Load Analysis"
    ]

}
# --------------------------------------------------
# Create Ontology Graph
# --------------------------------------------------

def create_ontology_graph(results,
                          dataset_name="Uploaded Dataset"):

    with driver.session(database="neo4j") as session:

        # -----------------------------------------
        # Create Dataset
        # -----------------------------------------

        session.run("""
        MERGE (d:Dataset {name:$dataset})
        """,
        dataset=dataset_name)

        # -----------------------------------------
        # Process Every Known Column
        # -----------------------------------------

        for column, info in results.items():

            if info["status"] != "KNOWN":
                continue

            concept = info["concept"]
            score = info["score"]

            # -----------------------------------------
            # Dataset -> Column
            # Column -> Ontology Concept
            # -----------------------------------------

            session.run("""

            MERGE (d:Dataset {name:$dataset})

            MERGE (c:Column {name:$column})

            MERGE (d)-[:HAS_COLUMN]->(c)

            MERGE (o:OntologyConcept {name:$concept})

            MERGE (c)-[r:INSTANCE_OF]->(o)

            SET r.score=$score

            """,

            dataset=dataset_name,
            column=column,
            concept=concept,
            score=score)

            # =====================================================
            # FEATURE → ANALYSIS
            # =====================================================

            if concept in ANALYSIS_MAP:

                for analysis in ANALYSIS_MAP[concept]:

                    session.run("""

                    MERGE (o:OntologyConcept {name:$concept})

                    MERGE (a:Analysis {name:$analysis})

                    MERGE (o)-[:ENABLES]->(a)

                    """,

                    concept=concept,
                    analysis=analysis)

            # =====================================================
            # COLUMN → ANALYSIS
            # =====================================================

            if column in COLUMN_ANALYSIS_MAP:

                for analysis in COLUMN_ANALYSIS_MAP[column]:

                    session.run("""

                    MERGE (c:Column {name:$column})

                    MERGE (a:Analysis {name:$analysis})

                    MERGE (c)-[:ENABLES]->(a)

                    """,

                    column=column,
                    analysis=analysis)

            # =====================================================
            # ANALYSIS BELONGS TO DATASET
            # =====================================================

            analyses = set()

            if concept in ANALYSIS_MAP:
                analyses.update(ANALYSIS_MAP[concept])

            if column in COLUMN_ANALYSIS_MAP:
                analyses.update(COLUMN_ANALYSIS_MAP[column])

            for analysis in analyses:

                session.run("""

                MERGE (d:Dataset {name:$dataset})

                MERGE (a:Analysis {name:$analysis})

                MERGE (d)-[:SUPPORTS_ANALYSIS]->(a)

                """,

                dataset=dataset_name,
                analysis=analysis)

        print("\nOntology Graph Created Successfully")

# --------------------------------------------------
# Add NEW Ontology Concepts
# --------------------------------------------------

def add_new_concept(cluster_columns,
                    concept_name,
                    dataset_name="Uploaded Dataset"):

    with driver.session(database="neo4j") as session:

        # -----------------------------------------
        # Create Ontology Concept
        # -----------------------------------------

        session.run("""

        MERGE (o:OntologyConcept {
            name:$concept
        })

        """,
        concept=concept_name)

        # -----------------------------------------
        # Connect Columns
        # -----------------------------------------

        for column in cluster_columns:

            session.run("""

            MERGE (d:Dataset {name:$dataset})

            MERGE (c:Column {
                name:$column
            })

            MERGE (d)-[:HAS_COLUMN]->(c)

            MERGE (o:OntologyConcept {
                name:$concept
            })

            MERGE (c)-[:INSTANCE_OF]->(o)

            """,

            dataset=dataset_name,
            column=column,
            concept=concept_name)

        # -----------------------------------------
        # Generic Analysis Recommendations
        # -----------------------------------------

        generic_analyses = [

            f"{concept_name} Analysis",

            f"{concept_name} Monitoring",

            f"{concept_name} Insights",

            f"{concept_name} Trend Analysis"

        ]

        for analysis in generic_analyses:

            session.run("""

            MERGE (o:OntologyConcept {name:$concept})

            MERGE (a:Analysis {name:$analysis})

            MERGE (o)-[:ENABLES]->(a)

            MERGE (d:Dataset {name:$dataset})

            MERGE (d)-[:SUPPORTS_ANALYSIS]->(a)

            """,

            concept=concept_name,
            analysis=analysis,
            dataset=dataset_name)

        print(f"\nNew Ontology Concept Added : {concept_name}")