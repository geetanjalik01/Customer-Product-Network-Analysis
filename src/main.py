
from pathlib import Path

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

# Supports main.py in the project root or inside src/
SCRIPT_DIR = Path(__file__).resolve().parent

if SCRIPT_DIR.name.lower() == "src":
    ROOT = SCRIPT_DIR.parent
else:
    ROOT = SCRIPT_DIR

DATA_PATH = ROOT / "data" / "cleaned_online_retail.csv"

# Main output directory
OUTPUT = ROOT / "outputs"

# Separate directory for all PNG visualizations
VISUALIZATION_OUTPUT = OUTPUT / "visualizations"

# Create directories automatically
OUTPUT.mkdir(parents=True, exist_ok=True)
VISUALIZATION_OUTPUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# =====================================================
# 2. LOAD CLEANED DATASET
# =====================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\nCleaned dataset not found:\n{DATA_PATH}\n"
            "Please place cleaned_online_retail.csv inside the data folder."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Ensure consistent data types
    df["CustomerID"] = df["CustomerID"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()

    df["Quantity"] = pd.to_numeric(
        df["Quantity"], errors="coerce"
    )

    df["UnitPrice"] = pd.to_numeric(
        df["UnitPrice"], errors="coerce"
    )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce", dayfirst=True
    )

    # Remove invalid rows
    df = df.dropna(
        subset=[
            "CustomerID",
            "StockCode",
            "Quantity",
            "UnitPrice",
            "InvoiceDate"
        ]
    )

    df = df[
        (df["Quantity"] > 0) &
        (df["UnitPrice"] > 0)
    ].copy()

    # Calculate revenue
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    df.reset_index(drop=True, inplace=True)

    print("\n" + "=" * 55)
    print("CLEANED DATASET LOADED SUCCESSFULLY")
    print("=" * 55)

    print("Dataset shape:", df.shape)
    print("Unique customers:", df["CustomerID"].nunique())
    print("Unique products:", df["StockCode"].nunique())
    print("Unique invoices:", df["InvoiceNo"].nunique())
    print("Total revenue:", round(df["Revenue"].sum(), 2))

    return df


# =====================================================
# 3. EXPLORATORY DATA ANALYSIS
# =====================================================

def perform_eda(df):

    print("\n" + "=" * 55)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 55)

    # Top products by quantity
    top_products = (
        df.groupby("StockCode")
        .agg(
            Quantity_Sold=("Quantity", "sum"),
            Product_Name=("Description", "first")
        )
        .sort_values("Quantity_Sold", ascending=False)
        .head(10)
    )

    print("\nTOP 10 PRODUCTS BY QUANTITY")
    print(top_products)

    top_products.to_csv(
        OUTPUT / "top_products.csv"
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=top_products.reset_index(),
        x="Quantity_Sold",
        y="Product_Name"
    )

    plt.title("Top 10 Products by Quantity Sold")
    plt.xlabel("Quantity Sold")
    plt.ylabel("Product")

    plt.tight_layout()

    plt.savefig(
        VISUALIZATION_OUTPUT / "top_products.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    # Top customers by revenue
    top_customers = (
        df.groupby("CustomerID")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    print("\nTOP 10 CUSTOMERS BY REVENUE")
    print(top_customers)

    top_customers.to_csv(
        OUTPUT / "top_customers.csv"
    )

    # Country-wise revenue
    country_revenue = (
        df.groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    print("\nTOP 10 COUNTRIES BY REVENUE")
    print(country_revenue)

    country_revenue.to_csv(
        OUTPUT / "country_revenue.csv"
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        x=country_revenue.values,
        y=country_revenue.index
    )

    plt.title("Top 10 Countries by Revenue")
    plt.xlabel("Revenue")
    plt.ylabel("Country")

    plt.tight_layout()

    plt.savefig(
        VISUALIZATION_OUTPUT / "country_revenue.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


# =====================================================
# 4. BUILD CUSTOMER-PRODUCT BIPARTITE NETWORK
# =====================================================

def build_graph(df):

    print("\n" + "=" * 55)
    print("BUILDING CUSTOMER-PRODUCT NETWORK")
    print("=" * 55)

    G = nx.Graph()

    # Aggregate purchases for each customer-product pair
    pair_data = (
        df.groupby(
            ["CustomerID", "StockCode"],
            as_index=False
        )
        .agg(
            purchase_count=("InvoiceNo", "nunique"),
            total_quantity=("Quantity", "sum"),
            revenue=("Revenue", "sum")
        )
    )

    # Add customer nodes
    for customer in df["CustomerID"].unique():

        G.add_node(
            "C_" + customer,
            node_type="customer",
            bipartite=0
        )

    # Add product nodes
    products = (
        df.groupby("StockCode")["Description"]
        .first()
    )

    for product, name in products.items():

        G.add_node(
            "P_" + product,
            node_type="product",
            bipartite=1,
            product_name=str(name)
        )

    # Add customer-product edges
    for row in pair_data.itertuples(index=False):

        customer_node = "C_" + row.CustomerID
        product_node = "P_" + row.StockCode

        G.add_edge(
            customer_node,
            product_node,
            purchase_count=int(row.purchase_count),
            total_quantity=int(row.total_quantity),
            revenue=float(row.revenue),
            weight=float(row.purchase_count)
        )

    customer_count = sum(
        1 for _, attr in G.nodes(data=True)
        if attr["node_type"] == "customer"
    )

    product_count = sum(
        1 for _, attr in G.nodes(data=True)
        if attr["node_type"] == "product"
    )

    print("Total graph nodes:", G.number_of_nodes())
    print("Total graph edges:", G.number_of_edges())
    print("Customer nodes:", customer_count)
    print("Product nodes:", product_count)

    return G


# =====================================================
# 5. VISUALIZE CUSTOMER-PRODUCT NETWORK
# =====================================================

def visualize_graph(G):

    print("\nGenerating network visualization...")

    customers = [
        n for n, attr in G.nodes(data=True)
        if attr["node_type"] == "customer"
    ]

    products = [
        n for n, attr in G.nodes(data=True)
        if attr["node_type"] == "product"
    ]

    # Select most connected customers and products
    top_customers = sorted(
        customers,
        key=lambda n: G.degree(n),
        reverse=True
    )[:30]

    top_products = sorted(
        products,
        key=lambda n: G.degree(n),
        reverse=True
    )[:30]

    selected_nodes = set(top_customers + top_products)

    subgraph = G.subgraph(selected_nodes).copy()

    if subgraph.number_of_nodes() == 0:
        print("No nodes available for visualization.")
        return

    # Bipartite layout
    customer_side = [
        n for n in subgraph
        if subgraph.nodes[n]["node_type"] == "customer"
    ]

    product_side = [
        n for n in subgraph
        if subgraph.nodes[n]["node_type"] == "product"
    ]

    pos = nx.bipartite_layout(
        subgraph,
        customer_side,
        align="vertical"
    )

    plt.figure(figsize=(18, 12))

    nx.draw_networkx_nodes(
        subgraph,
        pos,
        nodelist=customer_side,
        node_color="skyblue",
        node_size=220,
        label="Customers"
    )

    nx.draw_networkx_nodes(
        subgraph,
        pos,
        nodelist=product_side,
        node_color="lightgreen",
        node_size=280,
        label="Products"
    )

    nx.draw_networkx_edges(
        subgraph,
        pos,
        alpha=0.35,
        width=0.8
    )

    # Short labels
    labels = {}

    for node, attr in subgraph.nodes(data=True):

        if attr["node_type"] == "customer":
            labels[node] = node

        else:
            labels[node] = attr["product_name"][:18]

    nx.draw_networkx_labels(
        subgraph,
        pos,
        labels=labels,
        font_size=6
    )

    plt.title("Customer-Product Relationship Network")
    plt.legend()
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        VISUALIZATION_OUTPUT / "customer_product_graph.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Network graph saved inside outputs/visualizations/.")


# =====================================================
# 6. DEGREE CENTRALITY AND PAGERANK
# =====================================================

def calculate_centrality(G):

    print("\n" + "=" * 55)
    print("CENTRALITY ANALYSIS")
    print("=" * 55)

    degree_centrality = nx.degree_centrality(G)

    pagerank = nx.pagerank(
        G,
        alpha=0.85,
        weight="weight"
    )

    results = []

    for node, attr in G.nodes(data=True):

        results.append({

            "Node": node,
            "Node_Type": attr["node_type"],
            "Degree": G.degree(node),
            "Degree_Centrality": degree_centrality[node],
            "PageRank": pagerank[node],
            "Product_Name": attr.get("product_name", "")

        })

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values(
        "PageRank",
        ascending=False
    )

    result_df.to_csv(
        OUTPUT / "centrality_results.csv",
        index=False
    )

    # Top products by customer connections
    product_results = result_df[
        result_df["Node_Type"] == "product"
    ].copy()

    product_results = product_results.sort_values(
        "Degree",
        ascending=False
    )

    print("\nTOP 10 PRODUCTS BY CUSTOMER CONNECTIONS")

    print(
        product_results[
            [
                "Node",
                "Product_Name",
                "Degree",
                "Degree_Centrality"
            ]
        ].head(10).to_string(index=False)
    )

    # Centrality visualization
    top = product_results.head(15)

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=top,
        x="Degree_Centrality",
        y="Product_Name"
    )

    plt.title("Top Products by Degree Centrality")
    plt.xlabel("Degree Centrality")
    plt.ylabel("Product")

    plt.tight_layout()

    plt.savefig(
        VISUALIZATION_OUTPUT / "degree_centrality.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTOP 10 NODES BY PAGERANK")

    print(
        result_df[
            ["Node", "Node_Type", "PageRank"]
        ].head(10).to_string(index=False)
    )

    return result_df


# =====================================================
# 7. LOUVAIN COMMUNITY DETECTION
# =====================================================

def detect_communities(G):

    print("\n" + "=" * 55)
    print("COMMUNITY DETECTION")
    print("=" * 55)

    communities = nx.community.louvain_communities(
        G,
        weight="weight",
        resolution=1,
        seed=42
    )

    membership = {}

    for community_id, community in enumerate(
        communities,
        start=1
    ):

        for node in community:
            membership[node] = community_id

    results = []

    for node, attr in G.nodes(data=True):

        results.append({

            "Node": node,
            "Node_Type": attr["node_type"],
            "Community": membership[node],
            "Product_Name": attr.get("product_name", "")

        })

    community_df = pd.DataFrame(results)

    community_df.to_csv(
        OUTPUT / "community_membership.csv",
        index=False
    )

    # Community summary
    summary = (
        community_df.groupby("Community")
        .agg(
            total_nodes=("Node", "count"),

            customers=(
                "Node_Type",
                lambda x: (x == "customer").sum()
            ),

            products=(
                "Node_Type",
                lambda x: (x == "product").sum()
            )
        )
        .sort_values(
            "total_nodes",
            ascending=False
        )
    )

    summary.to_csv(
        OUTPUT / "community_summary.csv"
    )

    print("\nCOMMUNITY SUMMARY")
    print(summary.head(10))

    print(
        "\nTotal communities detected:",
        community_df["Community"].nunique()
    )

    return community_df


# =====================================================
# 8. GENERATE BUSINESS INSIGHTS
# =====================================================

def generate_insights(
    df,
    G,
    centrality_df,
    community_df
):

    products = centrality_df[
        centrality_df["Node_Type"] == "product"
    ].sort_values(
        "Degree",
        ascending=False
    )

    customers = centrality_df[
        centrality_df["Node_Type"] == "customer"
    ].sort_values(
        "Degree",
        ascending=False
    )

    lines = [

        "CUSTOMER-PRODUCT NETWORK ANALYSIS",

        "=" * 55,

        f"Cleaned transactions: {len(df):,}",

        f"Unique customers: {df['CustomerID'].nunique():,}",

        f"Unique products: {df['StockCode'].nunique():,}",

        f"Unique invoices: {df['InvoiceNo'].nunique():,}",

        f"Total revenue: {df['Revenue'].sum():,.2f}",

        f"Graph nodes: {G.number_of_nodes():,}",

        f"Graph edges: {G.number_of_edges():,}",

        "",

        "TOP 5 PRODUCTS BY CUSTOMER CONNECTIONS:"

    ]

    for row in products.head(5).itertuples():

        lines.append(
            f"{row.Node}: {row.Product_Name} "
            f"({row.Degree} connected customers)"
        )

    lines.extend([
        "",
        "TOP 5 CUSTOMERS BY DISTINCT PRODUCTS:"
    ])

    for row in customers.head(5).itertuples():

        lines.append(
            f"{row.Node}: {row.Degree} connected products"
        )

    lines.extend([

        "",

        "COMMUNITY ANALYSIS",

        f"Total communities detected: "
        f"{community_df['Community'].nunique()}",

        "Communities contain both customer and product nodes.",

        "",

        "INTERPRETATION",

        "Degree identifies nodes with more direct connections.",

        "PageRank estimates node importance in the network.",

        "Louvain identifies groups of densely connected nodes."

    ])

    report = "\n".join(lines)

    with open(
        OUTPUT / "business_insights.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("\n" + "-" * 55)
    print("BUSINESS INSIGHTS")
    print("-" * 55)

    print(report)


# =====================================================
# 9. MAIN EXECUTION
# =====================================================

def main():

    print("\n")
    print("-" * 60)
    print("CUSTOMER-PRODUCT NETWORK ANALYSIS PROJECT")
    print("-" * 60)

    # Step 1: Load cleaned dataset
    df = load_data()

    # Step 2: Perform exploratory data analysis
    perform_eda(df)

    # Step 3: Build customer-product network
    G = build_graph(df)

    # Step 4: Visualize network
    visualize_graph(G)

    # Step 5: Calculate centrality and PageRank
    centrality_df = calculate_centrality(G)

    # Step 6: Detect communities
    community_df = detect_communities(G)

    # Step 7: Generate business insights
    generate_insights(
        df,
        G,
        centrality_df,
        community_df
    )

    print("\n" + "-" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("CSV and TXT files saved inside outputs/")
    print("PNG visualizations saved inside outputs/visualizations/")
    print("-" * 60)


if __name__ == "__main__":
    main()
