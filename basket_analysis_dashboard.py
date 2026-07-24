

import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from networkx.algorithms.community import louvain_communities

st.set_page_config(page_title="Basket Analysis Dashboard", layout="wide")

# ----------------------------------------------------------------------
# SIDEBAR — all the tunable parameters you experimented with in the notebook
# ----------------------------------------------------------------------
st.sidebar.header("⚙️ Pipeline Settings")
sample_size = st.sidebar.slider("Number of orders to sample", 2000, 50000, 10000, step=1000)
top_n_remove = st.sidebar.slider("Remove top N hyper-common products", 0, 40, 15)
min_orders_threshold = st.sidebar.slider(
    "Min orders per product (removes rare long-tail items)", 0, 200, 50, step=10
)
min_support = st.sidebar.slider("Min support (Apriori)", 0.0005, 0.02, 0.001, step=0.0005, format="%.4f")
min_lift = st.sidebar.slider("Min lift (rule strength)", 1.0, 3.0, 1.5, step=0.1)
resolution = st.sidebar.slider("Louvain resolution (cluster granularity)", 0.5, 4.0, 2.5, step=0.1)

st.sidebar.caption(
    "Defaults reflect the tuned parameters from experimentation: "
    "min_support=0.001 (balances rule count vs. memory/noise), "
    "resolution=2.5 (splits large vague clusters into interpretable sub-clusters)."
)

st.title("🛒 Instacart Product Co-Purchase Network")
st.caption("Data → Basket Matrix → Apriori Rules → Graph → Community Detection")


# ----------------------------------------------------------------------
# DATA LOADING (cached so it only runs once, not on every slider move)
# ----------------------------------------------------------------------
@st.cache_data
def load_raw_data():
    orders = pd.read_csv("orders.csv")
    products = pd.read_csv("products.csv")
    aisles = pd.read_csv("aisles.csv")
    departments = pd.read_csv("departments.csv")
    return orders, products, aisles, departments


@st.cache_data
def load_order_products(sample_order_ids):
    chunks = pd.read_csv("order_products__prior.csv", chunksize=1_000_000)
    filtered = pd.concat([c[c["order_id"].isin(sample_order_ids)] for c in chunks])
    return filtered


try:
    orders, products, aisles, departments = load_raw_data()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Place all 5 Instacart CSVs in this folder.")
    st.stop()

sample_order_ids = orders["order_id"].drop_duplicates().sample(sample_size, random_state=42)
order_products = load_order_products(sample_order_ids)

# merge in readable names
df = order_products.merge(products, on="product_id")
df = df.merge(aisles, on="aisle_id")
df = df.merge(departments, on="department_id")


# ----------------------------------------------------------------------
# FILTER OUT HYPER-COMMON PRODUCTS
# ----------------------------------------------------------------------
product_counts = df["product_name"].value_counts()
very_common = product_counts.head(top_n_remove).index.tolist()
df_filtered = df[~df["product_name"].isin(very_common)]

# Also drop rare long-tail products — without this, the product count can reach
# tens of thousands of columns and Apriori runs out of memory (MemoryError).
frequent_enough = product_counts[product_counts >= min_orders_threshold].index
df_filtered = df_filtered[df_filtered["product_name"].isin(frequent_enough)]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Orders sampled", f"{sample_size:,}")
col2.metric("Rows before filtering", f"{len(df):,}")
col3.metric("Rows after filtering", f"{len(df_filtered):,}")
col4.metric("Unique products kept", f"{df_filtered['product_name'].nunique():,}")

with st.expander("👀 See which products were removed as 'hyper-common'"):
    st.write(list(very_common))


# ----------------------------------------------------------------------
# BUILD BASKET MATRIX + APRIORI + RULES (cached on the tunable params)
# ----------------------------------------------------------------------
@st.cache_data
def build_rules(df_filtered, min_support, min_lift):
    basket = (
        df_filtered.groupby(["order_id", "product_name"])
        .size()
        .unstack(fill_value=0)
    )
    # bool dtype is required by mlxtend (int/float triggers a deprecation warning
    # and is slower); low_memory=True avoids building one giant array at once,
    # which is what caused the original MemoryError on the unfiltered product set.
    basket = (basket > 0).astype(bool)

    if basket.shape[1] > 5000:
        st.warning(
            f"⚠️ {basket.shape[1]:,} unique products — this may run slowly or hit a "
            "memory error. Try raising 'Min orders per product' in the sidebar."
        )

    frequent_itemsets = apriori(
        basket, min_support=min_support, use_colnames=True, low_memory=True
    )
    if frequent_itemsets.empty:
        return basket, pd.DataFrame()

    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)
    rules = rules.sort_values("lift", ascending=False)
    return basket, rules


basket, rules = build_rules(df_filtered, min_support, min_lift)

if rules.empty:
    st.warning("No rules found with these settings — try lowering min_support or min_lift in the sidebar.")
    st.stop()

st.subheader(f"📋 Top Association Rules ({len(rules)} found)")
display_rules = rules.copy()
display_rules["antecedents"] = display_rules["antecedents"].apply(lambda x: ", ".join(list(x)))
display_rules["consequents"] = display_rules["consequents"].apply(lambda x: ", ".join(list(x)))
st.dataframe(
    display_rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(20),
    use_container_width=True,
)

with st.expander("📎 Multi-item rules (e.g. 'Bread, Milk → Butter') — not used in the graph below"):
    st.caption(
        "The network graph only represents 1-to-1 rules, since a graph edge connects "
        "exactly two nodes. Multi-item rules are real and valid but shown here separately."
    )
    multi_item_rules = rules[
        (rules["antecedents"].apply(len) > 1) | (rules["consequents"].apply(len) > 1)
    ]
    if multi_item_rules.empty:
        st.write("No multi-item rules found at current settings.")
    else:
        display_multi = multi_item_rules.copy()
        display_multi["antecedents"] = display_multi["antecedents"].apply(lambda x: ", ".join(x))
        display_multi["consequents"] = display_multi["consequents"].apply(lambda x: ", ".join(x))
        st.dataframe(
            display_multi[["antecedents", "consequents", "support", "confidence", "lift"]]
            .sort_values("lift", ascending=False)
            .head(10),
            use_container_width=True,
        )


# ----------------------------------------------------------------------
# BUILD GRAPH + COMMUNITY DETECTION
# ----------------------------------------------------------------------
G = nx.Graph()
for _, row in rules.iterrows():
    if len(row["antecedents"]) == 1 and len(row["consequents"]) == 1:
        a = list(row["antecedents"])[0]
        c = list(row["consequents"])[0]
        G.add_edge(a, c, weight=row["lift"])

communities = louvain_communities(G, weight="weight", resolution=resolution, seed=42)

CLUSTER_NAMES = {
    1: "🌮 Mexican-Inspired Cooking",
    6: "🥬 Fresh Herbs & Greens (Soup/Juicing)",
    7: "🫑 Rainbow Bell Pepper Mix",
    0: "🍎 Organic Fruit & Dairy Staples",
    3: "🥕 Organic Healthy Snacking",
}

def get_cluster_name(idx):
    return CLUSTER_NAMES.get(idx, f"Cluster {idx} (unnamed pattern)")
# --- END OF ADDED BLOCK ---

st.subheader(f"🕸️ Network Overview — {G.number_of_nodes()} products, {G.number_of_edges()} connections, {len(communities)} clusters")


# --- Main visual: pick one cluster, see a clean, readable subgraph ---
cluster_options = {f"Cluster {i} ({len(g)} products)": i for i, g in enumerate(communities)}
selected_label = st.selectbox("Pick a cluster to visualize:", list(cluster_options.keys()))
selected_idx = cluster_options[selected_label]
selected_nodes = list(communities[selected_idx])

subG = G.subgraph(selected_nodes)

fig, ax = plt.subplots(figsize=(8, 6))
pos_sub = nx.spring_layout(subG, seed=42, k=1.0)
nx.draw(
    subG, pos_sub, with_labels=True, node_color="lightgreen",
    node_size=800, font_size=8, edge_color="gray", width=1.5, ax=ax
)
ax.set_title(selected_label)
st.pyplot(fig)

cluster_df = df_filtered[df_filtered["product_name"].isin(selected_nodes)]
st.write("**Department mix:**")
st.dataframe(cluster_df["department"].value_counts(normalize=True).head(5).rename("share"))

# --- Optional: full messy graph, hidden by default, unlabeled ---
with st.expander("🕸️ See the full network graph (dense — for reference only)"):
    st.caption("This overview is dense by design — use the cluster picker above for a readable view.")
    fig_full, ax_full = plt.subplots(figsize=(16, 12))
    pos_full = nx.spring_layout(G, seed=42, k=1.2, iterations=100)
    community_map = {node: i for i, group in enumerate(communities) for node in group}
    node_colors = [community_map.get(node, -1) for node in G.nodes()]
    nx.draw(
        G, pos_full, node_color=node_colors, cmap=plt.cm.tab20,
        with_labels=False, node_size=100, edge_color="lightgray",
        width=0.3, alpha=0.7, ax=ax_full
    )
    st.pyplot(fig_full)


    # ----------------------------------------------------------------------
# RECIPE SUGGESTER — simulate a cart, get "complete the recipe" suggestions

# ----------------------------------------------------------------------

st.subheader("🧑‍🍳 Recipe Suggester")
st.caption("Add a few items to your cart and see what else people typically buy alongside them.")
st.caption("Cluster names are based on the default tuned parameters — moving sliders may reshuffle cluster numbers.")
all_products = sorted(G.nodes())
cart = st.multiselect("What's in your cart so far?", all_products)

if cart:
    cluster_membership = {}
    for i, group in enumerate(communities):
        for product in group:
            cluster_membership[product] = i

    cart_clusters = [cluster_membership[item] for item in cart if item in cluster_membership]

    if not cart_clusters:
        st.info("None of these items were found in the product graph — try different items.")
    else:
        best_cluster_idx = max(set(cart_clusters), key=cart_clusters.count)
        cluster_products = list(communities[best_cluster_idx])

        # --- Show the recipe name ---
        st.success(f"Your cart matches: **{get_cluster_name(best_cluster_idx)}**")

        # --- Rank remaining products by connection strength to cart items ---
        candidates = [p for p in cluster_products if p not in cart]
        scores = []
        for candidate in candidates:
            score = sum(
                G[candidate][item]["weight"]
                for item in cart
                if item in G and G.has_edge(candidate, item)
            )
            if score > 0:
                scores.append((candidate, score))

        scores.sort(key=lambda x: -x[1])

        if scores:
            st.write("**🛒 Consider adding to complete this recipe:**")
            for product, score in scores[:8]:
                st.write(f"- {product}  _(match strength: {score:.2f})_")
        else:
            st.info("No strongly connected items found beyond what's already in your cart.")
else:
    st.write("👆 Add items above to get recipe-style suggestions.")

# ----------------------------------------------------------------------
# CLUSTER BREAKDOWN — department mix + product list per cluster
# ----------------------------------------------------------------------
st.subheader("🔍 Explore Each Cluster")

for i, group in enumerate(communities):
    with st.expander(f"Cluster {i} — {len(group)} products"):
        cluster_df = df_filtered[df_filtered["product_name"].isin(group)]
        dept_breakdown = cluster_df["department"].value_counts(normalize=True).head(5)

        c1, c2 = st.columns([1, 1])
        with c1:
            st.write("**Department mix:**")
            st.dataframe(dept_breakdown.rename("share"))
        with c2:
            st.write("**Products in this cluster:**")
            st.write(list(group))


# ----------------------------------------------------------------------
# PRODUCT LOOKUP — pick a product, see what it's connected to
# ----------------------------------------------------------------------
st.subheader("🔗 Look Up a Product")
product_choice = st.selectbox("Pick a product to see its strongest co-purchase partners:", sorted(G.nodes()))

if product_choice:
    neighbors = sorted(G[product_choice].items(), key=lambda x: -x[1]["weight"])
    st.write(f"Products most frequently bought with **{product_choice}**:")
    for neighbor, attrs in neighbors[:10]:
        st.write(f"- {neighbor}  (lift: {attrs['weight']:.2f})")
