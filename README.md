# Instacart Product Co-Purchase Network Analysis

## What this project is about

Most market basket analysis projects stop at listing rules like "people who buy bread also buy butter." That's useful, but it's just a long list — hard to actually look at and get a feel for what's going on.

I wanted to go a bit further. Instead of just listing rules, I turned the product relationships into a network graph and used a clustering algorithm (Louvain community detection) to find groups of products that get bought together as a set. The idea was to see if there are shopping patterns hiding in the data that Instacart's own product categories don't really show.

**The question I was trying to answer:** beyond simple pairs like "bread + butter," are there bigger, more specific shopping patterns in this data — and if so, what could a store actually do with that information?

## Dataset

I used the Instacart Market Basket Analysis dataset from Kaggle — it's real, anonymized grocery order data from Instacart. The full dataset has over 3 million orders, but I worked with a sample of around 10,000 orders to keep things manageable while building and testing the pipeline.

The data comes as five separate CSV files that link together — orders, the products in each order, and lookup tables for product names, aisles, and departments. I had to merge these before I could do anything with them.

## How I approached it

1. **Loaded and merged the data** — joined the five tables together into one usable table
2. **Did some basic exploring** — checked for missing values, looked at how many items people typically buy per order, which products show up most often
3. **Cleaned the data** — removed duplicates and, more importantly, removed a handful of products that were bought so often (like bananas) that they were drowning out every other pattern
4. **Built a basket matrix** — reshaped the data so each row is an order and each column is a product, marked 1 or 0
5. **Ran the Apriori algorithm** — found combinations of products that show up together more than you'd expect by chance
6. **Built a graph** — turned the strongest product relationships into a network, where each product is a node and a connection means they're often bought together
7. **Grouped the graph into clusters** — used Louvain community detection to automatically find groups of products that cluster together
8. **Checked if the clusters made sense** — compared them against Instacart's actual department labels
9. **Wrote up what I found** — turned the clusters into plain findings and thought about what a store could actually do with each one
10. **Built a dashboard** — wrapped the whole thing in Streamlit so it's interactive instead of just code in a notebook

## A problem I ran into (and how I fixed it)

The first time I ran this, almost every cluster came back as just "produce." At first I thought something was broken, but after checking what was actually happening, I realized a few products — bananas especially — were bought so often that they created weak, meaningless connections to almost everything else. It was basically noise drowning out the real patterns.

The fix was to remove the top 15 or so most common products before running the analysis, along with products that were bought too rarely to mean anything statistically. Once I did that, the clusters actually started looking different from each other and telling a real story.

I also spent time tuning a couple of settings rather than just going with defaults — how "common" something needs to be to count as a pattern (support), and how aggressively the clustering splits things apart (resolution). I checked what happened at a few different values before settling on numbers that gave results detailed enough to be interesting, but not so detailed that everything became noise.

## What I found

**Recipe-based baskets** — one cluster was basically a taco/fajita shopping list: chicken breast, cilantro, jalapeños, garlic, onion, tomato, avocado. Not a random mix — this is clearly people cooking a specific type of meal. A store could use this for bundle deals or a "shop this recipe" feature.

**A bell pepper cluster** — all four bell pepper colors bought together, likely for stir-fry or just people liking a mix. Could be sold as a pre-packaged "rainbow pepper" pack.

**A herbs and greens cluster** — kale, celery, parsley, mint, thyme, basil, broccoli. Looks like people making soup or juicing.

**Organic-loyal customers** — a couple of clusters showed people buying organic versions of things across totally different categories (organic fruit AND organic milk AND organic snacks), suggesting some customers just prefer organic everywhere, not product by product. Useful for a loyalty program rather than one-off organic promotions.

**Flavor variety patterns** — a bunch of smaller clusters were just different flavors of the same product — like six yogurt flavors or six sparkling water flavors bought in the same order. People seem to like buying a mix of flavors rather than one flavor repeatedly. Could support variety multi-packs.

I also built a simple lookup — pick any product and see what it's most strongly connected to. For example, hummus is most strongly linked to pita chips, then a bunch of organic produce items, which lines up with the "healthy snacking" pattern found in the clusters too.

## The dashboard

I wrapped everything into a Streamlit app so it's not just static code:
- Sliders to adjust the filtering and clustering settings live
- A way to pick one cluster at a time and see a clean graph of just that group (the full graph with everything in it is way too messy to read, so I kept that as an optional, collapsed section)
- A "recipe suggester" — you pick a few items like you're building a cart, and it tells you which shopping pattern you're matching and suggests what else to add
- A simple product lookup tool

## Tools I used

pandas, mlxtend (for Apriori and association rules), networkx (for the graph and clustering), matplotlib (for plots), streamlit (for the dashboard)

## A quick glossary, since these terms come up a lot

- **Support** — how often a combination shows up overall
- **Confidence** — if someone buys A, how often do they also buy B
- **Lift** — whether A and B are actually related, or just both individually popular (lift of 1 means no real relationship, higher means a genuine connection)
- **Resolution** — a setting that controls how many, and how small, the clusters end up being

## What this is missing / what I'd do with more time

This only shows correlation — it tells you what's bought together, not why, and it doesn't prove that acting on any of this (like running a bundle promotion) would actually work. That would need a real test, like an A/B experiment.

I also only used a sample of the data, not the full 3 million+ orders, so the patterns might shift a bit at full scale. And some of the settings (support, lift, resolution) needed manual tuning — I tried to be upfront about that rather than pretend there's one "correct" number, which is part of why the dashboard has those as adjustable sliders instead of hardcoded.

With more time, I'd want to run this on the full dataset, check if these patterns change by season or day of the week, and maybe connect it to a proper marketing/promotion model to actually test if these bundle ideas increase sales.

## Files in this repo

```
basket_analysis.ipynb            - the full notebook, all the steps
basket_analysis_dashboard.py     - the Streamlit app
product_network.png              - the overall graph (dense, just for reference)
cluster_0.png, cluster_1.png...  - individual cluster graphs, easier to read
README.md
```

## Running it yourself

Grab the Instacart dataset from Kaggle (search "Instacart Market Basket Analysis") and drop the CSV files in the project folder. Then:

```bash
pip install streamlit pandas networkx matplotlib mlxtend python-louvain
python -m streamlit run basket_analysis_dashboard.py
```
