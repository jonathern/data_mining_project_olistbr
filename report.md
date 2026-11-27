# Mining the Olist Brazilian E-Commerce Dataset: Co-Purchase Patterns, Seller Segmentation, Anomalous Orders and Delivery-Time Prediction

## Abstract

This report analyses the public Olist Brazilian e-commerce dataset (99,441 orders, September 2016 – October 2018) to answer four business questions:

1. Which product categories are purchased together?
2. How can sellers be segmented by sales and service behaviour?
3. Which orders merit operational review?
4. Can late delivery, and the number of days to delivery, be predicted at purchase time?

A documented preparation pipeline fixed several silent data-quality problems before the analysis, including untranslated categories, 261,831 duplicated geolocation rows and multiple reviews per order. Fixing them changed downstream results measurably.

**Market basket.** Cross-category purchasing is rare: 0.76% of orders and 2.35% of customers. Within this minority, coherent "home", "baby/kids", "tech" and "beauty" clusters emerge. For example, `bed_bath_table` + `home_confort` has a lift of 3.04, conditional on a multi-category basket.

**Seller segmentation.** K-means on nine sales and service features finds five segments. Top sellers are 25% of sellers but generate 79% of revenue. The cluster structure is weak (silhouette ≤ 0.21), so segments are best read as a pragmatic typology rather than natural groups.

**Unusual orders.** A hybrid of twelve transparent rules and an Isolation Forest builds a review queue of 2,821 orders (2.9%). Model-flagged orders have markedly worse customer reviews (2.82 vs 4.17), which supports the validity of the detector.

**Delivery prediction.** A gradient-boosting regressor predicts delivery time with a mean absolute error of 3.64 days on a temporally held-out test set, against 4.64 days for the best simple baseline and 12.67 days for Olist's own estimate. Scoring lateness as "predicted minus promised days" reaches ROC AUC 0.772, outperforming a dedicated classifier (0.703).

Recommendations are scaled to the strength of the evidence, and every pattern-based intervention is framed as a hypothesis to be tested.

The repository is [available online here](https://github.com/jonathern/data_mining_project_olistbr).


## 1. Introduction

### 1.1 Context

Olist is a Brazilian marketplace integrator: small and medium-sized merchants list products through Olist, and the products are sold on large Brazilian marketplaces. The company published an anonymised sample of its orders (Olist, 2018). The data covers the whole order life cycle: purchase, payment, seller hand-over to the carrier, delivery, and the customer's review.

### 1.2 Research questions

| # | Question | Data-mining task |
|---|---|---|
| RQ1 | Which product categories are frequently purchased together, and how can this increase sales? | Association analysis (market basket) |
| RQ2 | How can sellers be segmented by sales and service characteristics, and how can Olist retain each segment? | Unsupervised clustering |
| RQ3 | Which orders are unusual enough to merit operational review, and why? | Anomaly detection |
| RQ4 | Can we predict, at purchase time, whether an order will be late and how many days it will take? | Supervised classification and regression |

All analyses are implemented in a single executable notebook, `notebooks/Notebook.ipynb`. Every number reported here is produced by that notebook.



## 2. Data: structure and limitations

### 2.1 Structure

The dataset is relational and consists of nine tables (Table 1). `orders` is the hub. It links to customers, order items (and through them to products and sellers), payments and reviews. Geolocation links through 5-digit zip-code prefixes.

**Table 1 – Source tables**

| Table | Rows | Key | Content |
|---|---|---|---|
| `orders` | 99,441 | `order_id` | Status and five life-cycle timestamps (purchase, approval, carrier hand-over, delivery, estimated delivery) |
| `order_items` | 112,650 | `order_id` + `order_item_id` | One row per item, with price, freight and seller |
| `order_payments` | 103,886 | `order_id` + `payment_sequential` | Payment type, installments and value; an order may combine several payments |
| `order_reviews` | 99,224 | none (see §3) | 1–5 score and optional comment |
| `customers` | 99,441 | `customer_id` | Zip prefix, city, state |
| `sellers` | 3,095 | `seller_id` | Zip prefix, city, state |
| `products` | 32,951 | `product_id` | Category, listing descriptors, weight and dimensions |
| `geolocation` | 1,000,163 | none | Latitude and longitude per zip prefix (many points per prefix) |
| `product_category_name_translation` | 71 | category | Portuguese → English category names |

### 2.2 Limitations of the dataset

The following limitations shape what can and cannot be concluded:

1. **Incomplete coverage at both ends.** Orders span 2016-09-04 to 2018-10-17, but only January 2017 – August 2018 is complete. 2016 has a few hundred orders and no orders at all in November, and September–October 2018 has only a handful of orders. The delivery-prediction analysis therefore restricts itself to orders from January 2017 onwards.
2. **`customer_id` is not a customer.** A new `customer_id` is generated for each order (99,441 ids for 99,441 orders). The person is identified by `customer_unique_id` (96,096 values), and only 3.1% of people ordered more than once. Customer-level behaviour is therefore thin.
3. **It is a sample, not the full business.** The data is a non-random, anonymised extract, so absolute volumes and revenue should not be extrapolated to Olist as a whole.
4. **Survivorship in delivery data.** Delivery durations exist only for orders that were delivered. Analyses of delivery time therefore exclude lost or stuck orders by construction (§5.3 treats them separately).
5. **Coarse geography.** Locations are known only at zip-prefix level, so distances are approximate (city scale).
6. **No margin, traffic or marketing data.** Revenue is measured as item price (plus freight where stated). Profitability, conversion and the causal effect of interventions cannot be estimated.



## 3. Data preparation

### 3.1 Approach

Each table was profiled for key uniqueness, duplicates, missing values, invalid values and consistency across tables. A problem was corrected only when the correction could be justified from the data itself or from domain logic. Otherwise it was retained and flagged.

Missing values were classified following Little and Rubin (2019):

- **structural**: the value cannot exist, e.g. a delivery date for a canceled order;
- **ignorable for the analysis**: e.g. missing optional review comments;
- **informative**: e.g. products whose whole catalogue description is missing.

The treatment depended on this classification. Table 2 summarises the decisions.

**Table 2 – Data preparation decisions**

| Table | Issue found | Decision | Justification |
|---|---|---|---|
| Category translation | 2 categories (13 products) not translated | Added the translations manually | A plain merge leaves them blank, and they were then wrongly deleted as "uncategorised" |
| `products` | 610 products (1.9%) with no category *and* no descriptors; 1,603 items, 1.32% of revenue | Kept as category `unknown`; descriptors imputed with the median; indicator `product_info_missing` added | Dropping them biases revenue, seller and order totals; the indicator keeps the imputation visible to models |
| `products` | 2 products with no size; 4 with weight 0 g | 0 g treated as missing; imputed with the category median | 0 g is physically impossible; size depends strongly on category |
| `products` | Misspelled columns (`lenght`) | Renamed | Clarity and fewer coding errors |
| `orders`, `order_items`, `order_reviews` | Dates stored as text | Converted to `datetime` | Needed for durations and time series |
| `orders` | Missing life-cycle dates | Kept in `orders`; excluded from the analytical table | Structural: they follow order status (canceled and unavailable orders never ship) |
| `orders` | 1,359 carrier hand-overs before approval, 166 before purchase, 23 deliveries before hand-over | Kept and flagged in RQ3 | Operational or recording issues worth review; deleting them would hide a finding |
| `geolocation` | 261,831 exact duplicate rows; 42 points outside Brazil | Removed (738,299 rows remain) | Duplicates bias per-prefix averages; outside points are geocoding errors that create impossible distances |
| `order_reviews` | 547 orders with several reviews; 814 repeated `review_id`s | Kept the most recent review per order | One score per order, reflecting the final opinion; a repeated `review_id` across orders is legitimate (one review for a multi-order purchase) |
| `order_payments` | 2 payments with 0 installments | Set to 1 | Every payment has at least one installment |
| `order_items` | Strong right skew (median price R$75, max R$6,735) | Kept; log-transformed only inside scale-sensitive methods | Extreme values are real products, not errors |

### 3.2 The analytical table

The analytical table `orders_products` joins orders, items and products with inner joins. Orders without items (775, all unavailable or canceled-type) sold nothing and drop out naturally. Rows without a complete approval to carrier to delivery timeline (2,470 items, 2.19%) were then removed. Almost all of them belong to orders that never arrived (shipped 1,185, canceled 535, invoiced 359, processing 357).

The missing-timeline rate was compared across categories to check that this exclusion does not distort the category mix. The highest rates come from very small categories, where one order moves the percentage a lot (e.g. `fashion_childrens_clothes`, 1 of 8 items). A few larger categories reach 5–6% (`construction_tools_safety` and `art`, 12 items each), against 2.2% overall. In absolute terms these are a handful of items, so the exclusion barely changes the category mix.

The final table has **110,180 item rows, 96,461 orders, 93,342 customers, 2,970 sellers and 32,210 products**, with no remaining missing values.

### 3.3 Effect of the preparation choices

Two preparation choices have a visible effect on later results, and both are checked in the notebook:

- **Overpayments.** A sensitivity check in the *Unusual Orders* section recomputes the order totals as if uncategorised items had been dropped, as a naive cleaning would do. The rule "overpaid without installment interest" would then flag **32** orders instead of **3**. The other 29 are artifacts: dropping items lowers the computed order total below the amount actually paid.
- **Impossible distances.** After the 42 out-of-country coordinates are removed, the rule for customer–seller distances larger than Brazil flags **no** orders. It is kept as a safeguard for new data.



## 4. Exploratory findings that inform the analyses

- **Order status.** 97.02% of orders are `delivered`; the rest are shipped (1.11%), canceled (0.63%), unavailable (0.61%) or still in progress.
- **Growth and seasonality.** The orders-per-month chart shows activity growing through 2017 to a plateau in 2018, with a Black Friday peak in November 2017.
- **Single-item baskets.** 90.1% of orders contain a single item. This limits order-level association mining (RQ1).
- **Geographic concentration.** Customers, and sellers even more so, are concentrated in São Paulo state (SP). Many orders therefore travel long distances to the North and North-East, which affects freight and delivery time (RQ2, RQ4).
- **Polarised reviews.** 57.8% of reviews are 5 stars and 11.5% are 1 star. 58.7% have no comment. Review score is used throughout as an *external* indicator of customer experience.
- **Lateness comes in waves.** The share of orders delivered after the estimated date varies from 1.4% (June 2018) to 21.4% (March 2018), with peaks in November 2017 and February–March 2018. This non-stationarity is central to RQ4.



## 5. Methods and results

### 5.1 RQ1 – Product categories purchased together

#### Method

Association analysis (Agrawal, Imieliński & Swami, 1993; Agrawal & Srikant, 1994) was applied at **category** level, since products are too sparse to co-occur. For each pair of categories A and B the following were computed (Brin et al., 1997):

- **support**: the share of baskets containing both A and B;
- **confidence**: P(B | A);
- **lift**: support(A, B) / (support(A) · support(B)).

Lift is symmetric and corrects for the popularity of each category. This matters because support and confidence alone favour large categories (Tan, Kumar & Srivastava, 2004).

Two basket definitions were used:

1. **Order baskets:** distinct categories within one order.
2. **Customer baskets:** distinct categories bought by one `customer_unique_id` across all of their orders. This captures sequential cross-category purchasing, which matters because single-item orders dominate.

The `unknown` category was excluded, since it is not a real category.

**Design decision: conditional lift.** Because ~99% of baskets contain one category, lift computed over *all* baskets is below 1 for almost every pair. In a one-category basket, buying A mechanically excludes B, so this says nothing about affinity. Support, confidence and lift were therefore computed **conditional on multi-category baskets**, answering: *"among customers who buy across categories, which categories go together more than chance?"* This is a deliberate reframing and should be read as such. Minimum pair counts of 5 (order level) and 10 (customer level) avoid reporting coincidences.

#### Results

- **How common cross-category buying is.** 724 of 95,130 orders (0.76%) and 2,161 of 92,083 customers (2.35%) bought more than one category. At order level, 36 pairs occur at least five times.
- **Most frequent pair.** `bed_bath_table` + `furniture_decor` occurs for 152 customers and 70 orders (lift 1.24).
- **Strongest associations** are shown in Table 3.

**Table 3 – Strongest customer-level associations (≥ 10 customers, lift > 1)**

| Category A | Category B | Customers | Conf. A -> B | Conf. B -> A | Lift |
|---|---|---|---|---|---|
| bed_bath_table | home_confort | 54 | 10.3% | 74.0% | 3.04 |
| construction_tools_lights | furniture_decor | 18 | 60.0% | 3.6% | 2.58 |
| baby | cool_stuff | 31 | 18.2% | 19.6% | 2.49 |
| baby | toys | 27 | 15.9% | 15.7% | 2.00 |
| garden_tools | home_construction | 10 | 5.1% | 17.9% | 1.98 |
| computers_accessories | telephony | 20 | 10.1% | 16.5% | 1.80 |
| health_beauty | perfumery | 26 | 9.9% | 20.8% | 1.72 |
| stationery | toys | 13 | 13.4% | 7.6% | 1.68 |

The pairs form interpretable clusters:

- **home furnishing:** bedding, decor, comfort and construction. `housewares` and `garden_tools` are often bought with `furniture_decor`, but with lift below 1 (0.83 and 0.95), so those pairs are frequent only because the categories are popular, not true affinities;
- **baby and kids:** baby, toys, cool stuff, stationery;
- **tech:** computers, telephony, electronics;
- **beauty:** health & beauty, perfumery.

The same top pairs appear at both order and customer level. For example, `bed_bath_table` + `home_confort` has lift 3.16 by order and 3.04 by customer, which supports their stability. At order level, the highest lift is `health_beauty` + `perfumery` (4.77), but it rests on only 12 orders.

**Basket value.** Orders containing more than one category have higher average product value: R$211.5 vs R$136.4, with a median of R$165.9 vs R$85.5. They also contain more items (2.43 vs 1.13). This comparison includes the `unknown` category, so it counts 781 multi-category orders. It is **descriptive**: customers who buy several categories may simply be different customers, so it does not show that inducing a second category would raise spend by the same amount.

#### Interpretation and recommendations

The patterns support targeted, low-cost interventions:

1. **"Customers also bought" recommendations.** Rank candidate categories by confidence, e.g. suggest bedding on `home_confort` pages, where B->A confidence is 74%.
2. **Themed bundles,** such as bedroom sets or baby gift kits.
3. **Free-shipping thresholds** combined with suggestions from complementary categories, which also spread the freight cost.
4. **Post-purchase campaigns** that exploit sequential, customer-level affinities.

These are hypotheses. Pair counts are small (10–152 customers), so recommendations should be piloted with A/B tests before scaling.



### 5.2 RQ2 – Seller segmentation

#### Method

Each seller with at least one delivered order (n = 2,970) was described by:

- **Sales features:** revenue, number of orders, average item price, freight as a share of revenue, number of categories, days since last sale (recency).
- **Service features:** mean handling time (approval -> carrier hand-over), late-delivery rate, average review score.

Nine of these features were used for clustering. Heavily skewed variables (revenue, orders, price, categories) were log-transformed, and outliers were capped (freight ratio ≤ 1, handling ≤ 15 days). All features were then standardised.

These steps address the known assumptions of k-means (Lloyd, 1982): it minimises within-cluster squared Euclidean distance, so it is sensitive to scale and outliers and favours compact, similarly sized clusters. k-means++ initialisation (Arthur & Vassilvitskii, 2007) with 10 restarts and a fixed seed made the results reproducible.

The number of clusters was assessed for k = 2–8 with the elbow method and the silhouette coefficient (Rousseeuw, 1987). Clusters were **named by rules applied to their profiles**, e.g. the cluster with the highest median revenue is "Top sellers". This makes the labels independent of arbitrary cluster numbering.

#### Choice of k – a critical note

The silhouette coefficient is low for every k: 0.195, **0.209**, 0.189, 0.187, 0.176, 0.174 and 0.166 for k = 2–8.

- By Kaufman and Rousseeuw's (1990) rule of thumb, values ≤ 0.25 indicate *no substantial* cluster structure.
- The statistical optimum is k = 3, but k = 5 was chosen. The loss in silhouette is small (0.022), and k = 5 separates two operationally distinct groups that k = 3 merges: dormant sellers and poor-service sellers.

The segments should therefore be interpreted as a **useful typology imposed on a continuum**, not as natural groups. The two-dimensional PCA projection explains 51.7% of the variance (30.8% + 20.9%) and shows overlapping, not separated, clouds, consistent with this reading.

#### Results

**Table 4 – Seller segments (k = 5)**

| Segment | Sellers | % sellers | % revenue | Median orders | Median avg. price | Median freight ratio | Handling (days) | Late rate | Review | Median recency (days) |
|---|---|---|---|---|---|---|---|---|---|---|
| Top sellers | 742 | 25.0 | 79.0 | 56.5 | R$99 | 0.20 | 2.9 | 8% | 4.09 | 13 |
| Core mid-size | 1,134 | 38.2 | 16.8 | 6 | R$135 | 0.16 | 2.2 | 6% | 4.27 | 30 |
| Low-ticket | 535 | 18.0 | 0.9 | 3 | R$33 | 0.49 | 2.5 | 4% | 4.30 | 59 |
| Poor-service | 135 | 4.5 | 1.2 | 2 | R$118 | 0.19 | 12.3 | 68% | 2.65 | 218 |
| Dormant | 424 | 14.3 | 2.0 | 2 | R$96 | 0.18 | 4.6 | 2% | 4.23 | 405 |

Revenue is highly concentrated: a quarter of sellers produce 79% of revenue. Service problems are concentrated in a small segment (4.5% of sellers) that is slow, mostly late and poorly reviewed, and that has largely stopped selling. The low-ticket segment's freight ratio of ~0.5 means shipping costs about half the item price, a structural barrier to conversion.

#### Recommendations

| Segment | Positioning | Proposed actions |
|---|---|---|
| Top sellers | Protect and grow | Key-account management, volume-based fees, logistics partnerships, early-warning alerts on rising late rates |
| Core mid-size | Develop | Visibility tools, catalogue coaching, growth tiers |
| Low-ticket | Fix freight economics | Subsidised or flat-rate shipping for light items, bundles and multi-item incentives |
| Poor-service | Enforce standards, with support | Service-level agreements, coaching, managed logistics; ranking penalties only if performance does not improve |
| Dormant | Selective win-back | A structured 90-day onboarding programme to prevent early churn |

Overall, Olist should present itself as a growth partner offering tiered services rather than a uniform channel.

Two caveats apply:

- Most poor-service and dormant sellers have **two orders** (median), so their service metrics rest on very few observations (see §7 on fairness).
- The data ends in August 2018, so recency is right-censored: recent entrants look less established than they are.



### 5.3 RQ3 – Unusual orders that merit operational review

#### Method

Anomaly detection lacks ground-truth labels, so two complementary approaches were combined (Chandola, Banerjee & Kumar, 2009):

1. **Twelve business rules** in three families, each with an explicit justification that a reviewer can act on:
   - **data integrity**, e.g. delivered before carrier pickup, payment mismatch;
   - **logistics**, e.g. delivered > 30 days after the estimate, hand-over > 20 days;
   - **financial risk**, e.g. freight > item value and > R$50, top-0.1% order value, ≥ 5 payments.
2. **Isolation Forest** (Liu, Ting & Zhou, 2008), 300 trees, applied to 14 value, logistics and payment features with skewed variables log-transformed. It scores how easily an order is isolated by random splits, so it catches unusual *combinations* that no single rule covers. `contamination` was set to 1%.

Each model-flagged order is explained by listing the features beyond the 1st or 99th percentile. When none is extreme, it is explained as an "unusual combination". Payment gaps of R$1 or less were treated as rounding noise.

The two sources feed a **priority score**. Data-integrity and logistics rules count 2 each, financial rules 1, an Isolation Forest flag 2, and a 1–2-star review adds 1. Orders are ranked by this score, with the isolation score breaking ties.

#### Validation

Without labels, validity was assessed with an external indicator *not used by the detector*: the review score.

- Orders flagged by the Isolation Forest average **2.82 stars**, against 4.17 for other orders.
- Orders flagged by the logistics rules average 2.03 (severe delay) and 2.50 (slow hand-over), against an overall average of 4.16.

This supports the claim that the flags identify genuinely problematic orders rather than statistical noise. Conversely, "carrier before approval" orders have normal reviews (4.36). This shows that rule is a process or credit-risk issue, not a customer-experience one.

#### Results

Of 96,455 delivered orders, 2,101 (2.18%) trigger at least one rule and 965 are flagged by the Isolation Forest, of which 245 are also rule-flagged. The final review queue holds **2,821 orders (2.9%)**.

**Table 5 – Rule flags (delivered orders)**

| Family | Rule | Orders | Avg. review |
|---|---|---|---|
| Data integrity | Handed to carrier > 1 day before approval | 453 | 4.36 |
| | Delivered before carrier pickup | 23 | 2.78 |
| | Underpaid / overpaid without installments / no payment | 17 / 3 / 1 | 3.65 / 3.00 / 1.00 |
| | Distance larger than Brazil | 0 (after cleaning) | – |
| Logistics | Seller hand-over > 20 days | 620 | 2.50 |
| | Delivered > 30 days late | 360 | 2.03 |
| | Approval > 7 days | 68 | 3.59 |
| Financial | Freight > item value and > R$50 | 375 | 3.87 |
| | ≥ 5 payments | 163 | 4.11 |
| | Top 0.1% order value | 96 | 3.96 |

The full `orders` table was also checked for orders that never completed delivery:

- **1,728 open orders** (shipped, invoiced, processing…) are more than 30 days past their estimated delivery date. These are probably lost or stuck and need customer contact and refunds.
- **75 orders** were canceled after carrier hand-over, so their returns and refunds should be verified.
- **14 orders** have contradictory status and date combinations.

#### Interpretation

The queue is actionable because every entry carries a written justification. Proposed routing:

- **Data-integrity flags**: engineering and finance, to fix the data feeds or reconcile payments.
- **Logistics flags**: the seller and carrier, and repeat offenders into the poor-service programme from RQ2.
- **Financial flags**: a light-touch fraud or pricing check.

Thresholds are judgement calls to be agreed with operations. The 1% contamination parameter fixes the *queue size*, not a true anomaly rate.



### 5.4 RQ4 – Predicting late delivery and delivery time

#### Problem formulation

Two targets were defined for delivered orders from 2017 onwards (n = 96,188; median delivery 10.2 days; 8.1% late):

- **regression:** days from purchase to delivery;
- **classification:** delivered after the estimated delivery date shown to the customer.

To be useful at checkout, the models may only use information **available at purchase time**:

- product attributes, price and freight;
- customer and seller location (state, coordinates, distance, same-state indicator);
- payment;
- purchase date and the promised delivery time;
- the seller's track record.

Later timestamps (approval, hand-over) were excluded to prevent target leakage (Kaufman et al., 2012). The seller's track record (past orders, past late rate, past mean delivery time) was computed with an as-of join that uses only that seller's orders *delivered before* the purchase. This prevents information from the future leaking into training.

#### Validation design

Because lateness is strongly non-stationary (§4), a random split would overstate performance. The data was split **in time** (Hyndman & Athanasopoulos, 2021):

- **training:** purchases before 1 May 2018 (70,836 orders, 8.8% late);
- **test:** May–August 2018 (25,352 orders, 6.2% late).

Both training and test include volatile periods, notably the truckers' strike in late May 2018.

#### Models, baselines and metrics

- **Model.** Histogram-based gradient boosting (Friedman, 2001; Ke et al., 2017), as implemented in scikit-learn (Pedregosa et al., 2011). It handles categorical variables and missing values natively and is insensitive to monotone transformations.
- **Regression variants.**
  - absolute-error loss, which estimates the conditional median and is robust to the long right tail;
  - a quantile model at the 90th percentile (Koenker & Bassett, 1978), giving an "arrives by" date.
- **Classification approaches.**
  - a gradient-boosting classifier with class weights;
  - logistic regression;
  - the regression model reused as a score: predicted minus promised days.
- **Baselines.** Overall median, median per customer state, and Olist's own estimate (regression); the seller's past late rate (classification).
- **Metrics.** MAE, RMSE, R² and % within 3 days (regression). ROC AUC and average precision (classification); average precision is more informative than ROC under class imbalance (Saito & Rehmsmeier, 2015).
- **Diagnostics.** Errors by month, and permutation importance (Breiman, 2001).

#### Results – delivery time

**Table 6 – Regression, test set (May–Aug 2018)**

| Model | MAE (days) | RMSE (days) | R² | Within 3 days |
|---|---|---|---|---|
| Overall training median | 5.28 | 6.87 | −0.09 | 28.5% |
| Median per customer state | 4.64 | 6.22 | 0.11 | 36.7% |
| Olist estimated delivery date | 12.67 | 15.33 | −4.41 | 10.5% |
| **Gradient boosting (median)** | **3.64** | **5.50** | **0.30** | **54.8%** |

The model reduces MAE by 22% relative to the best baseline. It beats Olist's estimate by a wide margin, because that estimate is deliberately padded: on average it promises 21.4 days.

The P90 model shows the commercial value of the regression:

- 92.1% of test orders arrived within its date, with an average promise of **16.6 days**;
- Olist's current estimate achieves 93.8% on-time arrival with a 21.4-day promise.

So delivery promises about five days shorter would sacrifice under two points of reliability.

**Stability over time.** The advantage holds in every test month: MAE of 4.30, 3.68, 3.60 and 2.95 days for May–August, against 12.52, 18.86, 11.36 and 8.14 days for Olist's estimate.

**Drivers.** The most important features, measured as the increase in MAE when the feature is shuffled, are:

1. promised delivery time (+0.21 days), which encodes Olist's route logic;
2. same state (+0.17);
3. the seller's past mean delivery time (+0.13);
4. distance (+0.10);
5. customer state (+0.08).

These features are logistically plausible.

#### Results – late delivery

**Table 7 – Classification, test set (late rate 6.2%)**

| Approach | ROC AUC | Average precision | Precision lift over random |
|---|---|---|---|
| Seller's past late rate | 0.514 | 0.067 | 1.1× |
| Logistic regression | 0.709 | 0.125 | 2.0× |
| Gradient-boosting classifier | 0.703 | 0.120 | 1.9× |
| **Days model: predicted − promised days** | **0.772** | **0.208** | **3.4×** |

Lateness is far harder to predict than duration. Reusing the regression model outperforms both dedicated classifiers. A plausible explanation is that the regression learns from the full, continuous duration signal of all 70,836 training orders, rather than from ~6,200 late labels.

The seller's past late rate is almost uninformative (AUC 0.51). Lateness appears to be driven more by system-wide conditions than by persistent seller traits.

**Sensitivity to the decision threshold** is shown in Table 8. Flagging orders whose predicted duration comes within four days of the promise flags 14.5% of orders and captures 44.5% of late ones, with precision 19.1% (3.1× the base rate). The threshold can be tuned to the cost of an intervention.

**Table 8 – Threshold sensitivity (flag if predicted days ≥ promised days + margin)**

| Margin (days) | % flagged | Precision | Recall | F1 |
|---|---|---|---|---|
| −6 | 24.9 | 0.150 | 0.604 | 0.241 |
| −4 | 14.5 | 0.191 | 0.445 | 0.268 |
| −2 | 7.0 | 0.264 | 0.299 | 0.280 |
| 0 | 2.5 | 0.370 | 0.146 | 0.209 |
| +2 | 0.4 | 0.330 | 0.021 | 0.039 |

AUC by test month ranges from 0.70 to 0.81 (May 0.73, June 0.70, July 0.73, August 0.81), so ranking quality is reasonably stable, even though the monthly late rate varies seven-fold (1.4% to 10.4%).

#### Interpretation and recommendations

1. **Set delivery promises with the duration model,** e.g. the P90 date, rather than the padded estimate. Then measure the effect on conversion and on-time rate through a controlled experiment.
2. **Monitor high-risk orders proactively:** prompt the seller, upgrade the carrier, or inform the customer early.
3. **Retrain regularly and monitor for drift.** The main residual risk is system-wide disruption, which order-level features cannot anticipate.



## 6. Critical evaluation and robustness

### 6.1 Assumptions stated and checked

| Assumption | Where (section) | How it was checked | Outcome |
|---|---|---|---|
| Removing orders with an incomplete timeline does not bias the category mix | §3.2 | Missing-timeline rate by category | Holds, apart from very small categories |
| Category-level co-occurrence is meaningful despite single-item dominance | RQ1 | Compared order-level and customer-level results | Top pairs consistent at both levels |
| Unconditional lift is uninformative when ~99% of baskets have one category | RQ1 | Inspected lift over all baskets | Confirmed (almost all < 1); conditional lift adopted |
| k-means needs comparable scales and limited outliers | RQ2 | Log-transforms, caps, standardisation | Applied |
| Clusters exist in the seller data | RQ2 | Silhouette for k = 2–8 | **Weakly supported** (≤ 0.21); segments treated as a typology |
| Flagged orders are genuinely problematic | RQ3 | External validation with review scores | Supported (2.82 vs 4.17) |
| No target leakage in the prediction features | RQ4 | Purchase-time features only; as-of seller history | Applied by design |
| Performance generalises to future periods | RQ4 | Temporal hold-out, monthly breakdown | Stable over May–August 2018; no evidence beyond the data's end |

### 6.2 Sensitivity analyses performed

- **Number of clusters** (k = 2–8): silhouette and elbow method (§5.2).
- **Alternative modelling approaches and baselines** for both prediction targets (Tables 6–7). Several baselines were outperformed, so the gains are not an artefact of a single comparison.
- **Classification threshold** (Table 8): precision, recall and the share of orders flagged across five margins.
- **Temporal stability:** per-month MAE and AUC over the test period.
- **Data preparation:** recomputing order totals as if uncategorised items had been dropped shows that this naive cleaning would create 29 false "overpaid" alarms (§3.3).
- **Recent-congestion features:** adding the platform-wide late rate and number of deliveries over the previous 30 days, and the number of orders over the previous 7 days, made both tasks worse. MAE rose from 3.64 to 4.96 days and the late-delivery ROC AUC fell from 0.772 to 0.760. A likely explanation is over-fitting to the disruption periods seen in training, so these features were not retained.

### 6.3 Sensitivity analyses not performed (limitations)

- **Association analysis:** the minimum-count thresholds (5 and 10) were not varied systematically, and no significance test was applied to individual lifts. With pair counts of 10–50, some reported lifts may not be robust.
- **Clustering:** stability across random seeds or bootstrap samples was not tested, and no alternative algorithm (e.g. Gaussian mixtures or hierarchical clustering) was compared.
- **Anomaly detection:** the rule thresholds and the contamination rate were set by judgement and not varied. The overlap between rules and the model (245 orders) is reported, but precision against labelled cases is unknown.
- **Prediction:** a single temporal split was used. Rolling-origin evaluation over several cut-off dates would give a distribution of performance (Hyndman & Athanasopoulos, 2021). Hyperparameters were left at sensible defaults with early stopping rather than tuned.
- **Causality:** none of the analyses establishes cause and effect. The higher value of multi-category baskets, and the link between delays and poor reviews, are associations.



## 7. Responsible application

- **Privacy.** The data is anonymised by the publisher. Nothing in this analysis attempts re-identification. Customers are described only in aggregate or by zip prefix. Any deployment on live data falls under Brazil's General Data Protection Law (LGPD, Lei nº 13.709/2018).
- **Fairness to sellers.** Segment membership and anomaly flags must not trigger automatic sanctions. Many sellers have only two orders, so a single late delivery produces a 50% late rate. Penalties should require a minimum sample size, human review and a chance to respond. Root causes may lie with carriers or regions rather than the seller.
- **Customer-facing predictions.** Shorter delivery promises improve the experience only if they are kept. The P90 model should be introduced through a controlled experiment, with on-time performance monitored by region. Regions served from far away could otherwise systematically receive less reliable promises.
- **Proportionate recommendations.** The strength of each recommendation is matched to its evidence:
  - delivery-time prediction is robust and ready for piloting;
  - the anomaly queue is a decision-support tool for human reviewers;
  - co-purchase patterns and seller segments are hypotheses to test.



## 8. Reproducibility

- **Code.** All steps are in `notebooks/Notebook.ipynb`, in execution order: data loading → data exploration and preparation (with a decision table) → market basket → seller segmentation → unusual orders (including a preparation sensitivity check) → delivery prediction (including the congestion-feature sensitivity check). Each step is followed by a markdown cell that justifies it and interprets the outputs.
- **Data.** Downloaded programmatically with `kagglehub` (`olistbr/brazilian-ecommerce`) into `data/raw/`.
- **Environment.** Python 3.11.9, pandas 3.1.1, NumPy 2.4.6, scikit-learn 1.9.1, seaborn 0.13.2, matplotlib 3.11.2, DuckDB 2.0.1, kagglehub 1.0.3.
- **Determinism.** All stochastic components (k-means, Isolation Forest, gradient boosting, sampling, permutation importance) use `random_state = 42`.
- **Traceable preparation.** Every transformation of the raw tables happens in visible notebook cells and is summarised in Table 2. Nothing is changed in the raw files.
- **Dependencies.** All package versions are pinned in `requirements.txt`; the environment can be recreated with `pip install -r requirements.txt` (see `readme.md`).



## 9. Conclusion

Careful preparation was a precondition for valid findings. Several defects were silent, meaning they produced no error but changed the results: missing translations, duplicated coordinates, and the dropping of uncategorised products. Across the four questions, the evidence differs in strength:

- **Delivery time** can be predicted substantially better than both simple baselines and Olist's own estimate. The resulting models support shorter, still-reliable delivery promises and proactive monitoring of late-risk orders.
- **Unusual orders** can be detected in an explainable way, and the flags are externally validated by customer reviews.
- **Seller segments** are commercially meaningful, with heavy revenue concentration and a small poor-service group, but rest on weak cluster structure.
- **Co-purchase patterns** form coherent clusters, but involve only a small minority of customers.

The overarching lesson for Olist is that **logistics reliability links all four analyses**:

- late deliveries drive poor reviews;
- poor-service sellers form a distinct group;
- delivery time is the most predictable quantity in the data.

Investment in delivery promises and seller logistics is therefore the best-supported lever. Cross-selling and seller programmes are promising but should be validated experimentally.


## References

Agrawal, R., Imieliński, T., & Swami, A. (1993). Mining association rules between sets of items in large databases. In *Proceedings of the 1993 ACM SIGMOD International Conference on Management of Data* (pp. 207–216). ACM.

Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. In *Proceedings of the 20th International Conference on Very Large Data Bases (VLDB)* (pp. 487–499).

Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. In *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms* (pp. 1027–1035).

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.

Brin, S., Motwani, R., Ullman, J. D., & Tsur, S. (1997). Dynamic itemset counting and implication rules for market basket data. In *Proceedings of the 1997 ACM SIGMOD International Conference on Management of Data* (pp. 255–264). ACM.

Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection: A survey. *ACM Computing Surveys, 41*(3), Article 15.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232.

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts.

Kaufman, L., & Rousseeuw, P. J. (1990). *Finding groups in data: An introduction to cluster analysis*. Wiley.

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30*.

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50.

Little, R. J. A., & Rubin, D. B. (2019). *Statistical analysis with missing data* (3rd ed.). Wiley.

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *Proceedings of the 2008 IEEE International Conference on Data Mining* (pp. 413–422). IEEE.

Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory, 28*(2), 129–137.

Olist. (2018). *Brazilian e-commerce public dataset by Olist* [Data set]. Kaggle. <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432.

Tan, P.-N., Kumar, V., & Srivastava, J. (2004). Selecting the right objective measure for association analysis. *Information Systems, 29*(4), 293–313.


## Appendix A – Notebook map

| Report section | Notebook section | Main outputs |
|---|---|---|
| §2–4 | *Data exploration and preparation* | Table overview, missing-value and consistency checks, orders-per-month and status plots, state distributions, price/freight histograms, missing-timeline-by-category plot, preparation summary table |
| §5.1 | *Product categories frequently purchased together* | Pair tables (order and customer level), top-pairs bar charts (count, lift), co-occurrence heatmap, basket-value comparison |
| §5.2 | *Sellers Segmentation* | Elbow and silhouette plots with values per k, segment profile table, revenue-share bar chart, z-score heatmap, PCA scatter |
| §5.3 | *Unusual Orders* | Rule summary, preparation sensitivity check, Isolation Forest diagnostics, prioritised review queue, rule-count and review-distribution plots, delay-vs-freight scatter, stuck-order checks |
| §5.4 | *Delivery Arrival Delays Prediction* | Monthly late rate and promised-vs-actual plots and table, regression and classification result tables, threshold table, ROC and PR curves, predicted-vs-actual hexbin, MAE by month, permutation importance, monthly stability and importance tables, congestion-feature sensitivity check, example predictions |
