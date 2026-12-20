# Credit Card Customer Segmentation (K-Means)

An unsupervised machine learning project that segments 10,127 credit card customers into groups with K-means clustering, so a credit card company can apply different business strategies to different types of customers instead of treating everyone the same way.

## Dataset

`customer_segmentation.csv`: 10,127 customers with demographic and behavioural features and no missing values.

| Column | Type | Description |
|---|---|---|
| `customer_id` | int | Unique customer identifier |
| `age` | int | Customer age |
| `gender` | string | M / F |
| `dependent_count` | int | Number of dependents |
| `education_level` | string | Uneducated to Doctorate |
| `marital_status` | string | Single / Married / Divorced / Unknown |
| `estimated_income` | int | Estimated annual income |
| `months_on_book` | int | Months as a customer |
| `total_relationship_count` | int | Number of products held |
| `months_inactive_12_mon` | int | Months inactive in the last 12 months |
| `credit_limit` | float | Credit card limit |
| `total_trans_amount` | int | Total transaction amount |
| `total_trans_count` | int | Total number of transactions |
| `avg_utilization_ratio` | float | Average credit utilisation ratio |

## Methodology

1. **Exploratory analysis:** correlation heatmap, distributions and categorical breakdowns.
2. **Feature engineering:** `gender` binary encoded (M = 1, F = 0), `education_level` ordinal encoded (Uneducated = 0 to Doctorate = 5) and `marital_status` one-hot encoded, since it has no natural order.
3. **Scaling:** `StandardScaler`, because K-means is distance-based.
4. **Choosing K:** elbow curve of inertia for K = 1 to 10, which led to **K = 6**.
5. **Cluster analysis:** mean values per cluster, scatter plots of correlated features and categorical distributions.

K-means uses a fixed random seed (`random_state=42`), so the cluster numbers below are reproducible.

## Cluster profiles

| Cluster | Customers | Key characteristics | Business insight |
|---|---|---|---|
| **1** | 2,826 (largest) | Mostly women; mostly married; low income; low limit; high utilisation | Budget-constrained; be careful with additional credit offers |
| **2** | 908 | Mostly men; high credit limit; high transaction amount and count; low utilisation | High spenders who could be encouraged to spend more |
| **3** | 729 (smallest) | Mixed gender; moderate limit and utilisation; marital status unknown | Missing marital data; worth collecting more information |
| **4** | 1,444 | Mostly married; older; long-time customers; low limit; high utilisation | Loyal older customers; reward with limit increases |
| **5** | 1,771 | Mostly men; single or married; high income; highest limit; rarely uses the card | Inactive high earners; target with activation campaigns |
| **6** | 2,449 | Mostly women; 100% single; low income; low limit; high utilisation | A small limit increase could build loyalty |

## Key findings

- **Cluster 5** (high income, high limit, low usage) is the clearest missed revenue opportunity, and activation campaigns could increase card spend.
- **Credit limit and income** are strongly positively correlated, while **utilisation ratio and credit limit** are negatively correlated.
- **Categorical features** (marital status and gender) clearly separate some clusters, so demographic data adds value beyond spending behaviour alone.
- The elbow curve showed diminishing returns beyond **6 clusters**, balancing detail with interpretability.

## How to run

Run `Credit_Card_Customer_Segmentation_Notebook.ipynb` with `customer_segmentation.csv` in the same folder. It was last run with pandas 2.3 and scikit-learn 1.x.

## Tech stack

Python, pandas, NumPy, scikit-learn (StandardScaler, KMeans), seaborn, matplotlib.
