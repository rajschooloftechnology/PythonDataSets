# Supply Chain Risk Prediction Project: Feature Selection Explained

In this project, Feature Selection is performed using a combination of **Mutual Information (`mutual_info_classif`)** and **Domain / Business Knowledge**.

This guide walks through every detail of that process:
- How feature selection was performed
- Which algorithm was used and how the math works
- Why each of the 8 features was selected
- How the Python code works line by line
- Key findings, potential improvements (including data & target leakage), and how to explain this in an interview

> **Key Takeaway**: Out of all numerical columns in the dataset, **8 operational features** were selected as the final input matrix `X`. Understanding *why* and *how* those 8 features were chosen — and what the Decision Tree actually used — is essential.

---

## 1. Feature Selection Approach in the Project

In [Supply_Chain_Risk_Prediction_Complete_Project.ipynb](Supply_Chain_Risk_Prediction_Complete_Project.ipynb), the following code is used to score numerical features:

```python
numeric_cols = [
    c for c in df.select_dtypes(include=[np.number]).columns if c != "risk_encoded"
]
mi_scores = mutual_info_classif(
    df[numeric_cols], df["risk_encoded"], random_state=42
)
mi_series = pd.Series(
    mi_scores, index=numeric_cols
).sort_values(ascending=False)
```

**Purpose**: Measure the predictive information of all numerical features with respect to the encoded target variable `risk_encoded`.  
After inspecting the Mutual Information ranking, **8 business-relevant operational features** were manually selected.

---

## 2. What Is Mutual Information?

**Mutual Information (MI)** is a statistical measure that quantifies how much information an independent feature ($X$) provides about a target variable ($Y$).

In this project:
- **$X$**: All numerical input features
- **$Y$**: `risk_encoded` (`0` = Low Risk, `1` = Moderate Risk, `2` = High Risk)
- **Objective**: Identify which features have the strongest dependency with shipment risk.

### Mathematical Formula

$$
MI(X, Y) = \sum_{x, y} P(x, y) \log \left( \frac{P(x, y)}{P(x) P(y)} \right)
$$

### Intuitive Interpretation
- **$MI = 0$**: The feature and target are statistically independent; the feature provides no additional information about the target.
- **$MI > 0$**: There is a statistical dependency between the feature and the target.
- **Higher $MI$**: The feature generally carries more predictive information about the target.

> **Important**: Unlike linear correlation (Pearson's $r$), Mutual Information captures **both linear and non-linear** dependencies.

---

## 3. Mutual Information Results in the Notebook

Actual top 10 output from the notebook (`Cell 32`):

| Rank | Feature | MI Score |
| :--- | :--- | :---: |
| 1 | `disruption_likelihood_score` | **0.7345** |
| 2 | `fatigue_monitoring_score` | 0.0037 |
| 3 | `vehicle_gps_latitude` | 0.0037 |
| 4 | `weather_condition_severity` | 0.0017 |
| 5 | `eta_variation_hours` | 0.0014 |
| 6 | `delay_probability` | 0.0013 |
| 7 | `supplier_reliability_score` | 0.0004 |
| 8 | `delivery_time_deviation` | 0.0004 |
| 9 | `port_congestion_level` | 0.0001 |
| 10 | `loading_unloading_time` | 0.0000 |

### Highest MI Score
`disruption_likelihood_score = 0.7345`

This indicates that `disruption_likelihood_score` exhibits by far the strongest statistical dependency with the target `risk_encoded` in this dataset.

---

## 4. Detailed Breakdown of the 8 Selected Features

### Feature 1: `traffic_congestion_level`
- **Meaning**: Measures the level of traffic congestion on the road.
- **Illustrative Example** *(not actual dataset rows)*:

| Shipment | Traffic Level | Risk |
| :---: | :---: | :--- |
| A | 1 | Low |
| B | 5 | Moderate |
| C | 9 | High |

- **Why Selected**:
  - Heavy traffic can delay shipment deliveries.
  - Congestion increases overall transit time.
  - High congestion elevates operational shipment risk.
- **Business Logic**: High traffic along a route increases the likelihood of missed delivery windows.
- **Selection Reason**: Chosen for **business relevance** (it did not rank in the top 10 by MI score in the notebook).

---

### Feature 2: `weather_condition_severity`
- **Meaning**: Indicates how severe the weather conditions are along the route.
- **Illustrative Example**:

| Weather Severity | Condition |
| :---: | :--- |
| 1 | Normal |
| 3 | Moderate |
| 5 | Severe |

- **Why Selected**:
  - Heavy rain or fog slows down transportation.
  - Storms can force route closures.
  - Extreme weather leads to unexpected delivery delays.
- **Business Logic**: Severe weather directly affects transit reliability and shipment risk.
- **MI Score**: `0.0017` — measured statistical dependency with `risk_encoded` in this dataset is very small despite strong domain relevance.

---

### Feature 3: `port_congestion_level`
- **Meaning**: Represents the degree of congestion at shipping ports.
- **Illustrative Example**:

| Port Congestion | Situation |
| :---: | :--- |
| 1 | Low congestion |
| 5 | Moderate congestion |
| 9 | High congestion |

- **Why Selected**:
  - Vessel waiting times increase at congested ports.
  - Container loading and unloading operations slow down.
  - Outbound shipment dispatches get delayed.
- **Business Logic**: Port congestion is a major bottleneck in multi-modal and international supply chains.
- **MI Score**: `0.0001` — very low measured predictive information in this specific dataset.

---

### Feature 4: `route_risk_level`
- **Meaning**: Represents the risk rating of the selected transportation route.
- **Illustrative Example**:

| Route Risk | Interpretation |
| :---: | :--- |
| 1 | Safe route |
| 5 | Moderate risk |
| 9 | High risk |

- **Why Selected**:
  - Unsafe or difficult routes negatively impact transit consistency.
  - Poor road infrastructure increases travel uncertainty.
  - Higher exposure to accidents or disruptions.
- **Business Logic**: High-risk routes make shipments more vulnerable to delays and disruptions.
- **Selection Reason**: Selected based on **domain knowledge** (not among the top 10 MI scores).

---

### Feature 5: `disruption_likelihood_score` *(Most Important Feature)*
- **Meaning**: A score representing the likelihood or probability of a supply chain disruption.
- **Why It Matters Most**: This is the single most critical feature in the project. According to the notebook's EDA and Decision Tree rules:

| Score Range | Risk Classification |
| :--- | :--- |
| `<= 0.30` | Low Risk (`0`) |
| `> 0.30` and `<= 0.70` | Moderate Risk (`1`) |
| `> 0.70` | High Risk (`2`) |

- **Why Selected**:
  - Directly captures overall shipment disruption risk.
  - Achieves the highest Mutual Information score (`0.7345`).
  - The final trained Decision Tree classifies all shipments solely using this feature.
- **MI Score**: `0.7345` — indicates a very strong statistical relationship with `risk_encoded`.

---

### Feature 6: `supplier_reliability_score`
- **Meaning**: Measures how reliable a supplier is at fulfilling orders on schedule.
- **Illustrative Example**:

| Reliability Score | Meaning |
| :---: | :--- |
| 1 | Very unreliable |
| 5 | Average |
| 9 | Highly reliable |

- **Why Selected**:
  - Unreliable suppliers often cause upstream delivery delays.
  - Raw material availability can be disrupted.
  - Supplier failures propagate across the entire supply chain.
- **Business Logic**: Lower supplier reliability increases shipment risk.
- **MI Score**: `0.0004` — highlights the difference between domain importance and statistical predictive power in this dataset.

---

### Feature 7: `eta_variation_hours`
- **Meaning**: Represents the variation (in hours) between the Estimated Time of Arrival (ETA) and actual/expected timing.
- **Illustrative Example**:

| ETA Variation | Meaning |
| :---: | :--- |
| `-3 hours` | 3 hours early |
| `0 hours` | On time |
| `+4 hours` | 4 hours late |

- **Why Selected**:
  - Signals uncertainty in delivery schedules.
  - Positive variation directly indicates delays.
  - Large variations serve as an early warning of operational risk.
- **MI Score**: `0.0014` — weak statistical relationship with the target in this dataset.

---

### Feature 8: `fuel_consumption_rate`
- **Meaning**: Measures the rate of fuel consumed by vehicles during transportation.
- **Illustrative Example**:

| Fuel Consumption | Interpretation |
| :--- | :--- |
| Low | Efficient transportation |
| Medium | Normal consumption |
| High | Higher fuel consumption / inefficiency |

- **Why Selected**:
  - Excessive fuel burn can indicate traffic idling, detours, or operational inefficiency.
  - Reflects vehicle health and challenging route conditions.
  - Fuel-related issues can disrupt transit schedules.
- **Selection Reason**: Chosen for **business relevance** (not in the top 10 MI ranking).

---

## 5. Exact Feature Selection Workflow

The step-by-step selection flow used in the notebook:

```mermaid
flowchart TD
    A["Original Dataset (32,065 Records)"] --> B["Identify Numerical Features (all numeric columns except risk_encoded)"]
    B --> C["Compute Mutual Information (mutual_info_classif vs risk_encoded)"]
    C --> D["Select 8 Business-Relevant Operational Features (manual features list)"]
    D --> E["Build Feature Matrix X (8 columns) and Target Vector y (risk_encoded)"]
    E --> F["Stratified Train-Test Split (75% Train / 25% Test)"]
```

---

## 6. Python Implementation Explained Line by Line

### Step 1: Compute Mutual Information

```python
# Identify all numerical columns except target
numeric_cols = [
    c for c in df.select_dtypes(include=[np.number]).columns if c != "risk_encoded"
]

# Calculate Mutual Information
mi_scores = mutual_info_classif(
    df[numeric_cols], df["risk_encoded"], random_state=42
)

# Rank features
mi_series = pd.Series(
    mi_scores, index=numeric_cols
).sort_values(ascending=False)

print(mi_series.head(10))
```

- `df.select_dtypes(include=[np.number]).columns`: Selects all numerical columns in the DataFrame.
- `if c != "risk_encoded"`: Excludes the target column from the candidate input features.
- `mutual_info_classif(...)`: Estimates Mutual Information between each numerical column and `risk_encoded`.
- `random_state=42`: Sets a fixed random seed for reproducible k-NN-based MI estimation.
- `pd.Series(mi_scores, index=numeric_cols)`: Maps each MI score back to its feature name.
- `.sort_values(ascending=False)`: Sorts features from highest to lowest MI score.

### Step 2: Define Feature Matrix `X` and Target `y`

```python
features = [
    "traffic_congestion_level",
    "weather_condition_severity",
    "port_congestion_level",
    "route_risk_level",
    "disruption_likelihood_score",
    "supplier_reliability_score",
    "eta_variation_hours",
    "fuel_consumption_rate",
]
X = df[features]
y = df["risk_encoded"]
```

> **Note**: Mutual Information did **not** automatically filter down to these 8 features. Instead, the developer reviewed the MI scores and manually defined the `features` list using domain knowledge.

---

## 7. Key Observation: Which Features Did the Model Actually Use?

In `Cell 45` of the notebook, the trained Decision Tree reports the following **Feature Importance** scores:

| Feature | Feature Importance |
| :--- | :---: |
| `disruption_likelihood_score` | **1.0000** |
| `traffic_congestion_level` | 0.0000 |
| `port_congestion_level` | 0.0000 |
| `weather_condition_severity` | 0.0000 |
| `route_risk_level` | 0.0000 |
| `supplier_reliability_score` | 0.0000 |
| `eta_variation_hours` | 0.0000 |
| `fuel_consumption_rate` | 0.0000 |

### Key Finding
Even though 8 features were passed into `X`, the final pruned Decision Tree (`max_depth=2`, `3` leaves) relies **exclusively on one feature**: `disruption_likelihood_score`.

Extracted Decision Tree rules from `Cell 45`:

```text
if disruption_likelihood_score <= 0.3000:
    Low Risk (class 0)
elif disruption_likelihood_score <= 0.7001:
    Moderate Risk (class 1)
else:
    High Risk (class 2)
```

---

## 8. Three Important Improvements for Production & Interviews

From a rigorous ML engineering and interview perspective, keep these three points in mind:

### 1. Compute Mutual Information *After* Train-Test Split
In the current notebook, `mutual_info_classif` is computed on the entire dataset before `train_test_split`, and MI uses target labels (`y`).
- **Best Practice**:
  1. Perform the stratified train-test split first.
  2. Compute MI scores using **only `X_train` and `y_train`**.
  3. Evaluate the selected features on the unseen `X_test` set.
- **Why**: Prevents test-label leakage during feature selection.

### 2. Investigate Potential Target Leakage
Notice that the Decision Tree split thresholds (`0.3000` and `0.7001`) align almost exactly with the class boundaries of `disruption_likelihood_score` (`<= 0.30`, `0.30–0.70`, `> 0.70`).
- This strongly suggests `risk_classification` may have been derived directly from `disruption_likelihood_score` when the dataset was constructed (though the exact data-generation formula is not explicitly stated in the notebook).
- If the target was generated from this score, the model is effectively **rediscovering a deterministic labeling rule** rather than forecasting future risk from independent operational signals. Dropping `disruption_likelihood_score` in a secondary experiment would reveal whether the remaining 7 operational features can predict risk on their own.

### 3. Distinguish Feature Selection from Feature Importance

| Aspect | Feature Selection | Feature Importance |
| :--- | :--- | :--- |
| **When Applied** | Before model training | After model training |
| **Method Used Here** | Mutual Information + Domain Knowledge | Decision Tree Gini Importance (`feature_importances_`) |
| **Outcome Here** | 8 features selected for `X` | 1 feature (`disruption_likelihood_score`) has importance `1.0` |
| **Purpose** | Controls input dimensionality and noise | Explains how much each feature contributed to the trained model |

---

## 9. How to Explain This in an Interview

**Question**: *How did you perform feature selection in your Supply Chain Risk Prediction project?*

**Suggested Answer**:
> "I combined statistical analysis using Mutual Information with supply chain domain knowledge. First, I extracted all numerical features from the dataset and excluded the encoded target variable, `risk_encoded`. Then, I applied `mutual_info_classif` to measure the linear and non-linear dependency between each numerical feature and the risk target. After reviewing the MI ranking alongside domain requirements, I selected eight operational features—including traffic congestion, weather severity, port congestion, route risk, disruption likelihood, supplier reliability, ETA variation, and fuel consumption rate—and performed a stratified 75:25 train-test split.
>
> Notably, when inspecting the trained Decision Tree's feature importances, `disruption_likelihood_score` accounted for 100% of the split importance with 99.99% accuracy—which also highlighted an important check for potential target leakage and prompted comparing performance with and without that composite score."

---

**Summary**: Statistical relevance (MI), business relevance (domain selection), and actual model contribution (tree feature importance) are three distinct concepts—understanding how they interact is the key takeaway from this project.
