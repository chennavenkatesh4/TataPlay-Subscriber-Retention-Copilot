# Tata Play Subscriber Retention & Support Copilot

## 1. Overview

The Tata Play Subscriber Retention & Support Copilot is an end-to-end data analytics and AI project designed to address three business challenges:

- Improve trust in subscriber and recharge data through data cleaning and validation.
- Predict subscriber churn and identify revenue at risk.
- Automate customer support using ticket classification, information extraction and policy-based question answering.

The project combines data engineering, SQL analytics, machine learning, customer segmentation, spend prediction, LLM-based ticket processing and Retrieval-Augmented Generation (RAG).

**Important:** All data used in this project is synthetic and fictional. The brand name is used only to frame the business scenario. This project does not contain real Tata Play customer data, policies or pricing.

All monetary values are in Indian Rupees (INR).

### Project Structure

```text
TataPlay-Capstone/
│
├── data/
│   ├── raw/
│   ├── clean/
│   ├── policies/
│   └── tataplay.db
│
├── sql/
│   └── queries.sql
│
├── src/
│   ├── audit_raw.py
│   ├── clean_data.py
│   ├── build_database.py
│   ├── run_queries.py
│   ├── features.py
│   ├── split_data.py
│   ├── leakage_experiment.py
│   ├── preprocessing.py
│   ├── test_preprocessing.py
│   ├── baseline.py
│   ├── logistic_baseline.py
│   ├── decision_tree_baseline.py
│   ├── random_forest_baseline.py
│   ├── tree_depth_experiment.py
│   ├── model_tuning.py
│   ├── threshold_optimization.py
│   ├── test_evaluation.py
│   ├── model_explainability.py
│   ├── segment_customers.py
│   ├── build_segments.py
│   ├── correlation_analysis.py
│   ├── spend_prediction.py
│   ├── lasso_feature_selection.py
│   ├── coefficient_stability.py
│   ├── revenue_at_risk.py
│   ├── ticket_classifier.py
│   ├── ticket_extractor.py
│   ├── rag_assistant.py
│   └── copilot.py
│
├── outputs/
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── segments.csv
│   ├── retention_priority.csv
│   ├── ticket_classification.csv
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   ├── rag_chunk_experiment.csv
│   └── retention_briefs.jsonl
│
├── generate_data.py
├── mock_llm.py
├── llm_client.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 2. Reproduce

All commands should be executed from the project root directory.

### 2.1 Environment Setup

```powershell
python -m venv venv

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

.\venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

Python version used: **3.11.9**

### 2.2 Generate Synthetic Data

```powershell
python generate_data.py
```

Expected generated datasets:

- Subscribers: 2,415 raw records
- Recharges: 13,055 raw records
- Tickets: 150 records
- Policy documents: 5 files

### 2.3 Run Part A

```powershell
python src/audit_raw.py
python src/clean_data.py
python src/build_database.py
python src/run_queries.py
```

### 2.4 Run Part B

```powershell
python src/features.py
python src/split_data.py
python src/leakage_experiment.py
python src/test_preprocessing.py
python src/baseline.py
python src/logistic_baseline.py
python src/decision_tree_baseline.py
python src/random_forest_baseline.py
python src/tree_depth_experiment.py
python src/model_tuning.py
python src/threshold_optimization.py
python src/test_evaluation.py
python src/model_explainability.py
```

### 2.5 Run Part C

```powershell
python src/segment_customers.py
python src/build_segments.py
python src/correlation_analysis.py
python src/spend_prediction.py
python src/lasso_feature_selection.py
python src/coefficient_stability.py
python src/revenue_at_risk.py
```

### 2.6 Run Part D

```powershell
python llm_client.py
python src/ticket_classifier.py
python src/ticket_extractor.py
python src/rag_assistant.py
python src/copilot.py
```

The scripts generate the cleaned datasets, SQLite database, churn model, segmentation results, ticket-processing outputs, policy retrieval evaluations and retention briefs.

---

## 3. Part A — Data Foundation: Audit, Clean, Store, Query

### 3.1 Raw Data Audit

The raw dataset contains duplicate records, inconsistent spellings, missing values, invalid ages and recharge amounts stored as text.

#### Subscribers — Raw Audit

| Metric | Result |
|---|---:|
| Raw rows | 2,415 |
| Exact duplicate rows | 15 |
| Distinct subscriber IDs | 2,400 |
| Blank age values | 99 |
| Invalid ages outside 10–100 | 6 |
| Blank payment modes | 116 |
| Distinct raw city spellings | 22 |
| Distinct auto-renew spellings | 6 |
| Blank next-cycle recharge values | 516 |

#### Subscribers — Column-Level Audit

Dataset shape: **2,415 rows × 17 columns**

| Column | Data Type | Missing Count | Missing Percentage |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

#### Recharges — Raw Audit

| Metric | Result |
|---|---:|
| Raw rows | 13,055 |
| Exact duplicate rows | 60 |
| Distinct recharge IDs | 12,995 |
| Amount values not stored as plain numbers | 366 |
| Distinct raw status spellings | 6 |
| Orphan subscriber records | 10 |

The recharge dataset contains 13,055 rows and 6 columns. No missing values were found in its raw columns.

### 3.2 Data Cleaning

Data cleaning was performed using pandas.

#### Subscriber Cleaning

- Removed exact duplicate records.
- Standardised city names into seven cities.
- Standardised auto-renew values to Yes and No.
- Converted ages outside the 10–100 range into missing values.
- Preserved missing values instead of imputing them.

#### Clean Subscriber Results

| City | Subscriber Count |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |
| **Total** | **2,400** |

#### Auto-Renew Distribution

| Auto-Renew | Count |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

#### Subscriber Quality Checks

| Metric | Result |
|---|---:|
| Clean subscribers | 2,400 |
| Missing age values | 104 |
| Missing payment mode values | 114 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

#### Recharge Cleaning Results

| Metric | Result |
|---|---:|
| Clean recharge records | 12,985 |
| Rebuilt amount values | 364 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Total successful recharge revenue | ₹6,457,573 |

No missing values were imputed in Part A. Imputation is reserved for the Part B modelling pipeline to prevent data leakage.

### 3.3 SQLite Database

Created the SQLite database:

`data/tataplay.db`

The database contains three tables:

| Table | Records |
|---|---:|
| subscribers | 2,400 |
| recharges | 12,985 |
| plans | 6 |

### 3.4 SQL Analysis

Four analytical SQL queries were implemented in `sql/queries.sql`.

#### Q1 — Revenue by Plan

| Plan | Total Revenue (INR) | Average Recharge (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

#### Q2 — Subscribers Who Never Successfully Recharged

Used a LEFT JOIN to identify subscribers without a successful recharge.

**Result: 76 subscribers.**

#### Q3 — Subscriber Revenue Ranking by City

Used SQL window functions:

- RANK()
- DENSE_RANK()
- ROW_NUMBER()

Rank-one subscriber counts:

| City | Rank = 1 Count |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's top four subscribers:

| Subscriber ID | Revenue (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For selecting exactly one top spender per city, ROW_NUMBER() is appropriate because it assigns a unique position to each subscriber. RANK() and DENSE_RANK() retain ties, potentially returning multiple top subscribers.

#### Q4 — Running Recharge Total

Subscriber: `TP00010`

| Recharge Date | Recharge Amount (INR) | Running Total (INR) |
|---|---:|---:|
| 2025-10-15 | 498 | 498 |
| 2025-12-15 | 498 | 996 |
| 2026-01-15 | 498 | 1,494 |
| 2026-02-15 | 498 | 1,992 |
| 2026-03-13 | 498 | 2,490 |

Final running recharge total: **₹2,490**.

### 3.5 Part A Summary

All four SQL queries executed successfully, and the reported results matched the assignment reference checkpoints.

The raw audit, data cleaning, database creation and SQL analysis have been completed.

---

## 4. Part B — Churn Prediction You Can Trust

### 4.1 Problem Framing

The objective is to identify subscribers who are likely to churn so that the retention team can take proactive action.

| Metric | Result |
|---|---:|
| Total subscribers | 2,400 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

- Target variable: `churned`
- Target type: Binary classification.
- Decision owner: Customer retention team.
- Business decision: Identify subscribers who need retention intervention.

Business costs:

| Mistake | Cost |
|---|---:|
| Missed churner | ₹1,200 |
| Unnecessary retention offer | ₹300 |

### 4.2 Feature Engineering

Created recharge-based features using the snapshot date 2026-03-31:

- `n_success_6m`
- `n_failed_6m`
- `recency_days`

Final modelling dataset:

| Metric | Result |
|---|---:|
| Subscribers | 2,400 |
| Numeric features | 12 |
| Categorical features | 4 |
| Missing recency_days | 76 |
| Missing success counts | 0 |
| Missing failed counts | 0 |

The following leakage columns were excluded:

- `closure_request_logged`
- `next_cycle_recharge_inr`

### 4.3 Data Splitting

Used stratified train, validation and test splitting with random state 42.

| Dataset | Records | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

### 4.4 Leakage Experiment

Compared a Random Forest model with and without leakage features.

| Model | Accuracy | Churn F1 |
|---|---:|---:|
| Without leakage | 0.823 | 0.514 |
| With leakage | 0.983 | 0.961 |

The experiment demonstrates that leakage features can produce misleadingly high model performance.

### 4.5 Preprocessing

Implemented a Scikit-learn ColumnTransformer.

**Numeric pipeline:**

- Median imputation.
- StandardScaler.

**Categorical pipeline:**

- Most-frequent imputation.
- OneHotEncoder with `handle_unknown="ignore"`.

Preprocessing was fitted using training data only.

| Metric | Result |
|---|---:|
| Transformed feature count | 31 |
| Training median age | 38.0 |
| Training scaler mean tenure | 22.65 |
| Full dataset mean tenure | 22.46 |
| Missing values after transformation | 0 |

### 4.6 Baseline Models and Overfitting

| Model | Validation Accuracy | Validation F1 |
|---|---:|---:|
| Majority-class baseline | 0.785 | 0.000 |
| Logistic Regression | 0.833 | 0.560 |
| Decision Tree | 0.750 | 0.459 |
| Random Forest | 0.823 | 0.514 |

Decision Tree and Random Forest achieved 1.000 training accuracy, indicating overfitting.

#### Decision Tree Depth Experiment

| Depth | Training Accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The best validation F1 was 0.545 at depth 6.

As tree depth increases, training accuracy increases, but validation performance does not continuously improve. This indicates overfitting at higher depths.

### 4.7 Hyperparameter Tuning

Used StratifiedKFold with five folds and GridSearchCV, optimizing F1-score.

**Logistic Regression**

- Parameter tested: C = {0.01, 0.1, 1, 10, 100}
- Best parameter: C = 100
- Mean CV F1: 0.507
- CV F1 standard deviation: 0.035

**Random Forest**

Parameters tested:

- n_estimators = {50, 100, 150}
- max_depth = {3, 4, 5, 6, 8}
- max_features = {3, 4, 5}

Best parameters:

- n_estimators = 100
- max_depth = 8
- max_features = 5
- Mean CV F1: 0.439
- CV F1 standard deviation: 0.061

The tuning process evaluated 250 model fits across both algorithms.

### 4.8 Business Cost and Threshold Optimization

Tested classification thresholds from 0.10 to 0.90 using validation data.

| Model | Best Threshold | False Negatives | False Positives | Validation Business Cost |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 19 | 112 | ₹56,400 |
| Random Forest | 0.30 | 27 | 69 | ₹53,100 |

Random Forest was selected because it achieved the lowest validation business cost.

### 4.9 Final Test Evaluation

The selected thresholds were evaluated on the untouched test dataset.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Threshold | 0.20 | 0.30 |
| TN | 275 | 310 |
| FP | 102 | 67 |
| FN | 17 | 29 |
| TP | 86 | 74 |
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1-score | 0.591 | 0.607 |
| Test Business Cost | ₹51,000 | ₹54,900 |

Random Forest satisfies the required test acceptance criteria:

- Business cost ≤ ₹74,160.
- Recall ≥ 0.55.
- F1-score ≥ 0.50.

The model selection was based on validation cost, not test performance. Although Logistic Regression achieved a lower test business cost, Random Forest remains the selected model because it had the lowest validation business cost.

### 4.10 Model Explainability

Top five Random Forest feature importances:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | support_calls_90d | 0.196122 |
| 2 | recency_days | 0.090646 |
| 3 | tenure_months | 0.081846 |
| 4 | n_success_6m | 0.078591 |
| 5 | hd_hours_per_week | 0.066802 |

Important Logistic Regression coefficients:

| Feature | Coefficient |
|---|---:|
| auto_renew_Yes | -1.323716 |
| support_calls_90d | +1.074682 |
| city_Kolkata | -0.567716 |
| payment_mode_NetBanking | -0.527773 |
| tenure_months | -0.511159 |

Positive coefficients are associated with higher churn odds, while negative coefficients are associated with lower churn odds, holding other features constant.

### 4.11 Model Persistence and Predictions

Saved the selected Random Forest pipeline:

`outputs/churn_model.joblib`

Verified that predictions from the reloaded model were identical to the original model predictions.

Generated:

`outputs/test_scores.csv`

The file contains 480 test records with the following columns:

- `subscriber_id`
- `churn_probability`
- `churned` (predicted churn class)

### 4.12 Part B Summary

Part B's churn prediction pipeline has been implemented and evaluated.

Completed activities include feature engineering, leakage testing, preprocessing, baseline model comparison, hyperparameter tuning, business-cost threshold optimization, final test evaluation, model explainability and model persistence.

---

## 5. Part C — Segments, Spend Model and Revenue at Risk

### 5.1 Customer Segmentation

K-means clustering was applied to group subscribers based on their behaviour and customer characteristics.

The following K values were evaluated:

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.22 | 0.420 |
| 3 | 2812.96 | 0.346 |
| 4 | 2193.93 | 0.340 |
| 5 | 1781.09 | 0.343 |
| 6 | 1502.48 | 0.344 |
| 7 | 1292.83 | 0.364 |
| 8 | 1191.42 | 0.336 |

**Selected K = 4**

K=4 was selected to balance clustering quality and business interpretability.

### 5.2 Segment Profiles

| Segment ID | Segment Name | Subscribers | Average Tenure (Months) | Weekly Viewing Hours | Average Monthly Recharge (INR) | Churn Rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Regular Subscribers | 593 | 23.583 | 7.077 | 301.325 | 22.4% |
| 1 | Regular Subscribers | 543 | 34.162 | 22.239 | 559.727 | 13.4% |
| 2 | Premium | 480 | 34.202 | 33.639 | 942.323 | 10.6% |
| 3 | At-Risk | 784 | 6.316 | 14.851 | 513.508 | 32.8% |

The At-Risk segment has the highest churn rate at 32.8%, while the Premium segment has the lowest at 10.6%.

### 5.3 New Subscriber Assignment

A hypothetical subscriber was evaluated:

- Tenure: 4 months
- Weekly viewing hours: 15
- Monthly recharge: INR 520

For K=4, the nearest segment was Segment 3 (At-Risk), with a distance of approximately 0.153.

The manually calculated nearest-centroid assignment agreed with the K-means prediction.

### 5.4 Correlation Analysis

The strongest feature correlations were:

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week – hd_hours_per_week | 0.979 |
| hours_watched_per_week – sports_hours_per_week | 0.947 |
| hours_watched_per_week – channels_watched | 0.938 |
| hd_hours_per_week – sports_hours_per_week | 0.927 |
| hd_hours_per_week – channels_watched | 0.921 |
| sports_hours_per_week – channels_watched | 0.891 |

These strong positive correlations indicate multicollinearity among viewing-related features.

### 5.5 Monthly Spend Prediction

The modelling dataset contained 1,886 active subscribers.

| Dataset | Records |
|---|---:|
| Training | 1,508 |
| Testing | 378 |

Three regression approaches were evaluated:

| Model | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|
| Linear Regression | 0.9930 | 20.16 | 24.70 |
| Ridge Regression | 0.9930 | 20.16 | 24.70 |
| Lasso Regression | 0.9930 | 20.11 | 24.65 |

Lasso achieved the lowest test MAE and RMSE among the evaluated models.

### 5.6 Lasso Feature Selection

The selected Lasso model produced zero coefficients for:

- tenure_months
- hours_watched_per_week
- channels_watched

Other coefficients included:

| Feature | Coefficient |
|---|---:|
| monthly_recharge_inr | 269.59998919 |
| hd_hours_per_week | 30.98026111 |
| sports_hours_per_week | 23.86718783 |
| support_calls_90d | -0.93092584 |

### 5.7 Coefficient Stability

The coefficient stability experiment compared Linear Regression and Ridge Regression across five training subsamples.

| Model | Population Standard Deviation of Viewing-Hours Coefficient |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression (alpha=30) | 0.8955 |

Ridge Regression produced a substantially smaller coefficient variation, indicating greater stability when features are correlated.

### 5.8 Revenue at Risk

The churn model and spend prediction model were combined to calculate:

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

The 15 highest-risk subscribers were saved to:

`outputs/retention_priority.csv`

| Metric | Result |
|---|---:|
| Priority subscribers | 15 |
| Total revenue at risk | INR 8,716.53 |
| Actual churners in priority list | 15 |

**Evaluation note:** This priority list is built from test-set subscribers whose outcomes are already known. It illustrates the ranking method and is not a forward-looking evaluation.

### 5.9 Part C Summary

Part C completed customer segmentation, segment profiling, new-subscriber assignment, correlation analysis, spend prediction, Lasso feature selection, coefficient stability analysis and revenue-at-risk ranking.

Generated outputs:

- `outputs/segments.csv`
- `outputs/retention_priority.csv`

---

## 6. Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

Part D implements the language-model side of the Subscriber Retention & Support Copilot.

It includes:

1. Reliable LLM client.
2. Ticket classification.
3. Structured ticket extraction.
4. Policy question answering using RAG.
5. Retention brief generation.

All LLM tasks use the supplied offline `mock_llm.py`.

### 6.1 Reliable LLM Client

Implemented `llm_client.py` with the function:

`call_llm(messages, temperature=0.0, max_tokens=300)`

The client supports:

- Authorization and Content-Type headers.
- Request payload containing model, messages, temperature and max_tokens.
- Offline mock LLM requests by default.
- HTTP status-code validation.
- Exponential backoff for HTTP 429 responses.
- Clear errors for HTTP 400, 401 and 404.
- Detection of responses stopped because of the token limit.
- Optional live endpoint configuration through environment variables.

The default model identifier is `openai/gpt-4o-mini`.

#### Client Validation

| Test | Result |
|---|---|
| Missing Authorization header | HTTP 401 |
| Incorrect endpoint | HTTP 404 |
| Very small max_tokens | finish_reason = length |
| Model asked for name without conversation history | I do not know your name. |
| Model given earlier conversation history | Your name is Asha. |
| 30 successful simple calls after retry | 30 |
| Total mock POST calls | 33 |
| Recovered rate-limit responses | 3 |

The model does not retain conversation memory automatically. Earlier conversation context must be passed in the messages list.

The client uses the offline mock by default. Optional live mode reads the API key from an environment variable and does not store credentials in source code.

### 6.2 Ticket Classification

Implemented `src/ticket_classifier.py`.

The ticket classification pipeline uses prompt engineering and few-shot examples to classify customer support tickets into:

- billing
- signal
- plan_change
- cancellation

Three prompting approaches were evaluated:

| Prompt Approach | Valid Outputs | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 0/146 | 0 | 0% |
| Zero-shot | 146/146 | 123 | 84.25% |
| Few-shot | 146/146 | 142 | 97.26% |

Few-shot prompting achieved the best classification accuracy.

Four classification errors remained:

| Ticket ID | Actual Category | Predicted Category |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

These errors involve overlapping customer intents.

Few-shot examples substantially improved classification consistency compared with weak and zero-shot prompts.

Generated output:

`outputs/ticket_classification.csv`

### 6.3 Structured Ticket Extraction

Implemented `src/ticket_extractor.py`.

Pydantic validation was used to extract structured information from support tickets.

The `TicketRecord` schema includes:

| Field | Type |
|---|---|
| subscriber_id | Optional string |
| category | Literal category |
| urgency | Integer from 1 to 5 |
| wants_refund | Boolean |

The permitted categories are:

- billing
- signal
- plan_change
- cancellation
- other

The extraction pipeline validates model output and retries invalid responses up to two additional times.

#### Extraction Results

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| First-attempt valid records | 118 |
| Valid after retries | 28 |
| Manual review records | 4 |
| Final valid records | 146 |
| Invalid JSON records | 16 |
| Invalid urgency values | 6 |
| Invalid category values | 10 |
| Schema errors | 16 |
| First-attempt failures | 32 |
| Rate-limit retries | 23 |
| Records with wants_refund = true | 31 |
| Missing subscriber IDs | 75 |

The extraction pipeline combines structured output parsing, Pydantic validation and retry handling.

Generated output:

`outputs/ticket_extractions.jsonl`

### 6.4 Policy Question Answering Using RAG

Implemented `src/rag_assistant.py`.

The RAG assistant retrieves relevant policy chunks and supplies them as context to the LLM.

Five fictional policy documents were used:

1. `cancellation_policy.txt`
2. `plan_change_policy.txt`
3. `recharge_and_refund_policy.txt`
4. `retention_offers_policy.txt`
5. `technical_support_policy.txt`

#### Chunking Experiment

The default chunking configuration was:

- Chunk size: 400 characters
- Overlap: 60 characters
- Total chunks: 13

An alternative configuration was also evaluated.

| Chunk Size | Overlap | Total Chunks | Top-1 Retrieval | Top-3 Retrieval |
|---:|---:|---:|---:|---:|
| 400 | 60 | 13 | 11/12 | 11/12 |
| 200 | 30 | 25 | 10/12 | 11/12 |

#### Retrieval Evaluation

The policy evaluation contained:

- 12 answerable questions.
- 4 unanswerable questions.

Results:

| Method | Correct Retrieval |
|---|---:|
| Keyword baseline | 9/12 |
| RAG Top-1 | 11/12 |
| RAG Top-3 | 12/12 |

The average answerable-query similarity score was approximately 0.2102.

The minimum was 0.113 and the maximum was 0.3382.

For unanswerable questions, similarity scores were:

| Question | Similarity |
|---|---:|
| Cricket question | 0 |
| Recipe question | 0 |
| Student discount | 0.1693 |
| International roaming | 0.1736 |

The overlap between answerable and unanswerable similarity scores means that a single retrieval threshold cannot perfectly separate all supported and unsupported questions.

The evaluation recorded 8 grounded answers and 3 fallbacks among the 4 unanswerable questions.

#### Embedding Implementation

The environment experienced PyTorch and ONNX runtime DLL issues.

To keep the project executable, a TF-IDF-based embedding implementation was used with ChromaDB.

This provides lexical similarity-based retrieval rather than true transformer-based semantic embeddings. It is documented as a technical limitation.

Generated outputs:

- `outputs/rag_eval.csv`
- `outputs/rag_chunk_experiment.csv`

### 6.5 Retention Copilot

Implemented `src/copilot.py`.

The Retention Copilot integrates:

- Part A: SQLite subscriber and recharge database.
- Part B: Saved Random Forest churn model.
- Part C: Customer segments and retention priority list.
- Part D: Policy retrieval and validated LLM responses.

The system generates one retention brief for every subscriber in the top-15 revenue-at-risk list.

#### Processing Workflow

1. Read the top 15 subscriber IDs from `outputs/retention_priority.csv`.
2. Retrieve tenure and failed recharge counts from SQLite using SQL.
3. Build the subscriber feature row using the shared Part B feature-building function.
4. Load the saved churn model and recalculate churn probability.
5. Compare the recalculated probability with the saved priority-list probability to four decimal places.
6. Assign a risk band.
7. Retrieve the subscriber segment.
8. Retrieve the top three relevant policy chunks.
9. Construct the retention brief prompt.
10. Validate the LLM response using Pydantic.
11. Check subscriber ID, risk band and policy source.
12. Save the validated result in JSONL format.

#### Risk Band Rules

| Risk Band | Churn Probability |
|---|---|
| High | >= 0.40 |
| Medium | >= 0.20 and < 0.40 |
| Low | < 0.20 |

#### Retention Action Rules

| Condition | Recommended Action |
|---|---|
| High risk and failed recharges >= 3 | Auto-renew setup call and 7-day grace extension |
| High risk and tenure >= 12 months | 15% loyalty discount |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer; continue monitoring |

The recommendations are grounded in the fictional retention policy document.

#### Retention Copilot Results

| Metric | Result |
|---|---:|
| Total priority subscribers | 15 |
| Valid retention briefs | 15 |
| Unique subscribers | 15 |
| Invalid briefs | 0 |
| Validation success | 100% |
| Rate-limit retries | 1 |
| Policy source | retention_offers_policy.txt |

#### Risk Distribution

| Risk Band | Subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

#### Recommended Actions

| Recommended Action | Count |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer | 1 |

All 15 generated briefs used `retention_offers_policy.txt` as the policy source.

Every record was validated successfully in the first attempt.

#### Output Validation

The generated JSONL file was checked using PowerShell.

| Validation | Result |
|---|---:|
| Total records | 15 |
| Unique subscribers | 15 |
| Valid policy sources | 15 |
| Invalid briefs | 0 |

Generated output:

`outputs/retention_briefs.jsonl`

### 6.6 Part D Summary

Part D completed the LLM client, ticket classification, structured extraction, policy retrieval and retention brief generation.

The Retention Copilot successfully integrated all four project parts and generated 15 validated retention briefs.

---

## 7. Limitations and Next Steps

### Limitations

1. **Synthetic dataset:** The project uses fictional data and cannot represent actual Tata Play customer behaviour or business performance.

2. **Single time window:** Churn prediction uses a fixed snapshot date of 2026-03-31 and an April 2026 churn label. Performance may differ across other time periods.

3. **Mock LLM:** The language-model tasks use a deterministic offline mock rather than a production LLM. Real-world language variation and response quality may differ.

4. **Lexical retrieval:** The RAG implementation uses TF-IDF-based embeddings with ChromaDB because of local PyTorch and ONNX runtime issues. It does not provide the full semantic understanding of a transformer embedding model.

5. **Retrieval threshold overlap:** Answerable and unanswerable policy questions have overlapping similarity scores, making perfect threshold-based rejection difficult.

6. **Retrospective priority list:** The revenue-at-risk list is based on test-set subscribers whose outcomes are already known. It demonstrates the method rather than a live prediction scenario.

7. **Model generalisation:** Machine-learning results should be tested on larger datasets and future time periods before any real business deployment.

8. **Segment naming:** Segment labels are descriptive interpretations of cluster profiles and are not independently validated business categories.

### Next Steps

- Evaluate the churn model on additional time periods.
- Test the model with real, properly governed customer data if available.
- Improve retrieval with a transformer-based semantic embedding model.
- Expand the policy question-answering evaluation dataset.
- Improve classification of tickets with overlapping customer intents.
- Integrate a production LLM through secure environment-based configuration.
- Add human approval for retention offers before customer communication.
- Monitor churn model performance, calibration and business costs over time.
- Build a user interface for retention analysts and support agents.

---

## 8. Final Project Summary

The Tata Play Subscriber Retention & Support Copilot brings together data engineering, SQL, machine learning and language-model applications in one integrated project.

| Part | Completed Work |
|---|---|
| Part A | Data auditing, cleaning, SQLite database and SQL analytics |
| Part B | Churn prediction, model evaluation, threshold optimization and explainability |
| Part C | Customer segmentation, spend prediction and revenue-at-risk ranking |
| Part D | LLM client, ticket classification, structured extraction, RAG and retention briefs |

**Final deliverables:**

- Clean subscriber and recharge datasets.
- SQLite database and SQL queries.
- Saved churn prediction model.
- Customer segmentation results.
- Revenue-at-risk priority list.
- Ticket classification results.
- Structured ticket extraction results.
- Policy retrieval evaluation.
- Validated retention briefs.

**The project demonstrates an end-to-end Subscriber Retention & Support Copilot using synthetic data and offline AI components.**