# Tata Play Subscriber Retention & Support Copilot

## Overview

Part A builds the trusted data foundation for the capstone. It audits the synthetic raw subscriber and recharge exports, cleans them without imputing missing values, stores the clean tables in SQLite, and runs four required SQL analyses. All data is synthetic and fictional.

## Reproduce

Run these commands from the repository root using Python 3.11 or 3.12:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pandas
python -m pip freeze > requirements.txt
python generate_data.py
python part_a.py
python run_sql.py
```

The final line from `python generate_data.py` must be:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

`generate_data.py` and `mock_llm.py` are supplied files and must remain unmodified. `part_a.py` creates the clean CSV files and SQLite database. `run_sql.py` executes the statements in `sql/queries.sql` and prints the required results.

## Part A

### A1. Raw data audit

**Raw subscribers.csv:** shape = **(2,415, 17)**. Pandas data types and missing-value audit:

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| subscriber_id | object | 0 | 0.00 |
| city | object | 0 | 0.00 |
| plan_id | object | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | object | 116 | 4.80 |
| auto_renew | object | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | object | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**Raw recharges.csv:** shape = **(13,055, 6)**.

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| recharge_id | object | 0 | 0.00 |
| subscriber_id | object | 0 | 0.00 |
| recharge_date | object | 0 | 0.00 |
| amount_inr | object | 0 | 0.00 |
| status | object | 0 | 0.00 |
| channel | object | 0 | 0.00 |

**Required raw checks:**

| Check | Result |
|---|---:|
| Subscriber raw rows | 2,415 |
| Exact duplicate subscriber rows | 15 |
| Distinct subscriber_id | 2,400 |
| Blank age | 99 |
| Age values outside 10–100 | 6 |
| Blank payment_mode | 116 |
| Distinct raw city spellings | 22 |
| Distinct raw auto_renew spellings | 6 |
| Blank next_cycle_recharge_inr | 516 |
| Recharge raw rows | 13,055 |
| Exact duplicate recharge rows | 60 |
| Distinct recharge_id | 12,995 |
| amount_inr values not plain numbers | 366 |
| Distinct raw status spellings | 6 |
| Recharge rows with unknown subscriber_id | 10 |

### A2. Subscriber cleaning

1. Removed 15 exact duplicate rows, leaving **2,400** subscribers.
2. Trimmed city whitespace and ignored case. Mapped Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi and Hyd → Hyderabad.
3. Standardised auto_renew values: Yes/Y/yes → `Yes`; No/N/no → `No`.
4. Converted age to numeric and changed the 6 values outside 10–100 to missing.
5. Did not fill missing age or payment_mode values.

**Clean city counts:**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

**Clean auto_renew counts:** No = **1,355**; Yes = **1,045**.

After deduplication and invalid-age handling, age has **104 missing** values and payment_mode has **114 missing** values. Churned subscribers = **514 / 2,400 (21.42%)**.

### A3. Recharge cleaning

1. Removed 60 exact duplicate rows.
2. Removed 10 rows whose subscriber_id does not exist in the cleaned subscriber table. Final recharge rows = **12,985**.
3. Trimmed and lower-cased status. Counts: success **11,442**, failed **1,422**, pending **121**.
4. Converted amount_inr to numeric. Rebuilt **364** non-numeric amounts from that subscriber's `monthly_recharge_inr`.
5. Parsed recharge_date as a date and saved it in ISO `YYYY-MM-DD` format.
6. Copied plans.csv to the clean folder without changing its values.
7. Preserved missing values; no imputation was performed in Part A.

Total successful recharge amount = **INR 6,457,573**.

### A4. SQLite database

The script writes these three DataFrames using `DataFrame.to_sql` into `data/tataplay.db`:

- `subscribers`
- `recharges`
- `plans`

The four required SQL statements are stored in `sql/queries.sql` and executed by `run_sql.py`.

### A5. SQL query results

**Q1 — Revenue by plan (successful recharges only)**

| Plan | SUM(amount_inr) | AVG(amount_inr) | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Pandas groupby confirmation for Premium: total revenue = **INR 1,471,199**, average recharge = **INR 860.350292** (SQL display rounded to 860.35), distinct subscribers = **339**.

**Q2 — Subscribers who never successfully recharged**

Result: **76 subscribers**, of whom **68** have `tenure_months = 0`.

An INNER JOIN would keep only subscribers with a matching successful recharge row. Therefore, subscribers with no successful recharge would be dropped from the joined result and these 76 accounts would be hidden.

**Q3 — Ranking within each city**

Number of subscribers with `RANK() = 1`:

| City | Subscribers at rank 1 |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata first four rows:

| subscriber_id | Total successful recharge (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For “the top spender per city”, use `ROW_NUMBER()` and keep row 1 because it returns exactly one subscriber per city (with subscriber_id as the tie-breaker); `RANK()` and `DENSE_RANK()` retain tied leaders and can return more than one row per city.

**Q4 — Running total for TP00010**

| Recharge ID | Date | Amount (INR) | Running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

### Part A completion check

- [x] Raw audit counts, types and missing-value percentages reported.
- [x] Clean subscriber and recharge counts match the reference checkpoints.
- [x] No missing value was imputed in Part A.
- [x] Three clean CSV files and SQLite database are generated.
- [x] Four SQL queries are saved and their results are reported.

## Part B

Part B must be completed before the final Part C revenue-at-risk ranking can run. It must create `outputs/test_scores.csv` with exactly 480 test subscribers and columns `subscriber_id`, `churn_probability`, and `churned`. The Part C script reads this Part B output; it does not invent or substitute churn probabilities.

## Part C

### C1. K-means clustering

The clustering input is the full set of 2,400 cleaned subscribers and only these three features: `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr`. The features are standardised with `StandardScaler`. KMeans is fitted for K=2 through K=8 using `n_init=10` and `random_state=42`. The final K is **4**: it provides four interpretable business groups while following the elbow in the inertia curve. K=8 has lower inertia because adding clusters can only reduce within-cluster squared distance; K=2 has the highest silhouette because its broad groups are most separated on average. Neither metric alone decides the business segmentation: K=2 is too coarse for useful retention actions, while K=8 creates too many small groups.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

### C2. Segment profile and actions

The churn label is used only to describe the clusters after fitting; it is not a clustering feature. Cluster IDs are arbitrary labels and have no inherent order. The business names below are assigned from the profile: highest churn rate = At-Risk; highest mean monthly recharge = Premium.

| Segment ID | Business name | Size | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Engaged | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Monitor engagement and recommend suitable packs. |
| 1 | Established | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Encourage renewal and relevant add-on adoption. |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.63% | Protect high-value revenue with proactive relationship care. |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Prioritise retention outreach and resolve service issues. |

### C3. New-subscriber assignment by hand

For a new subscriber with tenure **4 months**, viewing **15 hours/week**, and monthly recharge **INR 520**, the code applies the fitted scaler and calculates Euclidean distance to all four centroids. The nearest centroid is segment **3 (At-Risk)** at distance **0.152947**; the next nearest is segment 0 (Engaged) at **1.708266**. `KMeans.predict()` also returns segment 3, so the manual calculation and model prediction agree.

### C4. Collinearity

Correlation matrix for the four viewing variables:

| Feature | Hours watched | HD hours | Sports hours | Channels watched |
|---|---:|---:|---:|---:|
| Hours watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with absolute correlation above 0.9 are hours–HD (**0.979**), hours–sports (**0.947**), hours–channels (**0.938**), HD–sports (**0.927**), and HD–channels (**0.921**). Sports–channels (**0.891**) is below the threshold.

### C5. Spend model: predict next-cycle recharge

Only subscribers with `churned = 0` are used. The seven predictors are `monthly_recharge_inr`, `tenure_months`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, and `support_calls_90d`. The split is `train_test_split(test_size=0.2, random_state=42)`, producing **1,508 training rows** and **378 test rows**. Every estimator is in a `StandardScaler` + model pipeline. Ridge and Lasso alpha are selected by 5-fold `GridSearchCV` over `{0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}` using R².

| Model | Best alpha | Mean CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| LinearRegression | — | 0.994115 | 0.992995 | 20.157 | 24.701 |
| Ridge | 0.01 | 0.994115 | 0.992995 | 20.156 | 24.701 |
| Lasso | 0.10 | 0.994121 | 0.993025 | 20.113 | 24.649 |

Lasso's exactly zero coefficients are `tenure_months`, `hours_watched_per_week`, and `channels_watched`. These variables carry information that overlaps strongly with the other viewing and value features. Lasso can retain one or more useful representatives while shrinking redundant coefficients exactly to zero; which correlated feature it removes should not be interpreted as proof that the feature has no business meaning.

### C6. Coefficient stability

Five 80% subsamples of the training data were taken using `X_train.sample(frac=0.8, random_state=k)` for k=0 through 4. A `StandardScaler + LinearRegression` pipeline and a `StandardScaler + Ridge(alpha=30)` pipeline were refitted on each sample. The population standard deviation (`np.std`, `ddof=0`) of the standardised `hours_watched_per_week` coefficient was:

| Model | Coefficient standard deviation |
|---|---:|
| LinearRegression | 1.9451 |
| Ridge(alpha=30) | 0.8955 |

Ridge's coefficient varies much less across samples. With correlated predictors, individual linear-regression coefficients can change substantially when the training sample changes, even when predictions remain strong; regularisation makes the coefficients more stable and therefore less misleading to interpret individually.

### C7. Revenue at risk

This final step depends on Part B's 480-row `outputs/test_scores.csv`. For each test subscriber, the best Ridge spend pipeline predicts next-cycle recharge, including subscribers who churned. Revenue at risk is calculated as `churn_probability × predicted_next_recharge_inr`; the top 15 are written to `outputs/retention_priority.csv` with columns `subscriber_id`, `churn_probability`, `predicted_next_recharge_inr`, `revenue_at_risk_inr`, `segment_name`, and `churned`. The script reports the top-15 risk sum and number who actually churned when Part B's output is present. The list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation. At least 9 of the 15 must have churned to meet the assignment checkpoint.

### C8. Part C reproduction

After Part B has created `outputs/test_scores.csv`, run:

```bash
python part_c.py
```

The script writes `outputs/kmeans_scores.csv`, `outputs/segment_profile.csv`, `outputs/new_subscriber_distances.csv`, `outputs/segments.csv` (2,400 rows), `outputs/spend_model_results.csv`, `outputs/viewing_correlations.csv`, `outputs/high_correlations.csv`, `outputs/lasso_zero_coefficients.txt`, `outputs/stability.json`, and `outputs/retention_priority.csv` (15 rows once Part B output is present).


# Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

> **Execution note:** the client demonstrations, ticket-classification outputs and extraction outputs below were run against the supplied offline `mock_llm.py`. This runtime did not have `langchain-core` or `chromadb` installed and could not reach package indexes, so `part_d.py`'s LangChain/Chroma end-to-end execution and `outputs/rag_eval.csv` have not been locally run here. Install the pinned requirements and run `python part_d.py` to generate the retrieval evaluation. The expected retrieval checkpoints below are transcribed from the assignment brief, not presented as a local run.

## D1. Reliable chat client

`llm_client.py` implements `call_llm(messages, temperature=0.0, max_tokens=300)`. In mock mode it calls `mock_llm.post`; in live mode, set `LLM_MODE=live` and provide `OPENROUTER_API_KEY` as an environment variable. No API key is stored in source code. HTTP 429 is retried at most three times with waits of 0.05, 0.10 and 0.20 seconds; HTTP 400, 401 and 404 raise immediately. A response whose `finish_reason` is `length` is returned with a truncation notice.

Client demonstration results:

| Check | Result |
|---|---|
| Missing Authorization header | HTTP 401 |
| Wrong endpoint URL | HTTP 404 |
| `max_tokens=3` | `finish_reason=length` (returned text: `I am`) |
| Ask “What is my name?” without earlier context | `I do not know your name.` |
| Include “My name is Asha.” in the same messages list | `Your name is Asha.` |
| 30 simple calls after reset | 3 recovered 429 responses; 33 total `post` calls |

## D2. Prompt design and few-shot classification

The chain is built with `ChatPromptTemplate.from_messages(...) | langchain_llm | StrOutputParser()`. The weak prompt is exactly `TICKET CLASSIFIER. Classify the ticket.`. The strong zero-shot prompt identifies the task and role, lists only `billing`, `signal`, `plan_change`, and `cancellation`, and requires only one allowed label. The few-shot prompt appends the 13 rows of `few_shot_examples.csv` as `Ticket: ...` / `Label: ...` pairs. Four unreadable `...` tickets are excluded, leaving 146 readable tickets.

| Prompt | Valid labels | Correct | Accuracy | Recovered 429s |
|---|---:|---:|---:|---:|
| Weak | 0/146 | 0/146 | 0.00% | 18 |
| Strong zero-shot | 146/146 | 123/146 | 84.25% | 18 |
| Few-shot | 146/146 | 142/146 | 97.26% | 18 |

The four remaining few-shot errors are:

| Ticket | True category | Ticket intent |
|---|---|---|
| T0041 | plan_change | A successful recharge followed by a request to move to the Premium plan |
| T0094 | cancellation | Cancellation request plus a picture-freezing complaint |
| T0110 | signal | Explicitly does not want cancellation, but reports no signal |
| T0136 | signal | Explicitly does not want cancellation, but reports no signal |

All four mention two intents, so a single-label model can be pulled toward the secondary phrase or a conflicting example. I would add explicit multi-intent examples and a rule that the requested action (not a negated intent or incidental symptom) determines the primary label. In production, I would also consider a multi-label output or an intent-priority policy when the ticket contains more than one actionable request.

Chain-of-thought prompting is worth its extra token cost for ambiguous, multi-step cases where the model must compare evidence or apply a complex decision policy. It is not needed for this four-label task because the few-shot examples and concise label-only instruction already produce 97.26% accuracy, while exposing a reasoning trace adds cost without improving the required output format.

Output: `outputs/ticket_classification.csv` with `ticket_id`, `true_category`, `zero_shot`, and `few_shot`.

## D3. Validated structured ticket extraction

`TicketRecord` uses optional string `subscriber_id`, a `Literal` category (`billing`, `signal`, `plan_change`, `cancellation`, `other`), integer `urgency` constrained to 1–5, and boolean `wants_refund`. Pydantic converts the string value `"3"` to integer `3`; `urgency=9` raises a `ValidationError` on `urgency`; and `category="refund"` raises a `ValidationError` on `category`.

The extraction prompt begins with `TICKET EXTRACTOR`, embeds `PydanticOutputParser.get_format_instructions()` through `partial`, and passes the raw ticket text as the entire human message. On parser failure the program appends the invalid model reply as an assistant message and `VALIDATION ERROR: ...` as a user message, retrying at most twice. It records persistent failures as `manual_review` and continues rather than terminating the batch.

| Outcome / check | Result |
|---|---:|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| `manual_review` after two retries | 4 |
| First-attempt failures | 32 |
| First-attempt invalid JSON | 16 (12 chatty-prose replies and 4 unreadable tickets) |
| First-attempt valid JSON but schema-invalid | 16 (6 urgency values of 7; 10 categories outside the allowed list) |
| Recovered rate-limit responses | 23 |
| Valid records with `wants_refund=true` | 31 |
| Valid records with null `subscriber_id` | 75 |

In production, `manual_review` records should enter a human support queue with the original ticket, failed model replies and validation errors retained for audit; they should not be silently dropped or treated as valid structured data. Output: `outputs/ticket_extractions.jsonl`, one JSON object per ticket with `ticket_id`, `status`, `attempts`, and `record` (or null).

## D4. Retrieval-augmented policy assistant

`chunk_text(text, size=400, overlap=60)` uses a stride of 340 characters and starts a chunk only while `start + overlap < len(text)`. The five policy files produce 13 chunks: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, and technical support 2. `make_collection` creates an in-memory Chroma collection with cosine distance (`hnsw:space=cosine`) and uses Chroma's allowed `ONNXMiniLM_L6_V2` embedding function. Similarity is calculated as `1 - distance`.

The evaluation has 12 answerable and 4 unanswerable questions. The assignment's reference checkpoints for the 400/60 build are:

| Retrieval metric | Reference result |
|---|---:|
| Correct policy file among top 3 | 12/12 |
| Correct policy file at top 1 | 12/12 |
| Answerable top-1 similarity range | 0.334–0.637 (mean about 0.51) |
| Unanswerable top-1 similarities | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline top-1 accuracy | 9/12 |
| Grounded answers containing expected fact | 12/12 |
| Unanswerable questions receiving exact fallback | 4/4 |
| Ungrounded answers | Same confident invented answer for all 16 questions |

Meaning-based retrieval recognises paraphrases such as “top-up” versus “recharge” and matches the intent of a question to the relevant policy passage. Keyword matching relies on literal shared words, so it can miss semantically equivalent wording and can be distracted by generic terms. Of the four unanswerable questions, the student-discount question is closest to the answerable boundary on the reference build (top-1 similarity 0.304), because it is still a question about a customer offer and overlaps with the retention policy vocabulary.

The rejection threshold is **0.32**, between the lowest answerable score (0.334) and the highest unanswerable score (0.304). The separation margin is only about **0.03**, so an embedding or library-version change can move a borderline question across the threshold; borderline results must be reported rather than concealed. When below threshold, `answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model. Otherwise it sends the top three chunks, each labelled with its policy filename, and asks the model to use only that context.

For the smaller 200/30 chunk build, the assignment reference is 25 chunks; the expected fact appears in the top three chunks for 11/12 answerable questions and 8/12 grounded answers contain the expected fact. Smaller chunks can split a useful rule or condition across chunk boundaries, leaving the retriever with only part of the evidence. The model then lacks enough surrounding context to reproduce the complete fact even when the relevant fragment is retrieved. The 400/60 build retains more complete policy statements and reaches 12/12 on both checks.

Run `python part_d.py` after installing requirements to create `outputs/rag_eval.csv` with the required columns `question`, `expected_file`, `top1_source`, `top1_similarity`, `hit_at_3`, `grounded_answer`, and `ungrounded_answer`.

## D5. Retention Copilot

`copilot.py` defines `RetentionBrief` and `build_brief(subscriber_id, ...)`. It reads subscriber and six-month recharge aggregates from the Part A SQLite database, normalises SQL `NULL` values to `NaN`, loads the saved Part B churn model, checks the recalculated probability against the Part C priority-list probability to four decimals, assigns the risk band (High ≥ 0.40, Medium ≥ 0.20, otherwise Low), reads the segment from `outputs/segments.csv`, retrieves three policy chunks and validates the returned JSON. The script also checks that the returned subscriber ID and risk band match the supplied facts and that `policy_source` is a real policy filename.

**This task is implemented but cannot yet be executed in this repository state.** Part B has not been built, so `features.py`, `outputs/churn_model.joblib`, and `outputs/retention_priority.csv` are not present. The Part C revenue-at-risk stage also depends on Part B's `outputs/test_scores.csv`. The script intentionally stops with a clear missing-artifact error rather than inventing churn probabilities or retention briefs. After Part B and the Part C priority stage are complete, run `python copilot.py`; it will create `outputs/retention_briefs.jsonl` and report valid-brief count, risk-band counts and recommended-action counts.

The policy rule to verify in `retention_offers_policy.txt` is:

| Subscriber condition | Required action |
|---|---|
| High risk and at least 3 failed recharges in the last six months | Auto-renew setup call and 7-day grace extension |
| Otherwise High risk and tenure at least 12 months | 15% loyalty discount on the next three recharges |
| Otherwise High risk | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer applies; continue monitoring |

Every valid brief must cite `retention_offers_policy.txt`. The assignment's illustrative reference is 15/15 valid briefs; 13 High and 2 Medium; 4 setup-call offers, 4 loyalty discounts, 5 free add-on offers and 2 no-offer outcomes. Those counts depend on the saved Part B model and must be recalculated from this project's own probabilities rather than copied as actual results.

## Part D reproduction

```bash
# Python 3.11 or 3.12
python -m pip install -r requirements.txt
python part_d.py
# Run only after Part B and the Part C revenue-at-risk step exist:
python copilot.py
```

## Limitations and Next Steps

1. **Synthetic data:** all subscribers, tickets, transactions and policies are fictional and do not describe real Tata Play operations.
2. **Single observation window:** the dataset represents one fixed observation period and does not establish performance across seasons or future cohorts.
3. **Deterministic mock model:** `mock_llm.py` is an offline deterministic stand-in, not a measure of a production LLM's accuracy, latency, safety or cost.
4. **Test-set priority list:** the revenue-at-risk list uses test subscribers whose churn outcomes are already known; it demonstrates the method and is not a forward-looking evaluation.
5. **Narrow retrieval threshold margin:** the answerable/unanswerable similarity gap is about 0.03, so borderline classifications may change with embedding builds.
6. **Part B dependency outstanding:** retention briefs cannot be produced until the shared Part B feature builder, trained model and Part C priority list are present.

Next steps are to complete Part B with a shared `features.py`, produce `outputs/churn_model.joblib` and `outputs/test_scores.csv`, rerun Part C to create the 15-row priority list, then execute `copilot.py`. After that, install and test the exact pinned dependencies in a clean Python 3.11/3.12 environment, run all reproduction commands in order, inspect `outputs/rag_eval.csv` and `outputs/retention_briefs.jsonl`, and commit the complete repository on the single `main` branch.
