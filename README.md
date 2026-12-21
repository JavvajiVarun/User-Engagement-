# Reddit User Engagement & Drop-off Prediction

An end-to-end product data science project in the style of a data scientist at Reddit. It builds one user-activity dataset, measures engagement across the whole funnel (people who read, vote, comment and post), groups users into segments, predicts who is about to stop using the site, and answers a product question with causal methods.

**Start here:** [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) (plain-language guide and interview Q&A) · open `dashboard/index.html` (interactive dashboard) and `docs/walkthrough.html` (step-by-step walkthrough) in a browser.

**Stack:** SQL (DuckDB) · Python (pandas, scikit-learn, LightGBM, statsmodels) · matplotlib · dashboard-ready CSVs for Tableau / Power BI

## The dataset

One combined dataset of **167K users** over **122 days** (Mar 1 – Jun 30, 2008), in two linked tables:

| Table | One row per | Contents |
|---|---|---|
| `comments` | comment (2.05M) | author, subreddit, time, score (votes received), thread, parent comment |
| `user_day_events` | user per day they visited (2.3M) | sessions, post views, votes given, comments, posts, subreddit joins, votes received |

It covers **39K commenters** and **128K lurkers** (users who read and vote but never comment).

**Where it comes from:** the comments are Reddit's public comments from the Arctic Shift archive ([`open-index/arctic`](https://huggingface.co/datasets/open-index/arctic)). Reddit doesn't publish visits, views, votes given, posts by lurkers or joins, so those are generated around the comments with stated assumptions (`src/simulate_activity.py`). Every commenter "visits" on the days they commented. Results that depend on that activity show the method; they aren't official Reddit statistics.

## Results at a glance

| Question | Answer |
|---|---|
| How engaged are users? | ~18.9K daily, ~59.5K weekly, ~89.3K monthly active users. **Stickiness (DAU/MAU) ≈ 22%**. Only **19% of daily visitors comment**: most people read and vote. |
| Do new users stay? | **67%** come back the next week, **35%** after 8 weeks. Most are lost in the first few weeks. |
| What kinds of users are there? | Each month **43–48% lurkers, 31–33% voters, 16–20% commenters, ~5% creators**. Only ~3% of lurkers move up to commenting or posting each month. |
| Who will stop visiting? | The drop-off model reaches **ROC-AUC 0.879**. The riskiest 10% leave **88%** of the time; the safest 10% almost never (**0.5%**). |
| Which signals matter? | **Visit recency and frequency.** A model using only comments scores 0.60 and is a coin flip (0.51) for voters and lurkers, who are most users. |
| Does a reply bring new users back? | Naive: +7.2 points. After controls and matching: **+1.7 to +3.4 points**. Real, but much smaller than it looks. |

---

## Step 1: Build the dataset and check its quality (`src/build_dataset.py`)

Load the comment files, add each user's daily activity, and check everything before analysis. The results are in `reports/data_quality.json`.

| Check | Result |
|---|---|
| Days covered | **122 of 122**, no gaps (10.7K–22.9K comments a day) |
| Duplicate comment IDs | **0** (May and June arrive in two files each and join cleanly) |
| Nulls in key comment fields | **0** |
| Timestamp consistency / rows outside the window | **0 / 0** |
| **Deleted authors** | **32%** of comments can't be tied to a user, so they're excluded from user-level activity, but still counted as replies a user received |
| Possible bots (>150 comments/day) | 1 account (flagged) |
| Duplicate user-days / negative counts / votes > views | **0 / 0 / 0** |
| Comments in the activity table = comments from known authors | **✅ match** |

**How daily activity is built:** each user has an underlying engagement level that shapes how often they visit, how much they read and vote, and how long they stay. Activity tapers in the weeks before someone leaves. Users still active at the end of June aren't treated as leaving. The model never sees the engagement level; it has to infer it from behavior.

## Step 2: Engagement metrics (`src/engagement_metrics.py`)

| Metric | Value |
|---|---|
| DAU / WAU / MAU (active = visited) | 18.9K / 59.5K / 89.3K |
| Stickiness (DAU ÷ MAU) | **22%** |
| Daily users who visited / voted / commented / posted | 18.9K / 8.9K / 3.6K / ~190 |
| Share of daily visitors who comment | **19%** |
| Per visitor-day | 1.9 sessions, ~25 posts viewed |

![dau](reports/figures/dau_wau_mau.png)

**Takeaway:** the definition of "active" changes the answer by 5×. Counting only commenters would miss about 80% of daily users.

**Weekly cohort retention** (users grouped by the week of their first visit):

![cohorts](reports/figures/cohort_retention.png)

## Step 3: User tiers (`src/user_tiers.py`)

Each month, every active user is placed in a tier by the **deepest action** they took: **Creator** (posted) → **Commenter** → **Voter** → **Lurker** (only visited).

![tiers](reports/figures/user_tiers.png)

58% of lurkers stay lurkers and 34% stop visiting; only ~3% start commenting or posting. 15% of commenters move up to posting, and 23% go inactive. **Moving users up the tiers is the core engagement goal.**

## Step 4: User features, segments and the drop-off model (`src/train_model.py`)

**Features**: one row per user who visited in the 28 days before a snapshot, with a 56-day lookback:

| Group | Features |
|---|---|
| Visits | visit days (7 / 28 / 56 days), **days since last visit**, visit trend (last 14 vs previous 14 days), sessions, sessions per visit day |
| Reading | post views, views per session, votes given, vote days, votes per view, subreddit joins |
| Contributing | comments, comment days, days since last comment, posts, votes received |

**Label:** dropped off = **no visit in the next 28 days** (≈26%).
**Out-of-time design (no leakage):** train on the Apr 26 snapshot, test on the May 24 snapshot, a later period the model never saw. About 89K users each.

### Segments (K-Means)

| Segment | Share of users | Visit days (28d, median) | Avg comments (28d) | Drop-off |
|---|---|---|---|---|
| Contributors | 4% | 17 | 39 | **7%** |
| Engaged regulars | 13% | 11 | 13 | 8% |
| Casual readers | 58% | 5 | 0.2 | 15% |
| Fading users | 24% | 2 (last visit 16 days ago) | 0.1 | **67%** |

### Drop-off model

| Features used | ROC-AUC | PR-AUC |
|---|---|---|
| Comments only | 0.602 | 0.331 |
| Visits only | 0.870 | 0.735 |
| Visits + reading | 0.871 | 0.740 |
| **All features (LightGBM)** | **0.879** | **0.758** |
| All features (logistic regression) | 0.865 | 0.724 |

| Tier | Users | Drop-off | AUC: comments only | AUC: all features |
|---|---|---|---|---|
| Creator | 4,053 | 8% | 0.90 | 0.96 |
| Commenter | 15,409 | 22% | 0.82 | 0.93 |
| Voter | 29,460 | 23% | **0.51** | **0.88** |
| Lurker | 39,919 | 32% | **0.50** | **0.85** |

![model](reports/figures/model_feature_sets_tiers_drivers.png)
![lift](reports/figures/model_lift_and_segments.png)

- **Lift:** the top risk decile drops off 88% vs 26% on average; the bottom decile 0.5%.
- **Top drivers (TreeSHAP):** days since last visit, visit days in the last 7 and 28 days, visit trend, days since last comment, comments, posts viewed.
- **How it's used:** score users weekly and target the top risk deciles, especially *Fading users* who still visit occasionally, with re-engagement (notifications, digests). Then measure the impact with an A/B test.

## Step 5: Does a reply bring new users back? (`src/reply_effect.py`)

- **Population:** 19,308 users first seen from Mar 15 onward.
- **Treatment:** their first comment got at least one reply within 48 hours (36% did).
- **Outcome:** they commented again 3–30 days later.

| Method | Effect on return rate | 95% CI |
|---|---|---|
| Naive (45.3% vs 38.1%) | +7.2 pp | – |
| Logistic regression with controls (subreddit, top-level vs reply, length, score, hour, weekday, day-one activity) | **+3.4 pp** | 1.9 to 5.0 |
| Propensity-score matching (6,868 pairs) | **+1.7 pp** | 0.1 to 3.4 |

![reply](reports/figures/reply_effect.png)

Users who write better comments get more replies *and* were already more likely to return, so the naive number is inflated. **Next step:** an A/B test (e.g., notify new users when they get a reply). With a 38% baseline, detecting +2 pp needs **9,346 new users per arm**.

## Dashboard (`dashboard/`)

- `dashboard/index.html`: the interactive dashboard. Open it in any browser, no server needed: headline numbers, daily users by definition, cohort retention, tiers and tier movement, segments, risk deciles, model accuracy, reply effect, and the 200 highest-risk users with segment and tier filters.
- `dashboard/data/`: the small JSON files it uses (made by `src/export_dashboard_data.py`)
- `dashboard/dashboard_page.html`: the page code; `src/build_dashboard.py` embeds the data into `index.html`

## Dashboard data (`reports/dashboard_data/`)

- `daily_engagement.csv`: DAU by definition, WAU, MAU, stickiness, sessions, views, votes, comments by day
- `cohort_retention.csv`: weekly cohort retention matrix
- `user_scores_test.csv`: per-user drop-off probability, risk decile, tier and segment (anonymous IDs)

## How to run

1. Download these files from Hugging Face (`open-index/arctic` → Files → `data/comments/2008/`) into `data/raw/`:

```
comments_2008-03_000.parquet   comments_2008-04_000.parquet
comments_2008-05_000.parquet   comments_2008-05_001.parquet
comments_2008-06_000.parquet   comments_2008-06_001.parquet
```

2. Run:

```bash
pip install -r requirements.txt
python run_all.py          # ~2-3 minutes
```

Every number in this README is in `reports/metrics.json`.

## Limitations

- Visits, views, votes given, posts, joins and lurkers are generated from stated assumptions (listed in `src/simulate_activity.py` and `reports/data_quality.json`), because Reddit doesn't publish them. Results built on them show the analysis method. With Reddit's internal data, the same pipeline would produce the real numbers.
- 2008: Reddit was much smaller then.
- "New user" means first seen in this data, not account creation.
- The reply effect is observational: it controls for what's measured, not for unmeasured factors. An A/B test would settle it.

## Project structure

```
├── run_all.py
├── dashboard/                 # interactive dashboard (open index.html)
├── docs/                      # PROJECT_GUIDE.md, walkthrough.html
└── src/
    ├── build_dataset.py       # 1. one combined dataset + data-quality checks
    ├── simulate_activity.py   #    daily activity generator (assumptions listed)
    ├── engagement_metrics.py  # 2. DAU/WAU/MAU, stickiness, DAU by definition, cohorts
    ├── user_tiers.py          # 3. lurker -> voter -> commenter -> creator
    ├── train_model.py         # 4. features, segments, drop-off model
    ├── reply_effect.py        # 5. causal analysis + A/B sample size
    ├── export_dashboard_data.py, build_dashboard.py  # 6. dashboard
    ├── db.py, plot_style.py
```
