# Project guide: read this before an interview

A plain-language walkthrough of the project, the lines to say, and answers to the questions an interviewer is likely to ask. For the visual version, open `docs/walkthrough.html` and `dashboard/index.html` in a browser.

## The project in 30 seconds

> I built one user-activity dataset of 167K users from Reddit comments and daily activity, and validated it. I measured engagement (stickiness 22%; only 19% of visitors comment), tracked how users move from lurker to creator, segmented users, and built a drop-off model with AUC 0.88, where days since last visit was the strongest signal. I also showed that new users whose first comment got a reply come back more, but much less than a naive comparison suggests, and designed the A/B test to confirm it.

**The two big questions:**
1. **Who is about to stop using Reddit?** → the drop-off model
2. **What keeps new users around?** → the reply analysis

Everything else is groundwork around them.

## Step by step

### 1. Build one dataset and check it (`src/build_dataset.py`)
- **Data:** 2.05M Reddit comments (Mar–Jun 2008, public archive), plus each user's daily activity: visits, sessions, posts viewed, votes given, comments, posts, subreddit joins. Reddit doesn't publish visits, views or votes, so those are generated around the real comments (assumptions in `src/simulate_activity.py`).
- **Result:** 167K users (39K commenters, 128K lurkers), 2.3M user-days.
- **Checks:** all 122 days present, **no duplicates**, no missing values, valid dates.
- **Deleted accounts (32% of comments):** their own activity is **left out** (they can't be tied to a person), but **their replies still count** for the person who received them.

> "I built one user-activity dataset and validated it before any analysis. The biggest finding was that 32% of comments came from deleted accounts."

### 2. Engagement metrics (`src/engagement_metrics.py`)
- **DAU** 18.9K · **WAU** 59.5K · **MAU** 89.3K
- **Stickiness = DAU ÷ MAU ≈ 22%**: a typical user visits about 1 day in 5
- **Only 19% of daily visitors comment**: judging engagement by comments misses ~80% of users
- **Retention:** 67% of new users return the next week, 35% after 8 weeks. Most are lost in the first weeks.

### 3. User tiers (`src/user_tiers.py`)
- Each month, each user gets a tier from the **deepest thing they did**: **Creator** (posted) → **Commenter** → **Voter** → **Lurker** (only read).
- **Lurkers:** 58% stay lurkers, 34% leave, only ~3% move up.
- **Purpose:** shows **which tier is leaking people** and whether people climb the ladder. *(Group level, not individuals.)*

**Tiers vs segments:** tiers come from a **simple rule** (deepest action). Segments (step 4) come from **K-Means** on many features at once.

### 4. Features, segments and the drop-off model (`src/train_model.py`)

**Features:** the raw data is one row per user per day. A model needs **one summary row per user**, so each user's **last 8 weeks** are summarized:
- **Visits:** visit days (7 / 28 / 56 days), **days since last visit**, visit trend, sessions
- **Reading:** posts viewed, votes given, votes per view, subreddit joins
- **Contributing:** comments, posts, votes received

Nothing new is invented. It's the same data, summarized per person.

**Label:** dropped off = **no visit in the next 28 days** (about 26% of users).

**Fair test (out-of-time):** train on the **Apr 26** snapshot, test on the **May 24** snapshot, a later period the model never saw.

**Segments (K-Means, 4 groups):**

| Segment | Share | Drop-off |
|---|---|---|
| Contributors | 4% | 7% |
| Engaged regulars | 13% | 8% |
| Casual readers | 58% | 15% |
| **Fading users** | 24% | **67%** |

**Drop-off model (LightGBM):**

| Features used | AUC |
|---|---|
| Comments only | 0.60 |
| Visits only | 0.87 |
| **All features** | **0.88** |
| Logistic regression, all features | 0.865 |

- The model gives **each user a chance of leaving** (e.g. 70%). That ranks users from most to least at risk.
- **Riskiest 10%:** 88% really left. **Safest 10%:** 0.5%.
- **Comments only is a coin flip (0.51) for voters and lurkers**, who are most users.
- **Top signals:** days since last visit, visit days recently, visit trend. Visits carry most of the signal.

### 5. Does a reply bring new users back? (`src/reply_effect.py`)
- **Why ask:** most new users are lost in the first week, so what makes them stay? A reply is something Reddit can influence.
- **Setup:** 19,308 new users. Did their **first comment** get a reply within 48 hours (36% did)? Did they **comment again** 3–30 days later?
- **We did not add replies to anyone.** We looked at what already happened and compared fairly.

| Method | Effect |
|---|---|
| Naive comparison (45% vs 38%) | +7.2 points |
| Regression with controls | **+3.4 points** |
| Propensity matching | **+1.7 points** |

- **Why naive is wrong:** the two groups weren't alike. People who write better comments get more replies *and* were already more likely to return.
- **Regression:** puts the reply and the other differences (comment length, score, subreddit, time) into one equation to separate their effects.
- **Matching:** pairs each user who got a reply with a **similar** user who didn't (a "twin"), then compares.
- **Answer:** replies probably help, by about **2–3 points**, not 7. To prove it: an **A/B test** with about **9,300 new users per group**.

### 6. Dashboard (`dashboard/index.html`)
Headline numbers, daily users by definition, cohort retention, tiers and tier movement, segments, risk deciles, model accuracy, the reply effect, and the 200 highest-risk users with filters.

## Likely interview questions

**Why LightGBM?**
It's fast on large tables, handles missing values on its own, and is usually more accurate on tabular data. I compared it with logistic regression: LightGBM was only slightly better (0.879 vs 0.865), so in production the simpler model would also be reasonable.

**Random forest vs boosting?**
Random forest builds many trees **independently** on random samples, then averages them. Boosting builds trees **one after another**, each fixing the previous trees' mistakes. Boosting is usually more accurate; random forest is harder to get wrong and needs less tuning.

**Why not AdaBoost?**
AdaBoost increases the **weight of misclassified examples**, so noisy users can dominate the model, and user behavior is noisy. Gradient boosting (LightGBM) fits each new tree to the remaining error instead. LightGBM also bins feature values into buckets, which makes it much faster.

**How does K-Means work?**
It starts with 4 random centers, assigns each user to the nearest center, moves each center to the middle of its group, and repeats until the centers stop moving. It runs several random starts and keeps the best. A new user joins the nearest center.

**What does the decile chart show?**
Users are sorted by predicted risk and split into 10 equal groups. Each bar shows how many in that group actually left. Bars falling like stairs prove the risk scores mean something.

**How do you know the reply effect isn't luck?**
Thousands of users, two different methods (regression and matching) both positive with confidence intervals above zero. It's still observational, though: something unmeasured could explain it, so an A/B test is the next step.

**How would you run the A/B test?**
Randomly split new users. One group gets a nudge that helps their first comment get a reply (e.g. shown higher in the thread). Wait a few weeks and compare return rates. Fix the size and length up front and don't stop early. About 9,300 users per group to detect a 2-point lift.

**How would a team use the model?**
Score users weekly, target the top risk deciles (especially Fading users) with re-engagement like notifications or digests, and measure the impact with an A/B test.

**What's simulated?**
Comments are real public Reddit data. Visits, views, votes given, posts and lurkers are generated around them, because Reddit doesn't publish that activity. The pipeline is what matters: with Reddit's internal data, the same code would produce the real numbers.
