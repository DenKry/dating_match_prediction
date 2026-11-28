# YESCA · predicting speed-dating matches

Can data tell, **before** an 8-minute speed date, whether **both** people will say "yes"?

We used the [MixMoSa](https://github.com/dankras/mixmosa-anonymized-data) data: 1,895 real dates, 30 events, 410 people.
13.7% of the dates end in a mutual match.

## What we found

- **Profiles predict matches only a little.** Ten models, from logistic regression to neural networks, all reach a ROC-AUC
  of only 0.52–0.58 on events they never saw (0.5 = coin flip).
- **Looks carry almost all the signal.** Two photo ratings work about as well as all 84 features.
- **Behaviour is predictable.** Once we see a few likes and dislikes, we know how picky everyone is and who is popular.

![Model comparison](figures/models_simple.png)

So we built **YESCA**, a two-stage recommender:

| Stage | Knows | Match rate of the top-10% suggestions |
|---|---|---|
| Random pairs | nothing | 14% |
| **1 · Cold start** | photo ratings | 21% |
| **2 · Warm start** | + 4 likes / dislikes per person | **41%** |

![YESCA warm start](figures/warm_simple.png)

## Code

| File | What it does |
|---|---|
| `src/data.py` | downloads the data and builds the table: 1 row = 1 date, 84 features known before the date |
| `src/models.py` | the 10 models, each with its hyperparameter search space |
| `src/train.py` | nested cross-validation: Optuna tuning inside, unseen events for testing |
| `src/evaluate.py` | data exploration, model comparison with confidence intervals, learning curves, feature importance |
| `src/recommender.py` | YESCA cold and warm start, and how well each works |
| `src/signal_check.py` | is there any signal at all? correlations and mutual information |
| `demo/app.py` | interactive demo |

## Run it

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

.venv/bin/python src/data.py          # build the dataset (downloads it the first time)
.venv/bin/python src/train.py         # train all models   (~25 min on 10 cores)
.venv/bin/python src/evaluate.py      # compare them       (~5 min)
.venv/bin/python src/recommender.py   # evaluate YESCA     (~2 min)

./run_demo.sh                         # demo on http://127.0.0.1:7860
```

The summary tables are in `results/`. The demo trains its own models, so it only needs `src/data.py`
(`run_demo.sh` runs it automatically).
