"""YESCA Speed Dating - interactive demo (Gradio).

Pick an event and a dater, then move the slider to play rounds of the evening.
The table ranks the dater's remaining candidates by the chance of a MUTUAL match:
  - 0 rounds: cold start, only photo ratings are known;
  - after each round YESCA also knows how picky everyone is and who is popular.
The models are trained on all OTHER events, so the chosen event is new to them.

Run from the project root:  .venv/bin/python demo/app.py   (or ./run_demo.sh)
"""
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import load_pairs  # noqa: E402
from recommender import ATTR, DIRS, behaviour, logit, logreg, reveal  # noqa: E402

MAX_ROUNDS = 6
DF, _ = load_pairs()

# readable names inside every event: "Man 1", "Woman 3", ...
NAME = {}
for ev, g in DF.groupby("event_id"):
    for col, word in (("male_user_id", "Man"), ("female_user_id", "Woman")):
        for i, uid in enumerate(sorted(g[col].unique()), 1):
            NAME[ev, uid] = f"{word} {i}"


def warm_inputs(cold, B, d):
    return np.column_stack([logit(cold), logit(B[f"{d}_pick"]), logit(B[f"{d}_pop"])])


@lru_cache(maxsize=None)
def train_models(ev):
    """Stage 1 + stage 2 models trained on every event except `ev`."""
    Tr = DF[DF.event_id != ev].reset_index(drop=True)
    cold = {d: logreg(0.05).fit(Tr[ATTR], Tr[y]) for d, (y, _, _) in DIRS.items()}

    # stage-1 scores of the training rows, out-of-fold (input of stage 2)
    cold_tr = pd.DataFrame(index=Tr.index, columns=list(DIRS), dtype=float)
    for tr, te in GroupKFold(5).split(Tr, groups=Tr.event_id):
        for d, (y, _, _) in DIRS.items():
            m = logreg(0.05).fit(Tr.iloc[tr][ATTR], Tr.iloc[tr][y])
            cold_tr.loc[te, d] = m.predict_proba(Tr.iloc[te][ATTR])[:, 1]

    priors = {y: Tr[y].mean() for y, _, _ in DIRS.values()}
    rng = np.random.default_rng(0)
    warm = {}
    for k in range(1, MAX_ROUNDS + 1):            # one stage-2 model per number of rounds played
        evenings = [reveal(Tr, k, rng) for _ in range(3)]
        for d, (y, _, _) in DIRS.items():
            X = np.vstack([warm_inputs(cold_tr[d], behaviour(Tr, r, priors), d)[~r] for r in evenings])
            Y = np.concatenate([Tr[y].values[~r] for r in evenings])
            warm[k, d] = LogisticRegression(C=1.0).fit(X, Y)
    return cold, warm, priors


def predict(ev, k):
    """P(match) for every date of the event, before the evening and after k rounds."""
    D = DF[DF.event_id == ev].reset_index(drop=True)
    cold_models, warm_models, priors = train_models(ev)
    revealed = reveal(D, k, np.random.default_rng(0))
    B = behaviour(D, revealed, priors)
    before, now = 1.0, 1.0
    for d in DIRS:
        cold = cold_models[d].predict_proba(D[ATTR])[:, 1]
        before = before * cold
        now = now * (cold if k == 0 else warm_models[k, d].predict_proba(warm_inputs(cold, B, d))[:, 1])
    return D.assign(revealed=revealed, before=before, now=now), B, priors


# ----------------------------------------------------------------------------- what the user sees
def people(ev):
    """Dropdown choices: (label shown, value 'm|<id>' or 'w|<id>')."""
    g = DF[DF.event_id == ev]
    choices = []
    for sex, col, photo in (("m", "male_user_id", "m_attract"), ("w", "female_user_id", "w_attract")):
        for uid, rating in g.drop_duplicates(col).sort_values(col)[[col, photo]].values:
            choices.append((f"{NAME[ev, uid]} · photo {rating:.1f}/10", f"{sex}|{uid}"))
    return choices


def show(ev, person, rounds, truth):
    sex, uid = person.split("|")
    d, me, other, partner = ("m", "male_user_id", "female_user_id", "w") if sex == "m" else \
                            ("w", "female_user_id", "male_user_id", "m")
    P, B, priors = predict(ev, int(rounds))
    mine = P[P[me] == uid]
    met, todo = mine[mine.revealed], mine[~mine.revealed].sort_values("now", ascending=False)

    table = pd.DataFrame({
        "Rank": range(1, len(todo) + 1),
        "Candidate": [NAME[ev, u] for u in todo[other]],
        "Photo rating": [f"{a:.1f}" if a == a else "—" for a in todo[f"{partner}_attract"]],
        "Cold start (photos only)": [f"{p:.0%}" for p in todo.before],
        f"Warm start (after {int(rounds)} rounds)": [f"{p:.0%}" for p in todo.now],
    })
    if int(rounds) == 0:                          # nothing learned yet: warm = cold
        table = table.drop(columns=table.columns[-1])
    if truth:
        table["Really matched?"] = ["✅ yes" if y else "❌ no" for y in todo.y_mutual]

    if int(rounds) == 0:
        text = ("**Stage 1 · cold start.** Before the evening YESCA only knows the photo ratings.  \n"
                "Move the slider to play rounds → **stage 2 · warm start**.")
    else:
        y = DIRS[d][0]
        said = ", ".join(f"{NAME[ev, u]} ({'yes' if v else 'no'})" for u, v in zip(met[other], met[y]))
        text = (f"**Stage 2 · warm start.** Already met: {said}.  \n"
                f"Estimated yes-rate of {NAME[ev, uid]}: **{B.loc[mine.index[0], f'{d}_pick']:.0%}** "
                f"(average {priors[y]:.0%}). The popularity of every candidate is updated the same way.")
    return text, table


with gr.Blocks(title="YESCA Speed Dating") as demo:
    gr.Markdown("# YESCA Speed Dating\nWho will click with whom? The models have **never seen** the chosen event.  \n"
                "**Stage 1 · cold start:** ranking from photos only.  **Stage 2 · warm start:** after each round "
                "YESCA learns how picky everyone is and who is popular.")
    events = [(f"Event {ev} · {len(g)} dates", int(ev)) for ev, g in DF.groupby("event_id")]
    with gr.Row():
        event = gr.Dropdown(events, value=events[0][1], label="Event")
        person = gr.Dropdown(people(events[0][1]), value=people(events[0][1])[0][1], label="Dater")
    with gr.Row():
        rounds = gr.Slider(0, MAX_ROUNDS, value=0, step=1, label="Rounds already played")
        truth = gr.Checkbox(label="Show what really happened")
    text = gr.Markdown()
    table = gr.Dataframe(interactive=False, label="Best next dates: most likely mutual matches")

    def new_event(ev):
        choices = people(ev)
        return gr.Dropdown(choices=choices, value=choices[0][1])

    event.change(new_event, event, person)
    for control in (person, rounds, truth):
        control.change(show, [event, person, rounds, truth], [text, table])
    demo.load(show, [event, person, rounds, truth], [text, table])


if __name__ == "__main__":
    demo.launch()
