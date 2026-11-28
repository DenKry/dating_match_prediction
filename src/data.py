"""Step 1 - download the MixMoSa data and build the modelling table.

One row = one 8-minute speed date (man, woman, event).
Inputs are only things known BEFORE the date: questionnaire, photo ratings, event info.
Targets: does he like her, does she like him, and both (= a mutual match).

Run:  python src/data.py   ->  data_processed/pairs.csv
"""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "mixmosa" / "csv"
PAIRS = ROOT / "data_processed" / "pairs.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA_URL = "https://github.com/dankras/mixmosa-anonymized-data.git"

TARGETS = ["y_mutual", "y_m_likes", "y_w_likes"]

# questionnaire columns we use -> short names
PROFILE = {
    "age": "age", "iq_share_correct": "iq",
    "agreeableness": "agreeableness", "conscientiousness": "conscientiousness",
    "extraversion": "extraversion", "neuroticism": "neuroticism", "openness": "openness",
    "avg_physical_attractiveness_rating": "attract", "height_inches": "height",
    "income_bucket": "income", "nicotine_score": "nicotine", "alcohol_score": "alcohol",
    "marijuana_score": "marijuana", "has_used_psychedelics": "psychedelics",
    "behavioral_health_score": "health", "sex_partners_score": "sex_partners",
    "get_along_well_with_family_score": "family", "political_tolerance_score": "pol_tolerance",
    "ethnicity_importance_score": "eth_importance", "religion_importance_score": "rel_importance",
    "politics_importance_score": "pol_importance", "num_children_wanted_score": "kids_wanted",
    "already_has_kids": "has_kids", "casual_sex_score": "casual_sex",
    "hard_work_and_success_belief_score": "hard_work",
}

# traits where "how different are they" (|man - woman|) may matter for compatibility
SIMILARITY = ["age", "iq", "agreeableness", "conscientiousness", "extraversion", "neuroticism",
              "openness", "attract", "income", "alcohol", "marijuana", "health", "kids_wanted",
              "casual_sex", "pol_tolerance", "hard_work", "sex_partners"]


def download():
    if not RAW.exists():
        subprocess.run(["git", "clone", "--depth", "1", DATA_URL, str(RAW.parent)], check=True)


def load_people():
    """One row per person: questionnaire + statistics of their photo ratings."""
    users = pd.read_csv(RAW / "user_features.csv").set_index("user_id")
    people = users[list(PROFILE)].rename(columns=PROFILE)
    people["bisexual"] = (users["attracted_to"] == "everyone").astype(float)

    ratings = pd.read_csv(RAW / "picture_ratings.csv")
    ratings = ratings[ratings.fail_reason.isna()]          # drop blurry / fake / invalid photos
    people = people.join(ratings.groupby("user_id").rating.agg(attract_std="std", n_ratings="count"))

    people["questionnaire_missing"] = people.iq.isna().astype(float)
    return people


def build_pairs():
    dates = pd.read_csv(RAW / "interactions.csv")
    events = pd.read_csv(RAW / "events.csv").set_index("id")
    people = load_people()

    # reindex (not .loc): one dater has no profile row -> NaN features
    man = people.add_prefix("m_").reindex(dates.male_user_id).reset_index(drop=True)
    woman = people.add_prefix("w_").reindex(dates.female_user_id).reset_index(drop=True)
    df = pd.concat([dates[["event_id", "male_user_id", "female_user_id"]], man, woman], axis=1)

    # pair features
    df["age_diff"] = df.m_age - df.w_age
    df["height_diff"] = df.m_height - df.w_height
    df["attract_diff"] = df.m_attract - df.w_attract
    df["attract_sum"] = df.m_attract + df.w_attract
    for c in SIMILARITY:
        df[f"absdiff_{c}"] = (df[f"m_{c}"] - df[f"w_{c}"]).abs()
    df["kids_conflict"] = ((df.m_kids_wanted == 0) != (df.w_kids_wanted == 0)).astype(float)
    df.loc[df.m_kids_wanted.isna() | df.w_kids_wanted.isna(), "kids_conflict"] = np.nan

    # event features (known in advance: who registered, the age range of the event)
    df["n_men"] = df.groupby("event_id").male_user_id.transform("nunique")
    df["n_women"] = df.groupby("event_id").female_user_id.transform("nunique")
    ev = events.reindex(df.event_id).reset_index(drop=True)
    df["m_age_in_bracket"] = (df.m_age - ev.min_age_men) / (ev.max_age_men - ev.min_age_men)
    df["w_age_in_bracket"] = (df.w_age - ev.min_age_women) / (ev.max_age_women - ev.min_age_women)

    df["y_mutual"] = dates.mutual_interest.astype(int)
    df["y_m_likes"] = dates.does_male_like_female.astype(int)
    df["y_w_likes"] = dates.does_female_like_male.astype(int)
    return df


def feature_groups(df):
    """Feature columns split into man / woman / pair (the two-tower network needs the split)."""
    man = [c for c in df.columns if c.startswith("m_")]
    woman = [c for c in df.columns if c.startswith("w_")]
    other = ["event_id", "male_user_id", "female_user_id"] + TARGETS
    pair = [c for c in df.columns if c not in man + woman + other]
    return {"man": man, "woman": woman, "pair": pair}


def load_pairs():
    """The modelling table and the list of the 84 input features."""
    if not PAIRS.exists():
        main()
    df = pd.read_csv(PAIRS)
    g = feature_groups(df)
    return df, g["man"] + g["woman"] + g["pair"]


def main():
    download()
    df = build_pairs()
    PAIRS.parent.mkdir(exist_ok=True)
    df.to_csv(PAIRS, index=False)
    n_features = sum(len(cols) for cols in feature_groups(df).values())
    print(f"{len(df)} dates, {df.event_id.nunique()} events, {n_features} features")
    print(df[TARGETS].mean().round(3).to_string())


if __name__ == "__main__":
    main()
