"""Train and evaluate the win-probability ensemble. Run: python train.py"""
import joblib
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import FEATURES, download, load, RAW


def split_by_time(df, test_share=0.2):
    """Newest matches form the test set; no match appears on both sides."""
    matches = df[["match_id", "date"]].drop_duplicates().sort_values(["date", "match_id"])
    test_ids = set(matches.tail(int(len(matches) * test_share)).match_id)
    is_test = df.match_id.isin(test_ids)
    return df[~is_test], df[is_test]


def build_models():
    ensemble = VotingClassifier([
        ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=50,
                                      random_state=42, n_jobs=-1)),
        ("gb", GradientBoostingClassifier(n_estimators=150, max_depth=3,
                                          learning_rate=0.05, random_state=42)),
    ], voting="soft")
    return {
        "Logistic regression (baseline)":
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "RF + GB ensemble": ensemble,
    }


def evaluate(model, test):
    prob = model.predict_proba(test[FEATURES])[:, 1]
    return {"accuracy": accuracy_score(test.won, prob > 0.5),
            "roc_auc": roc_auc_score(test.won, prob),
            "brier": brier_score_loss(test.won, prob)}


def main():
    if not list(RAW.glob("*.json")):
        download()
    df = load()
    train, test = split_by_time(df)
    print(f"{df.match_id.nunique()} matches, {len(df)} deliveries")
    models, scores = build_models(), {}
    for name, model in models.items():
        model.fit(train[FEATURES], train.won)
        scores[name] = evaluate(model, test)
        print(name, {k: round(v, 3) for k, v in scores[name].items()})
    joblib.dump({"model": models["RF + GB ensemble"], "scores": scores,
                 "test": test}, "model.joblib")


if __name__ == "__main__":
    main()
