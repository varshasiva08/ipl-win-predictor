import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

import data
from data import FEATURES, load, parse_match
from train import build_models, evaluate, split_by_time


def make_match(deliveries, winner="B", **info):
    first = {"team": "A", "overs": [{"deliveries": [{"runs": {"total": 6}}] * 2}]}
    second = {"team": "B", "overs": [{"deliveries": deliveries}]}
    return {"info": {"overs": 20, "dates": ["2024-04-01"],
                     "outcome": {"winner": winner}, **info},
            "innings": [first, second]}


# ---------- parse_match: scoring rules ----------

def test_wide_does_not_use_a_ball():
    wide = {"runs": {"total": 1}, "extras": {"wides": 1}}
    row = parse_match(make_match([wide]), "m")[0]
    assert row["balls_left"] == 120
    assert row["runs_needed"] == 12


def test_no_ball_does_not_use_a_ball():
    no_ball = {"runs": {"total": 1}, "extras": {"noballs": 1}}
    assert parse_match(make_match([no_ball]), "m")[0]["balls_left"] == 120


def test_byes_use_a_ball():
    bye = {"runs": {"total": 1}, "extras": {"byes": 1}}
    assert parse_match(make_match([bye]), "m")[0]["balls_left"] == 119


def test_wicket_is_counted():
    out = {"runs": {"total": 0}, "wickets": [{"kind": "bowled"}]}
    assert parse_match(make_match([out]), "m")[0]["wickets_left"] == 9


def test_retired_hurt_is_not_a_wicket():
    retired = {"runs": {"total": 0}, "wickets": [{"kind": "retired hurt"}]}
    assert parse_match(make_match([retired]), "m")[0]["wickets_left"] == 10


def test_winning_ball_is_excluded():
    six = {"runs": {"total": 6}}
    assert len(parse_match(make_match([six, six, six]), "m")) == 2


def test_all_out_state_is_excluded():
    out = {"runs": {"total": 0}, "wickets": [{"kind": "bowled"}]}
    rows = parse_match(make_match([out] * 10 + [{"runs": {"total": 0}}]), "m")
    assert len(rows) == 9
    assert min(r["wickets_left"] for r in rows) == 1


# ---------- parse_match: features ----------

def test_run_rates_are_computed_per_over():
    # First innings 12 -> target 13. After 2 balls of 3 runs: 6 scored, 7 needed.
    three = {"runs": {"total": 3}}
    row = parse_match(make_match([three, three]), "m")[1]
    assert row["runs_needed"] == 7
    assert row["balls_left"] == 118
    assert row["current_rr"] == pytest.approx(6 * 6 / 2)
    assert row["required_rr"] == pytest.approx(7 * 6 / 118)


def test_target_falls_back_to_first_innings_plus_one():
    row = parse_match(make_match([{"runs": {"total": 0}}]), "m")[0]
    assert row["target"] == 13


def test_explicit_target_is_used():
    match = make_match([{"runs": {"total": 0}}])
    match["innings"][1]["target"] = {"runs": 150}
    assert parse_match(match, "m")[0]["target"] == 150


def test_label_marks_chasing_team_win_and_loss():
    ball = {"runs": {"total": 0}}
    assert parse_match(make_match([ball], winner="B"), "m")[0]["won"] == 1
    assert parse_match(make_match([ball], winner="A"), "m")[0]["won"] == 0


def test_renamed_franchise_is_normalised():
    match = make_match([{"runs": {"total": 0}}])
    match["innings"][1]["team"] = "Delhi Daredevils"
    assert parse_match(match, "m")[0]["team"] == "Delhi Capitals"


# ---------- parse_match: matches that are skipped ----------

def test_rain_affected_match_is_skipped():
    match = make_match([{"runs": {"total": 1}}],
                       outcome={"winner": "B", "method": "D/L"})
    assert parse_match(match, "m") == []


def test_tie_or_no_result_is_skipped():
    match = make_match([{"runs": {"total": 1}}], outcome={"result": "tie"})
    assert parse_match(match, "m") == []


def test_non_t20_length_is_skipped():
    assert parse_match(make_match([{"runs": {"total": 1}}], overs=10), "m") == []


def test_match_without_second_innings_is_skipped():
    match = make_match([{"runs": {"total": 1}}])
    match["innings"] = match["innings"][:1]
    assert parse_match(match, "m") == []


# ---------- load and download ----------

def test_load_reads_json_files(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.json").write_text(
            json.dumps(make_match([{"runs": {"total": 0}}])), encoding="utf-8")
    df = load(tmp_path)
    assert set(df.match_id) == {"a", "b"}
    assert set(FEATURES) <= set(df.columns)


def test_load_raises_when_folder_has_no_usable_matches(tmp_path):
    with pytest.raises(ValueError):
        load(tmp_path)


def test_download_retries_then_succeeds(monkeypatch, tmp_path):
    import io
    import zipfile
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("m.json", "{}")
    calls = []

    class Response:
        content = buffer.getvalue()

        def raise_for_status(self):
            pass

    def fake_get(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise requests.ConnectionError
        return Response()

    monkeypatch.setattr(data.requests, "get", fake_get)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    data.download(dest=tmp_path)
    assert len(calls) == 3
    assert (tmp_path / "m.json").exists()


def test_download_gives_up_after_last_retry(monkeypatch, tmp_path):
    def fail(url, timeout):
        raise requests.ConnectionError

    monkeypatch.setattr(data.requests, "get", fail)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    with pytest.raises(requests.ConnectionError):
        data.download(dest=tmp_path, retries=2)


# ---------- split ----------

def test_split_keeps_matches_apart():
    df = pd.DataFrame({"match_id": [i for i in range(10) for _ in range(3)],
                       "date": [f"2024-01-{i + 1:02d}" for i in range(10) for _ in range(3)]})
    train, test = split_by_time(df)
    assert not set(train.match_id) & set(test.match_id)
    assert train.date.max() < test.date.min()


def test_split_sizes_follow_test_share():
    df = pd.DataFrame({"match_id": [i for i in range(10) for _ in range(3)],
                       "date": [f"2024-01-{i + 1:02d}" for i in range(10) for _ in range(3)]})
    _, test = split_by_time(df, test_share=0.3)
    assert test.match_id.nunique() == 3


# ---------- models ----------

def synthetic_chases(n_matches=60, seed=0):
    """Chases where the win label depends on the required run rate."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        target = int(rng.integers(120, 220))
        strength = rng.normal(8.5, 1.5)
        won = int(strength * 20 > target)
        for balls in range(1, 115, 6):
            runs = int(strength * balls / 6)
            needed, left = max(target - runs, 1), 120 - balls
            rows.append({"match_id": str(m), "team": "Team B", "date": f"2024-{(m % 12) + 1:02d}-01",
                         "target": target, "runs_needed": needed,
                         "balls_left": left, "wickets_left": int(rng.integers(2, 10)),
                         "current_rr": runs * 6 / balls, "required_rr": needed * 6 / left,
                         "won": won})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained():
    df = synthetic_chases()
    train, test = split_by_time(df)
    models = build_models()
    for model in models.values():
        model.fit(train[FEATURES], train.won)
    return models, test


def test_build_models_has_baseline_and_ensemble():
    assert set(build_models()) == {"Logistic regression (baseline)", "RF + GB ensemble"}


def test_probabilities_are_valid(trained):
    models, test = trained
    for model in models.values():
        prob = model.predict_proba(test[FEATURES])[:, 1]
        assert ((prob >= 0) & (prob <= 1)).all()


def test_evaluate_returns_sensible_metrics(trained):
    models, test = trained
    scores = evaluate(models["Logistic regression (baseline)"], test)
    assert set(scores) == {"accuracy", "roc_auc", "brier"}
    assert 0 <= scores["accuracy"] <= 1
    assert scores["roc_auc"] > 0.5
    assert scores["brier"] < 0.25  # better than always guessing 50%


def test_fewer_runs_needed_raises_win_probability(trained):
    models, _ = trained
    easy = pd.DataFrame([[180, 20, 30, 8, 8.0, 4.0]], columns=FEATURES)
    hard = pd.DataFrame([[180, 100, 30, 3, 8.0, 20.0]], columns=FEATURES)
    for model in models.values():
        assert model.predict_proba(easy)[0, 1] > model.predict_proba(hard)[0, 1]


# ---------- dashboard ----------

def test_app_renders_without_errors(trained, tmp_path, monkeypatch):
    import joblib
    from streamlit.testing.v1 import AppTest

    models, test = trained
    joblib.dump({"model": models["RF + GB ensemble"],
                 "scores": {"RF + GB ensemble": evaluate(models["RF + GB ensemble"], test)},
                 "test": test}, tmp_path / "model.joblib")
    shutil.copy(Path(__file__).parent / "app.py", tmp_path / "app.py")
    shutil.copy(Path(__file__).parent / "data.py", tmp_path / "data.py")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 3