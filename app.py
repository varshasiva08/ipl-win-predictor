"""Dashboard. Run: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve

from data import FEATURES

st.set_page_config(page_title="T20 Win Probability", layout="wide")
st.title("IPL chase win probability")


@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("No model found. Run `python train.py` first.")
    st.stop()

model, test = bundle["model"], bundle["test"]
replay, what_if, quality = st.tabs(["Match replay", "What if", "Model quality"])

with replay:
    matches = test.drop_duplicates("match_id").sort_values("date", ascending=False)
    labels = {r.match_id: f"{r.date}: {r.team} chasing {r.target}"
              for r in matches.itertuples()}
    chosen = st.selectbox("Unseen match", list(labels), format_func=labels.get)
    game = test[test.match_id == chosen]
    prob = model.predict_proba(game[FEATURES])[:, 1]
    st.line_chart(pd.DataFrame({"Chasing team win %": prob * 100}))
    st.caption("Horizontal axis: deliveries bowled in the chase.")
    st.write("Result:", "chase won" if game.won.iloc[0] else "chase failed")

with what_if:
    target = st.number_input("Target", 50, 300, 180)
    score = st.number_input("Current score", 0, int(target) - 1, min(90, int(target) - 1))
    balls = st.slider("Balls bowled", 1, 119, 60)
    wickets = st.slider("Wickets lost", 0, 9, 3)
    needed, left = target - score, 120 - balls
    row = pd.DataFrame([[target, needed, left, 10 - wickets,
                         score * 6 / balls, needed * 6 / left]], columns=FEATURES)
    st.metric("Win probability", f"{model.predict_proba(row)[0, 1]:.0%}")

with quality:
    st.dataframe(pd.DataFrame(bundle["scores"]).T)
    st.caption("Lower Brier score is better. Tested on the newest 20% of matches.")
    observed, predicted = calibration_curve(
        test.won, model.predict_proba(test[FEATURES])[:, 1], n_bins=10)
    st.line_chart(pd.DataFrame({"predicted": predicted, "observed": observed,
                                "perfect": predicted}).set_index("predicted"))
