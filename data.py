"""Download IPL ball-by-ball data from Cricsheet and build chase features."""
import io
import json
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

URL = "https://cricsheet.org/downloads/ipl_json.zip"
RAW = Path("data/raw")
FEATURES = ["target", "runs_needed", "balls_left", "wickets_left",
            "current_rr", "required_rr"]
# Franchises that were renamed
TEAM_NAMES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}


def download(url=URL, dest=RAW, retries=3):
    """Download and unzip the match files, retrying with backoff."""
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            dest.mkdir(parents=True, exist_ok=True)
            zipfile.ZipFile(io.BytesIO(response.content)).extractall(dest)
            return
        except (requests.RequestException, zipfile.BadZipFile):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def parse_match(match, match_id):
    """Return one row per delivery of the chase, or [] if the match is unusable."""
    info, innings = match["info"], match.get("innings", [])
    outcome = info.get("outcome", {})
    # Skip ties, no-results, rain-adjusted games and non-T20 lengths
    if ("winner" not in outcome or "method" in outcome
            or len(innings) < 2 or info.get("overs") != 20):
        return []

    first_total = sum(d["runs"]["total"]
                      for o in innings[0]["overs"] for d in o["deliveries"])
    target = innings[1].get("target", {}).get("runs", first_total + 1)
    team = innings[1]["team"]
    winner = outcome["winner"]
    runs = wickets = balls = 0
    rows = []

    for over in innings[1]["overs"]:
        for ball in over["deliveries"]:
            runs += ball["runs"]["total"]
            wickets += sum(w["kind"] not in ("retired hurt", "retired not out")
                           for w in ball.get("wickets", []))
            extras = ball.get("extras", {})
            if "wides" not in extras and "noballs" not in extras:
                balls += 1
            needed, left = target - runs, 120 - balls
            # Finished states reveal the result, so they are not training rows
            if needed <= 0 or left <= 0 or wickets >= 10:
                continue
            rows.append({
                "match_id": match_id,
                "date": info["dates"][0],
                "team": TEAM_NAMES.get(team, team),
                "target": target,
                "runs_needed": needed,
                "balls_left": left,
                "wickets_left": 10 - wickets,
                "current_rr": runs * 6 / max(balls, 1),
                "required_rr": needed * 6 / left,
                "won": int(winner == team),
            })
    return rows


def load(folder=RAW):
    rows = []
    for path in sorted(Path(folder).glob("*.json")):
        rows += parse_match(json.loads(path.read_text(encoding="utf-8")), path.stem)
    if not rows:
        raise ValueError(f"No usable matches found in {folder}")
    return pd.DataFrame(rows)
