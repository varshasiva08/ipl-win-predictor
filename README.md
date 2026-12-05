# IPL chase win probability

Ball-by-ball win probability for the chasing team, using Cricsheet data.

    pip install -r requirements.txt
    pytest
    python train.py        # downloads data, trains, prints scores
    streamlit run app.py

If the download fails, get ipl_json.zip from https://cricsheet.org/downloads/
and unzip it into data/raw/.

Limitations: ignores venue, players and pitch; skips rain-affected and tied games.
