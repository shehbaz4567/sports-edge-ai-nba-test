# Sports Edge AI — Player Props Research MVP

A multi-sport opportunity evaluation dashboard with paper-bet tracking and conservative bankroll controls. The dashboard reports settled-bet win rate, ROI and win/loss/push counts. It also reports Brier score to track probability accuracy on settled wins and losses (lower is better; 0 is perfect). A probability-band table compares average entered probabilities with observed win rates; small band counts are highly uncertain. The dashboard also displays the number of settled binary outcomes behind each Brier score so a tiny sample is not mistaken for strong evidence. It also breaks settled performance down by sport; pushes and open bets are handled separately. Bet history includes a cumulative settled P/L chart with settlement times shown in Edmonton time. The history table also displays settlement times in Edmonton time while exports preserve UTC timestamps. Sport breakdowns include decided-bet sample sizes and historical maximum drawdown. Settled paper bets are timestamped, and existing SQLite databases receive a safe additive schema update.

## Safety and scope
- Paper trading only. No real-money execution or sportsbook account access.
- FanDuel prices must be manually checked in the user's own eligible FanDuel Canada account.
- An initial NBA Elo baseline and chronological backtest are included. It requires historical game results supplied as CSV and is not yet validated for betting decisions.
- No profit is guaranteed. A positive expected value is only meaningful if the probability estimate is calibrated. The minimum-edge filter compares the estimated win probability with the odds' break-even probability; expected value is reported separately.
- Do not store sportsbook passwords, cookies, payment details or account credentials here.

## NBA Elo baseline
Use **Load free NBA historical dataset** in the NBA Elo lab tab. The app downloads the public CSV from `MrBridgeHQ/mrbridge-datasets` (2016–17 through 2025–26 seasons) and normalizes the score columns. It processes games chronologically, predicts each game before updating ratings, accounts for neutral-site games, and reports accuracy, Brier score and log loss. It is a basic team-strength baseline only; it does not yet include injuries, rest, lineups, player stats or market calibration. The dataset is a third-party community dataset; inspect its provenance and corrections before relying on it.

## Optional PostgreSQL storage (Neon or another PostgreSQL host)

SQLite remains the default when `DATABASE_URL` is not set. To use a persistent external PostgreSQL database, create a PostgreSQL database with your provider and add its connection URL as a private Streamlit secret named `DATABASE_URL`. Prefer the provider's pooled connection URL for normal app traffic. Never paste the URL into source code, GitHub, screenshots, or chat.

For Streamlit Community Cloud, open **Manage app → Settings → Secrets** and add:

```toml
DATABASE_URL = "postgresql://USER:PASSWORD@HOST/DBNAME?sslmode=require"
```

Restart/redeploy the app after saving the secret. On first startup, the app creates the required tables and adds the settlement timestamp column if missing. Existing SQLite records are **not** copied automatically; export a JSON backup and use a deliberate migration/import process before switching a ledger with real history. Keep the original SQLite backup private and unchanged until the PostgreSQL copy is verified. Removing `DATABASE_URL` returns the app to its local SQLite database.

This optional backend does not make Streamlit Community Cloud a persistent scheduler or guarantee 24/7 monitoring. PostgreSQL durability, backup retention, compute sleep/availability, and pricing depend on the database provider and selected plan. Test recovery and backups before relying on it.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501.

## Cloud deployment
The Streamlit app requires an `APP_PASSWORD` secret before it will show the dashboard. In Streamlit Community Cloud, open **Manage app → Settings → Secrets** and add:

```toml
APP_PASSWORD = "choose-a-long-unique-password"
```

Do not commit this password to GitHub or share it. The test repository is public, and its password gate is only a lightweight single-user safeguard, not strong authentication or multi-user account security. Do not store private or sensitive records in this test deployment. Starting bankroll and risk-control settings are stored in the active database alongside the paper ledger (SQLite by default, or PostgreSQL when `DATABASE_URL` is configured). The Bet History tab provides a full JSON backup containing both bets and saved settings; download it regularly and keep it private.

Deploy the Dockerfile or docker-compose stack to a reputable cloud VM/container host. Persist `/app/data` so the SQLite ledger survives restarts. Streamlit Community Cloud should be treated as a demo/test host for this SQLite setup; its local filesystem is not a dependable permanent database and may be deleted at any time. Download a private backup before relying on recorded data. Use HTTPS and stronger authentication or a VPN before production use.

```bash
docker compose up -d --build
```

## Optional phone alerts
Install the ntfy app on your phone, subscribe to a private topic, and set `NTFY_TOPIC` as a secret/environment variable. Keep the topic private; anyone who knows a public topic name may be able to publish to it.

## Optional odds API adapter
Set `ODDS_API_KEY` to use `sports_edge/odds_api.py`. The dashboard lets you select the Canadian (`ca`) or US odds region where supported. Canadian-region prices are from participating bookmakers and are not guaranteed to match FanDuel Canada. Use them only for independent comparison. Confirm current provider sport keys, market availability, licensing and rate limits before production use.

## Five-minute monitoring
This MVP includes the dashboard, ledger and data adapter, but does not yet run a continuous five-minute active-event scheduler. That should be added only after selecting a licensed odds/statistics provider and confirming its rate limits, supported leagues, Canadian market coverage and notification requirements. A scheduler should poll only during scheduled event windows, back off on rate-limit responses, and alert only on newly qualifying or materially changed candidates.

## Risk settings
Default configuration: $100 simulated bankroll, $1 maximum paper stake, $3 daily exposure target, $3 daily stop, and $20 drawdown stop. Set either loss-stop control to $0 to disable that particular stop. These are simulator controls, not a recommendation to gamble. The MVP enforces paper-trading per-bet limits, daily exposure cap, daily loss stop and overall drawdown stop when recording new paper bets. These controls are simulator safeguards only, not a live-money risk engine.


## Player props research (initial version)

The **Player props lab** accepts a CSV of completed player game logs with columns `player`, `stat`, and `value`. It compares manually entered decimal prices from FanDuel Canada and bet365 Canada and reports historical over/under frequencies, push counts, break-even prices, and descriptive historical EV.

This is deliberately a research baseline, not an AI prediction model. It does not adjust for expected minutes, starting role, injuries, opponent, pace, recent role changes, or market movement; it does not automatically retrieve sportsbook prices; and it does not scrape sportsbook apps. A historical hit rate is not a calibrated future probability. Only use data you are permitted to download and reuse.

TheScore's media app advertises scores, box scores and player statistics, but its unofficial feed is not a licensed integration. Its published terms restrict automated extraction and limit content to personal, non-commercial use. This project therefore does not scrape theScore. See theScore's app listing and terms before manually exporting or reusing any content. A licensed statistics and odds provider is required for reliable automated player-prop coverage and exact Canadian sportsbook prices.


## Player props research (development branch)
The Player Props Lab accepts player game logs as CSV with required columns `player`, `stat`, and `value`. Optional columns:
- `game_date`: ISO-style game date; used to sort the latest games chronologically.
- `minutes`: player minutes; enables per-minute production scaled to a manually supplied expected-minutes estimate.
- `opponent`: opponent abbreviation/name; enables a conservative historical player-vs-opponent split when at least three games are present.

The projection is exploratory and is not a calibrated probability. The opponent split is shrunk toward the player's overall historical average and deliberately limited; it does not represent a causal defensive matchup model. It does not account for injuries, lineup changes, role, pace, travel, rest or uncertain playing time. Historical EV is descriptive only and must not be treated as a forecast of profit.

FanDuel Canada and bet365 Canada prices are entered manually by the user. No sportsbook login, scraping, account access or bet placement is implemented.

**Data-source constraint:** NBA.com terms restrict NBA statistics to private non-commercial/news uses and expressly prohibit use in connection with gambling activity. Do not use NBA.com/Stats data as an automated source for this betting-oriented feature without written permission. The app currently requires game logs from a source whose terms permit this use; source licensing and accuracy must be checked before integration.


### Experimental probability and price comparison
The Player Props Lab can convert the historical sample standard deviation and a weighted projection into an experimental normal-approximation OVER/UNDER probability. Integer lines include an estimated push mass using a half-unit continuity correction. The app displays fair odds and compares the experimental probability with manually entered FanDuel Canada and bet365 Canada prices to calculate model-estimated EV.

This is an uncalibrated statistical approximation, not a trained model. Player stat distributions may be skewed or role-dependent, and a small game-log sample can produce unstable estimates. Do not treat positive model-estimated EV as a demonstrated profitable edge. Calibration and walk-forward backtesting against historical closing prices and outcomes are required before the model can support betting decisions.


### Walk-forward backtesting
When dated game logs are uploaded, the Player Props Lab can run an expanding-window walk-forward diagnostic. Each test-game estimate uses only earlier games, with a minimum training window, and reports Brier score, directional accuracy, pushes and individual predictions. This avoids using future game results in the prediction for an earlier game.

The diagnostic uses a fixed user-entered line and an experimental normal approximation. It does not replay historical sportsbook prices, model line movement, or prove that a strategy would have been profitable. Reliable betting validation still requires licensed historical odds, sufficient out-of-sample games, calibration analysis and market-specific evaluation.
