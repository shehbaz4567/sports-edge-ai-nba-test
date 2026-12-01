# Sports Edge AI — Paper-trading MVP

A multi-sport opportunity evaluation dashboard with paper-bet tracking and conservative bankroll controls. The dashboard reports settled-bet win rate, ROI and win/loss/push counts. It also reports Brier score to track probability accuracy on settled wins and losses (lower is better; 0 is perfect). A probability-band table compares average entered probabilities with observed win rates; small band counts are highly uncertain. The dashboard also displays the number of settled binary outcomes behind each Brier score so a tiny sample is not mistaken for strong evidence. It also breaks settled performance down by sport; pushes and open bets are handled separately. Bet history includes a cumulative settled P/L chart with settlement times shown in Edmonton time. The history table also displays settlement times in Edmonton time while exports preserve UTC timestamps. Sport breakdowns include decided-bet sample sizes and historical maximum drawdown. Settled paper bets are timestamped, and existing SQLite databases receive a safe additive schema update.

## Safety and scope
- Paper trading only. No real-money execution or sportsbook account access.
- FanDuel prices must be manually checked in the user's own eligible FanDuel Canada account.
- An initial NBA Elo baseline and chronological backtest are included. It requires historical game results supplied as CSV and is not yet validated for betting decisions.
- The NBA odds lab validates complete two-outcome moneyline quotes, calculates no-vig probabilities and overround, compares model probability with market probability, and reports model EV separately.
- Chronological Elo backtests now attach pre-game team rest days, back-to-back flags, and indicators for whether prior schedule history was observed. These are diagnostic features only; the current Elo probabilities do not yet apply fatigue coefficients.
- Backtests also attach prior-five-game win rate, average point differential, and sample count for each team. These rolling form features are diagnostic only, use only earlier calendar dates (same-day results are held out as a batch when tip-off times are unavailable), and are calculated before results are added to history.
- When multiple bookmakers return prices for the same event, the dashboard reports median no-vig market probability, the observed quote range, and the best listed price on each side. Best prices may come from different bookmakers and are not guaranteed executable.
- No profit is guaranteed. A positive expected value is only meaningful if the probability estimate is calibrated. The minimum-edge filter compares the estimated win probability with the odds' break-even probability; expected value is reported separately.
- Do not store sportsbook passwords, cookies, payment details or account credentials here.

## NBA Elo and feature evaluation
Use **Load free NBA historical dataset** in the NBA Elo lab tab for the public CSV baseline (2016–17 through 2025–26 seasons). To include the active season, choose **Load historical + current NBA season results**; this additionally requests completed games from API Ninjas' Basketball API for the current season, then appends them after the historical seasons before re-running the chronological model. API Ninjas documents current-season schedules and final scores on its free tier, with 50 games per page and offset pagination; an API key is required. Create a key at https://api-ninjas.com/api/basketball and store it privately as `NBA_DATA_API_KEY` in the app environment or Streamlit Secrets. The key is never written to the repository. API Ninjas states that commercial use is not permitted on its free tier; review its current plan, quota and terms before any commercial deployment. If no key is configured, continue using the historical CSV option; the app will not silently substitute old results. The adapter filters to completed regular-season and postseason games with valid scores and recognized team names; preseason exhibitions are excluded to keep the current-season inputs consistent with the Elo baseline.

The backtest also records pre-game rest days, back-to-back flags, and prior-five-game win rate/point differential. Same-calendar-day results are batched for both Elo rating updates and form features, so one game cannot leak into another game's pre-game prediction. These diagnostics are not automatically treated as predictive signals. The separate feature-evaluation experiment fits a regularized logistic adjustment using earlier seasons only, then compares it with the Elo probabilities on a later untouched season. Scaling and coefficients are learned before the test season; the adjustment stays fixed during that season while Elo ratings update after each completed game. Review Brier score and log loss (lower is better), not accuracy alone. The evaluation also reports expected calibration error and reliability bins comparing predicted probabilities with observed win rates; smaller calibration error is better, though bin estimates can be noisy with few games. The app also reports a recent multi-season expanding walk-forward evaluation: each test season gets a fresh model trained only on earlier seasons, with pooled and per-season metrics. Paired date-block bootstrap intervals compare feature-model-minus-Elo differences for Brier score, log loss, and accuracy; complete calendar dates are resampled together to preserve same-day game clustering. Negative Brier/log-loss differences and positive accuracy differences favour the feature model. These intervals quantify uncertainty within the historical test sample; they do not correct for unobserved seasons, data-source bias, model-selection effects, or guarantee future performance. This is historical validation, not proof of future performance or betting profitability.

The dataset is a third-party community dataset; inspect its provenance and corrections before relying on it. The current experiment does not include injuries, lineups, player-level stats, or a calibrated sportsbook-market model. The live NBA odds comparison is disabled when the loaded ratings snapshot is more than 30 calendar days old, has an unknown date, or is dated in the future. The current public historical CSV ends with the 2025–26 season, so it is expected to be treated as stale during the 2026–27 season until newer completed results are available. This prevents old offseason-adjusted ratings from being presented as current betting edges.

## Optional PostgreSQL storage (Neon or another PostgreSQL host)

SQLite remains the default when `DATABASE_URL` is not set. To use a persistent external PostgreSQL database, create a PostgreSQL database with your provider and add its connection URL as a private Streamlit secret named `DATABASE_URL`. Prefer the provider's pooled connection URL for normal app traffic. Never paste the URL into source code, GitHub, screenshots, or chat.

For Streamlit Community Cloud, open **Manage app → Settings → Secrets** and add:

```toml
DATABASE_URL = "postgresql://USER:PASSWORD@HOST/DBNAME?sslmode=require"
```

Restart/redeploy the app after saving the secret. On first startup, the app creates the required tables and adds the settlement timestamp column if missing. Existing SQLite records are **not** copied automatically; export a JSON backup and use a deliberate migration/import process before switching a ledger with real history. Keep the original SQLite backup private and unchanged until the PostgreSQL copy is verified. Removing `DATABASE_URL` returns the app to its local SQLite database.

This optional backend does not make Streamlit Community Cloud a persistent scheduler or guarantee 24/7 monitoring. PostgreSQL durability, backup retention, compute sleep/availability, and pricing depend on the database provider and selected plan. Test recovery and backups before relying on it.

## Run locally
The app requires an `APP_PASSWORD` environment variable (or Streamlit secret) even for local use. Set one in your terminal before launching:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export APP_PASSWORD="choose-a-long-unique-password"  # macOS/Linux
streamlit run app.py
```

On Windows PowerShell, use `$env:APP_PASSWORD = "choose-a-long-unique-password"` before `streamlit run app.py`. Do not put the password in source code or commit it to GitHub.

Open http://localhost:8501.

## Cloud deployment
The Streamlit app requires an `APP_PASSWORD` secret before it will show the dashboard. In Streamlit Community Cloud, open **Manage app → Settings → Secrets** and add:

```toml
APP_PASSWORD = "choose-a-long-unique-password"
```

Do not commit this password to GitHub or share it. The test repository is public, and its password gate is only a lightweight single-user safeguard, not strong authentication or multi-user account security. Do not store private or sensitive records in this test deployment. Starting bankroll and risk-control settings are stored in the active database alongside the paper ledger (SQLite by default, or PostgreSQL when `DATABASE_URL` is configured). The Bet History tab provides a full JSON backup containing both bets and saved settings; download it regularly and keep it private.

Deploy the Dockerfile or docker-compose stack to a reputable cloud VM/container host. Persist `/app/data` so the SQLite ledger survives restarts. Streamlit Community Cloud should be treated as a demo/test host for this SQLite setup; its local filesystem is not a dependable permanent database and may be deleted at any time. Download a private backup before relying on recorded data. Use HTTPS and stronger authentication or a VPN before production use.

For Docker Compose, create a private `.env` file beside `docker-compose.yml` (never commit it) and set at least:

```dotenv
APP_PASSWORD=use-a-long-unique-password
# Optional persistent PostgreSQL backend:
# DATABASE_URL=postgresql://USER:PASSWORD@HOST/DBNAME?sslmode=require
# Optional integrations:
# NBA_DATA_API_KEY=your-api-ninjas-key
# ODDS_API_KEY=your-odds-api-key
# NTFY_TOPIC=your-private-topic
```

Copy `.env.example` to `.env`, replace the placeholder password, and add optional credentials only if you use those integrations. The Compose file passes these variables into the container. Keep `.env` private and restrict access to the host; do not put credentials in GitHub or screenshots. For safer default exposure, Compose binds port 8501 to the host loopback interface only (`127.0.0.1`); put a TLS-enabled reverse proxy (such as Caddy or Nginx) or a VPN in front of it for remote access. Do not change the bind address to all interfaces unless you have separately secured HTTPS and network access. The Compose service also checks Streamlit's local health endpoint every 30 seconds and marks the container unhealthy after repeated failed checks.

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
