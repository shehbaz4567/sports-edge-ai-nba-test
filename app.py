import streamlit as st
import hmac
import os
import pandas as pd
from datetime import datetime, timezone
from sports_edge.core import evaluate_candidate, kelly_fraction, paper_stake_error
from sports_edge.storage import init_db, add_bet, load_bets, update_result, bankroll_summary, risk_status, get_setting, set_setting, export_backup, restore_backup, performance_summary, performance_by_sport, calibration_by_probability, database_backend
from sports_edge.notify import send_ntfy
from sports_edge.odds_api import fetch_odds, SPORT_KEYS, quote_freshness
from sports_edge.elo import backtest_games, backtest_holdout, predict_matchup, regress_ratings_to_mean
from sports_edge.feature_eval import evaluate_feature_model, evaluate_walk_forward
from sports_edge.market import two_way_market, compare_model_to_market, summarize_book_quotes
from sports_edge.datasets import load_nba_history, nba_team_code
from sports_edge.freshness import model_age_days, model_is_fresh
from sports_edge.nba_results import fetch_current_nba_results

st.set_page_config(page_title="Sports Edge AI", page_icon="🏟️", layout="wide")


def config_value(name, default=""):
    """Read deployment configuration from environment variables or Streamlit secrets."""
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, default)).strip()
    except Exception:
        return default


# The test repository and its Streamlit app are public; require a private app password.
app_password = config_value("APP_PASSWORD")
if not app_password:
    st.error("App access is locked. The owner must add APP_PASSWORD to Streamlit Secrets before using this dashboard.")
    st.info("In Streamlit Community Cloud, open this app's Settings → Secrets and add: APP_PASSWORD = \"choose-a-long-unique-password\"")
    st.stop()

if not st.session_state.get("authenticated", False):
    st.title("🏟️ Sports Edge AI")
    with st.form("app_login"):
        entered_password = st.text_input("App password", type="password")
        login = st.form_submit_button("Unlock dashboard")
    if login:
        if hmac.compare_digest(entered_password, app_password):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()

with st.sidebar:
    if st.button("Lock dashboard"):
        st.session_state["authenticated"] = False
        st.rerun()

init_db()

SPORTS = ["NBA Basketball", "NHL Hockey", "NFL Football", "Soccer", "MLB Baseball", "UFC / MMA"]
st.title("🏟️ Sports Edge AI")
st.caption("Paper-trading MVP • FanDuel price verification is manual • No real-money execution")

stored_bankroll = get_setting("starting_bankroll", "100.0")
try:
    bankroll_default = max(0.0, float(stored_bankroll))
except (TypeError, ValueError):
    bankroll_default = 100.0

def saved_number(key, default, minimum=0.0):
    try:
        return max(minimum, float(get_setting(key, str(default))))
    except (TypeError, ValueError):
        return float(default)

with st.sidebar:
    st.header("Bankroll controls")
    has_paper_history = not load_bets().empty
    bankroll = st.number_input(
        "Starting paper bankroll (CAD)",
        min_value=0.0,
        value=saved_number("starting_bankroll", 100.0),
        step=5.0,
        disabled=has_paper_history,
        help="Locked after the first paper bet so historical profit/loss is not rewritten.",
    )
    if has_paper_history:
        st.caption("Starting bankroll is locked because this ledger already contains paper bets.")
    max_bet = st.number_input("Maximum stake per bet (CAD)", min_value=0.0, value=saved_number("max_bet", 1.0), step=0.25)
    daily_cap = st.number_input("Maximum daily exposure (CAD, 0 disables)", min_value=0.0, value=saved_number("daily_cap", 3.0), step=0.5)
    daily_stop = st.number_input("Daily loss stop (CAD, 0 disables)", min_value=0.0, value=saved_number("daily_stop", 3.0), step=0.5)
    drawdown_limit = st.number_input("Overall drawdown stop (CAD, 0 disables)", min_value=0.0, value=saved_number("drawdown_limit", 20.0), step=1.0)
    min_edge = st.slider("Minimum estimated edge (%)", 0.0, 15.0, saved_number("min_edge", 3.0))
    for key, value in {
        "starting_bankroll": bankroll,
        "max_bet": max_bet,
        "daily_cap": daily_cap,
        "daily_stop": daily_stop,
        "drawdown_limit": drawdown_limit,
        "min_edge": min_edge,
    }.items():
        set_setting(key, value)
    st.divider()
    st.caption("Settings are saved in the app database. Community Cloud storage may reset; export your ledger regularly. This is a simulator, not a profit guarantee.")

summary = bankroll_summary(bankroll)
risk = risk_status(bankroll, daily_cap, daily_stop, drawdown_limit)
c1,c2,c3,c4 = st.columns(4)
c1.metric("Paper bankroll", f"${summary['bankroll']:.2f}")
c2.metric("Settled P/L", f"${summary['pnl']:+.2f}")
c3.metric("Open exposure", f"${summary['open_stakes']:.2f}")
c4.metric("Settled bets", str(summary["settled"]))
performance = performance_summary()
p1, p2, p3, p4, p5 = st.columns(5)
p1.metric("Win rate (decided bets)", "—" if performance["win_rate"] is None else f"{performance['win_rate'] * 100:.1f}%")
p2.metric("Paper ROI", "—" if performance["roi"] is None else f"{performance['roi'] * 100:+.1f}%")
p3.metric("W / L / Push", f"{performance['wins']} / {performance['losses']} / {performance['pushes']}")
p4.metric("Max historical drawdown", f"${performance['max_drawdown']:.2f}")
p5.metric("Brier score", "—" if performance["brier_score"] is None else f"{performance['brier_score']:.3f}")
st.caption(f"Brier score sample: {performance['calibration_bets']} settled wins/losses. Treat small samples as preliminary.")
st.caption("Performance uses settled paper bets only. Win rate and Brier score exclude pushes and open bets; ROI is net settled profit/loss divided by settled stakes. Lower Brier scores are better (0 is perfect); small samples are unreliable. Historical paper results do not predict future performance.")
calibration_rows = calibration_by_probability()
if calibration_rows:
    st.markdown("**Probability calibration by band**")
    calibration_frame = pd.DataFrame(calibration_rows)
    calibration_frame["Average predicted win rate"] = calibration_frame["Average predicted win rate"].map(lambda value: f"{value:.1%}")
    calibration_frame["Observed win rate"] = calibration_frame["Observed win rate"].map(lambda value: f"{value:.1%}")
    st.dataframe(calibration_frame, use_container_width=True, hide_index=True)
    st.caption("Compares the average probability entered with the actual win rate in each band. Bands with few bets are noisy; this is descriptive, not proof that probabilities are calibrated.")

sport_performance = performance_by_sport()
if sport_performance:
    st.markdown("**Performance by sport**")
    sport_frame = pd.DataFrame(sport_performance)
    sport_frame["Win rate"] = sport_frame["Win rate"].map(lambda value: "—" if pd.isna(value) else f"{value:.1%}")
    sport_frame["ROI"] = sport_frame["ROI"].map(lambda value: "—" if pd.isna(value) else f"{value:+.1%}")
    sport_frame["Max drawdown (CAD)"] = sport_frame["Max drawdown (CAD)"].map(lambda value: f"${value:.2f}")
    sport_frame["Brier score"] = sport_frame["Brier score"].map(lambda value: "—" if pd.isna(value) else f"{value:.3f}")
    sport_frame["Brier score"] = sport_frame.apply(lambda row: f"{row['Brier score']} (n={row['Calibration bets']})" if row["Calibration bets"] > 0 else "—", axis=1)
    st.dataframe(sport_frame, use_container_width=True, hide_index=True)
    st.caption("Decided-bet counts show the sample size behind each win rate. Small samples are highly uncertain; compare results over a larger number of settled bets before drawing conclusions.")

if risk["halted"]:
    st.error("PAPER-TRADING STOP ACTIVE: " + risk["reason"] + ". New paper bets are blocked.")
else:
    st.caption("Today exposure: $" + format(risk["today_exposure"], ".2f") + " | Today settled P/L: $" + format(risk["today_pnl"], "+.2f"))

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Opportunity scanner", "Paper bet entry", "Bet history", "System & deployment", "Live odds", "NBA Elo lab"])

with tab1:
    st.subheader("Evaluate a potential opportunity")
    st.info("Enter the current FanDuel price only after checking it in your own Alberta-eligible FanDuel account. Probability is an estimate you supply or import from a separately validated model; the MVP does not invent predictions.")
    with st.form("candidate"):
        a,b,c = st.columns(3)
        sport = a.selectbox("Sport", SPORTS)
        event = b.text_input("Event / matchup", placeholder="Team A vs Team B")
        market = c.text_input("Market / selection", placeholder="Moneyline — Team A")
        d,e,f = st.columns(3)
        odds = d.number_input("FanDuel decimal odds", min_value=1.01, value=2.10, step=0.01)
        probability = e.number_input("Your model probability (%)", min_value=1.0, max_value=99.0, value=50.0, step=0.5)
        verified = f.checkbox("I manually verified this price in FanDuel")
        note = st.text_input("Notes (injuries, lineup, surface, goalie, etc.)")
        submitted = st.form_submit_button("Evaluate opportunity", type="primary")
    if submitted:
        if not event.strip() or not market.strip():
            st.error("Enter both the event and market before evaluating.")
        else:
            result = evaluate_candidate(odds, probability/100, min_edge/100)
            st.session_state["candidate"] = {"sport":sport,"event":event,"market":market,"odds":odds,"probability":probability/100,"verified":verified,"note":note,"result":result}
    cand = st.session_state.get("candidate")
    if cand:
        r = cand["result"]
        x,y,z = st.columns(3)
        x.metric("Estimated expected value", f"{r['ev']*100:+.2f}%")
        y.metric("Break-even probability", f"{r['breakeven']*100:.2f}%")
        z.metric("Model edge", f"{r['edge']*100:+.2f}%")
        if r["qualifies"] and cand["verified"]:
            st.success("Paper-trade candidate qualifies under the selected edge threshold and FanDuel price has been manually verified.")
        elif r["qualifies"]:
            st.warning("Positive estimated edge, but FanDuel price is not verified. Do not record it as an actionable FanDuel opportunity yet.")
        else:
            st.error("Does not meet the selected minimum edge. No bet recommended.")
        st.caption("EV = probability × decimal odds − 1. This estimate is only as reliable as the probability input; it does not account for model error.")
        if r["qualifies"] and cand["verified"]:
            stake = min(max_bet, bankroll*0.01)
            stake_error = paper_stake_error(
                stake, max_bet,
                summary["bankroll"] - summary["open_stakes"],
                None if daily_cap == 0 else daily_cap - risk["today_exposure"],
                halted=risk["halted"],
            )
            if stake_error:
                st.warning(stake_error)
            elif st.button(f"Record ${stake:.2f} paper bet"):
                add_bet(cand, stake)
                if config_value("NTFY_TOPIC"):
                    send_ntfy(config_value("NTFY_TOPIC"), f"Paper bet logged: {cand['sport']} — {cand['event']} — {cand['market']} — ${stake:.2f}")
                st.success("Paper bet recorded. No money was wagered.")
                st.rerun()

with tab2:
    st.subheader("Manual paper bet")
    st.caption("Use this only for simulated bets. It never interacts with FanDuel.")
    with st.form("manual"):
        sport2 = st.selectbox("Sport", SPORTS, key="sport2")
        event2 = st.text_input("Event", key="event2")
        market2 = st.text_input("Selection", key="market2")
        odds2 = st.number_input("Decimal odds", min_value=1.01, value=2.0, key="odds2")
        stake2 = st.number_input("Paper stake (CAD)", min_value=0.01, max_value=float(max(0.01, max_bet)), value=float(min(1.0,max(0.01,max_bet))), step=0.25, key="stake2")
        prob2 = st.number_input("Estimated probability (%)", min_value=1.0, max_value=99.0, value=50.0, key="prob2")
        verified2 = st.checkbox("FanDuel price manually verified", key="verified2")
        go = st.form_submit_button("Log paper bet")
    if go:
        if not event2.strip() or not market2.strip():
            st.error("Enter both the event and selection before logging a paper bet.")
        else:
            stake_error = paper_stake_error(
                stake2, max_bet,
                summary["bankroll"] - summary["open_stakes"],
                None if daily_cap == 0 else daily_cap - risk["today_exposure"],
                halted=risk["halted"],
            )
            if stake_error:
                st.error(stake_error)
            elif not verified2:
                st.error("Verify the price in FanDuel first.")
            else:
                data={"sport":sport2,"event":event2,"market":market2,"odds":odds2,"probability":prob2/100,"verified":verified2,"note":"Manual paper entry"}
                add_bet(data, stake2)
                st.success("Paper bet logged.")
                st.rerun()

with tab3:
    st.subheader("Paper bet history")
    bets = load_bets()
    st.download_button(
        "Download full backup (JSON)",
        data=export_backup().encode("utf-8"),
        file_name="sports-edge-backup.json",
        mime="application/json",
        help="Includes paper bets and saved risk settings. Store this file somewhere private.",
    )
    st.markdown("**Restore a full JSON backup**")
    st.caption("Restore is permitted only into a completely empty database. It never merges with or overwrites existing records.")
    restore_file = st.file_uploader("Choose Sports Edge backup (JSON)", type=["json"], key="backup_restore_file")
    restore_confirm = st.checkbox("I understand this restores into an empty database only.", key="backup_restore_confirm")
    if st.button("Restore backup into empty database", disabled=not (restore_file and restore_confirm)):
        try:
            if restore_file.size > 5 * 1024 * 1024:
                raise ValueError("Backup file is larger than the 5 MB limit.")
            result = restore_backup(restore_file.getvalue().decode("utf-8"))
            st.success(f"Restored {result['bets']} paper bets and {result['settings']} settings. Refreshing the dashboard.")
            st.rerun()
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(str(exc))
        except Exception:
            st.error("Restore failed. No success was reported; check the database connection and backup file.")

    if bets.empty:
        st.write("No paper bets logged yet.")
    else:
        settled_history = bets[bets["result"] != "OPEN"].copy()
        if "settled_at" in settled_history.columns and not settled_history.empty:
            settled_history["settled_at"] = pd.to_datetime(settled_history["settled_at"], utc=True, errors="coerce")
            settled_history = settled_history.dropna(subset=["settled_at"]).sort_values("settled_at")
            if not settled_history.empty:
                settled_history["Cumulative net P/L (CAD)"] = pd.to_numeric(settled_history["pnl"], errors="coerce").fillna(0).cumsum()
                settled_history["Settlement (Edmonton)"] = settled_history["settled_at"].dt.tz_convert("America/Edmonton").dt.strftime("%Y-%m-%d %H:%M")
                chart_data = settled_history.set_index("Settlement (Edmonton)")[["Cumulative net P/L (CAD)"]]
                st.markdown("**Cumulative settled paper P/L**")
                st.line_chart(chart_data)
                st.caption("Chronological net profit/loss from settled paper bets, displayed in Edmonton time. This is not a forecast.")
        display_bets = bets.copy()
        if "settled_at" in display_bets.columns:
            settled_utc = pd.to_datetime(display_bets["settled_at"], utc=True, errors="coerce")
            display_bets["Settled (Edmonton)"] = settled_utc.dt.tz_convert("America/Edmonton").dt.strftime("%Y-%m-%d %H:%M").fillna("—")
            display_bets = display_bets.drop(columns=["settled_at"])
        st.dataframe(display_bets, use_container_width=True, hide_index=True)
        st.caption("Settlement times are shown in Edmonton local time. CSV and JSON backups retain the original UTC timestamp.")
        st.download_button(
            "Download paper bet history (CSV)",
            data=bets.to_csv(index=False).encode("utf-8"),
            file_name="sports-edge-paper-bets.csv",
            mime="text/csv",
            help="Download a spreadsheet-friendly copy of your paper-trading ledger.",
        )
        st.markdown("**Settle an open paper bet**")
        open_bets = bets[bets["result"] == "OPEN"]
        if not open_bets.empty:
            choices = {f"#{int(row.id)} · {row.sport} · {row.event} · {row.market}": int(row.id) for row in open_bets.itertuples()}
            selected = st.selectbox("Open bet", list(choices.keys()))
            outcome = st.radio("Outcome", ["WIN", "LOSS", "PUSH"], horizontal=True)
            if st.button("Settle selected paper bet"):
                settled = update_result(choices[selected], outcome)
                if settled:
                    st.success("Paper bet settled.")
                    st.rerun()
                else:
                    st.warning("This bet was already settled or no longer exists. Refresh the history before trying again.")

with tab4:
    st.subheader("Deployment and data connections")
    st.info(f"Active paper-ledger storage: **{database_backend()}**. PostgreSQL is active only when DATABASE_URL is configured; otherwise this app uses local SQLite.")
    if database_backend() == "SQLite":
        st.error("Important: SQLite is currently active on Streamlit Community Cloud. Its local filesystem is not persistent; a restart or redeploy can erase the paper ledger and saved settings. Download a private JSON backup from Bet History before relying on any recorded data.")
    else:
        st.success("PostgreSQL is currently active. Paper bets and settings are stored in the configured database rather than the app local filesystem. Keep private backups anyway; database persistence is not a substitute for backups.")
    st.warning("This test repository is public. The app password is only a lightweight access gate, not strong authentication. Do not store sensitive information or share the password.")
    st.markdown("""
**Included in this MVP**
- Six-sport manual opportunity evaluation (NBA, NHL, NFL, soccer, MLB and UFC/MMA).
- EV and break-even calculations.
- Paper-bet ledger stored in the active database (SQLite by default; optional PostgreSQL).
- Stake caps and exposure visibility.
- Optional phone push alerts through [ntfy](https://ntfy.sh).
- Docker deployment files for an always-on cloud host.

**Not included / not claimed**
- No autonomous FanDuel login, deposits or bet placement.
- No guaranteed or fabricated AI predictions.
- Live odds can be fetched on demand when an API key is configured; this app does not continuously poll.
- Five-minute polling requires a separate reliable scheduler and must respect provider rate limits.

**Optional persistent database**
- The app supports PostgreSQL when a private `DATABASE_URL` secret is configured; otherwise it uses local SQLite.
- PostgreSQL setup and the safe migration warning are documented in the repository README. Existing SQLite records are not transferred automatically.
- Do not switch databases until you have a private JSON backup and have verified the new database.

**Optional data feed**
Configure `ODDS_API_KEY` in Streamlit secrets or environment variables. The included integration is a starter adapter for The Odds API. It fetches odds where supported; it does not establish FanDuel Canada availability. Always manually verify the actual FanDuel Canada price.

**Cloud deployment**
1. Push this project to a private Git repository.
2. Deploy the included Dockerfile to a cloud VM/container service.
3. Set a persistent volume at `/app/data`.
4. Configure `NTFY_TOPIC` and, if desired, `ODDS_API_KEY`.
5. Restrict dashboard access with your hosting provider's authentication / VPN.
""")
    st.warning("For real use, secure the dashboard behind authentication and HTTPS. Do not put sportsbook passwords, session cookies or payment details in this application.")

st.caption(f"Last dashboard refresh: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}")


with tab5:
    st.subheader("Live odds feed — connection test")
    st.caption("This retrieves available odds from The Odds API. It does not predict winners, guarantee FanDuel Canada coverage, or place bets.")
    odds_key = config_value("ODDS_API_KEY")
    if not odds_key:
        st.warning("No ODDS_API_KEY found in Streamlit Secrets. Add it under App settings → Secrets, then reboot the app.")
    else:
        sport_choice = st.selectbox("Choose a sport", SPORTS, key="live_odds_sport")
        region_choice = st.selectbox("Odds region", ["ca", "us", "us2", "uk", "eu", "au"], index=0, help="CA returns supported Canadian bookmakers; availability varies by sport and market. It does not guarantee FanDuel Canada coverage.")
        if st.button("Fetch available odds", type="primary"):
            sport_keys = SPORT_KEYS.get(sport_choice, [])
            if not sport_keys:
                st.error("No API sport key is configured for this sport yet.")
            else:
                collected = []
                errors = []
                for sport_key in sport_keys:
                    try:
                        collected.extend(fetch_odds(sport_key, regions=region_choice, markets="h2h", api_key=odds_key))
                    except Exception as exc:
                        errors.append(f"{sport_key}: {exc}")
                if collected:
                    rows = []
                    for game in collected:
                        for bookmaker in game.get("bookmakers", []):
                            for market_data in bookmaker.get("markets", []):
                                for outcome in market_data.get("outcomes", []):
                                    rows.append({
                                        "Event": f"{game.get('away_team', '?')} at {game.get('home_team', '?')}",
                                        "Start (UTC)": game.get("commence_time", ""),
                                        "Bookmaker": bookmaker.get("title", ""),
                                        "Quote updated (UTC)": bookmaker.get("last_update", ""),
                                        "Market": market_data.get("key", ""),
                                        "Selection": outcome.get("name", ""),
                                        "Decimal odds": outcome.get("price", ""),
                                    })
                    if rows:
                        odds_frame = pd.DataFrame(rows)
                        freshness = [
                            quote_freshness(value)
                            for value in odds_frame["Quote updated (UTC)"]
                        ]
                        odds_frame["Quote freshness"] = [item[0] for item in freshness]
                        odds_frame["Quote age (min)"] = [item[1] for item in freshness]
                        odds_frame = odds_frame.sort_values(
                            ["Start (UTC)", "Event", "Bookmaker", "Selection"],
                            kind="stable",
                        )
                        st.dataframe(odds_frame, use_container_width=True, hide_index=True)
                        st.caption("Quote freshness is based on the bookmaker's last_update timestamp. Unknown timestamps are not assumed fresh; prices marked stale or future-dated should be rechecked directly.")
                        st.success(f"Retrieved {len(rows)} available prices. Check your actual FanDuel Canada price separately before evaluating a paper bet.")
                    else:
                        st.info("The API returned events but no bookmaker prices for this region/market.")
                else:
                    st.warning("No odds were returned for this selection. The sport may be out of season, unsupported, or unavailable in this region.")
                for error in errors:
                    st.caption(error)


with tab6:
    st.subheader("NBA team-strength model — historical test")
    st.info("Load public NBA game results. Each game is predicted using only earlier results; neutral-site games do not receive a home-court boost. The current-season option requires a private API Ninjas key and only adds completed games.")
    load_historical = st.button("Load free NBA historical dataset", type="primary")
    load_current_season = st.button("Load historical + current NBA season results")
    if load_historical or load_current_season:
        # Do not leave an old model visible if a requested refresh fails.
        for state_key in (
            "nba_elo_ratings", "nba_elo_teams", "nba_elo_report",
            "nba_elo_holdout", "nba_feature_evaluation", "nba_walk_forward",
            "nba_elo_as_of", "nba_elo_data_source", "nba_elo_model_note",
            "nba_odds_comparison", "nba_odds_unmatched",
        ):
            st.session_state.pop(state_key, None)
        try:
            with st.spinner("Downloading and testing NBA games..."):
                history = load_nba_history()
                if load_current_season:
                    nba_data_key = config_value("NBA_DATA_API_KEY")
                    if not nba_data_key:
                        raise RuntimeError("Add NBA_DATA_API_KEY to your private app environment or Streamlit Secrets. A free API Ninjas key is available at https://api-ninjas.com/api/basketball.")
                    now = datetime.now()
                    current_season_start = now.year if now.month >= 8 else now.year - 1
                    current_games = fetch_current_nba_results(
                        nba_data_key, season=current_season_start
                    )
                    # The historical CSV and live provider use different season labels.
                    # Use the next internal season number to preserve strict chronology.
                    current_games["season"] = int(history["season"].max()) + 1
                    history = pd.concat([history, current_games], ignore_index=True, sort=False)
                    st.session_state["nba_elo_data_source"] = "Historical CSV + API Ninjas current-season completed results"
                else:
                    st.session_state["nba_elo_data_source"] = "Historical public NBA results CSV"
                report = backtest_games(history)
                test_season = int(history["season"].max())
                holdout = backtest_holdout(history, test_season=test_season)
                feature_evaluation = evaluate_feature_model(history, test_season=test_season)
                first_walk_forward_season = max(int(history["season"].min()), test_season - 2)
                walk_forward = evaluate_walk_forward(
                    history, first_test_season=first_walk_forward_season
                )
            if load_current_season:
                # backtest_games already applied the offseason carryover before
                # current-season games; do not regress current-season ratings twice.
                st.session_state["nba_elo_ratings"] = report["final_ratings"]
                st.session_state["nba_elo_model_note"] = "Current-season ratings include completed games; prior-season ratings were regressed 75% toward their previous values at the season boundary."
            else:
                st.session_state["nba_elo_ratings"] = regress_ratings_to_mean(report["final_ratings"], carryover=0.75)
                st.session_state["nba_elo_model_note"] = "Historical-only ratings are regressed 75% toward their previous values as an offseason carryover assumption."
            st.session_state["nba_elo_teams"] = list(report["final_ratings"].keys())
            latest_model_date = pd.to_datetime(history["date"], errors="coerce", utc=True).max()
            if pd.isna(latest_model_date):
                raise RuntimeError("The loaded NBA dataset has no valid game dates.")
            st.session_state["nba_elo_as_of"] = latest_model_date.date().isoformat()
            st.session_state["nba_elo_report"] = report
            st.session_state["nba_elo_holdout"] = holdout
            st.session_state["nba_feature_evaluation"] = feature_evaluation
            st.session_state["nba_walk_forward"] = walk_forward
            st.success(f"Loaded and tested {report['games_tested']:,} completed games from {st.session_state['nba_elo_data_source']}.")
        except Exception as exc:
            st.error(f"Could not load the historical dataset: {exc}")

    holdout = st.session_state.get("nba_elo_holdout")
    if holdout:
        st.subheader(f"Out-of-sample test — season {holdout['test_season']}")
        h1, h2, h3 = st.columns(3)
        if holdout["accuracy"] is None or holdout["baseline_accuracy"] is None:
            h1.metric("Elo accuracy", "N/A")
            accuracy_delta = None
        else:
            accuracy_delta = (holdout["accuracy"] - holdout["baseline_accuracy"]) * 100
            h1.metric("Elo accuracy", f"{holdout['accuracy']*100:.1f}%", f"{accuracy_delta:+.1f} pp vs baseline")
        h2.metric("Elo Brier score", f"{holdout['brier_score']:.4f}", f"{holdout['brier_score']-holdout['baseline_brier_score']:+.4f} vs baseline", delta_color="inverse")
        h3.metric("Elo log loss", f"{holdout['log_loss']:.4f}", f"{holdout['log_loss']-holdout['baseline_log_loss']:+.4f} vs baseline", delta_color="inverse")
        st.caption(f"Trained on {holdout['training_games']:,} earlier games. Tested on {holdout['games_tested']:,} games from {holdout['test_start'].date()} to {holdout['test_end'].date()}. Ratings are regressed toward 1500 between seasons (75% carryover assumption); each test result updates ratings only after its prediction. Rest-day, back-to-back, and prior-five-game form columns are pre-game diagnostics and are not yet used to adjust Elo probabilities.")
        st.dataframe(holdout["predictions"].tail(20), use_container_width=True, hide_index=True)

    feature_evaluation = st.session_state.get("nba_feature_evaluation")
    if feature_evaluation:
        st.subheader(f"Do rest and recent form improve predictions? — season {feature_evaluation['test_season']}")
        st.caption(f"Fit on {feature_evaluation['training_games']:,} earlier decisive games; evaluated on {feature_evaluation['test_games']:,} decisive games in the untouched test season. The adjustment is frozen before the test season; Elo ratings continue updating only after each game.")
        baseline = feature_evaluation["baseline"]
        adjusted = feature_evaluation["feature_model"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Brier score", f"{adjusted['brier_score']:.4f}", f"{adjusted['brier_score']-baseline['brier_score']:+.4f} vs Elo", delta_color="inverse")
        c2.metric("Log loss", f"{adjusted['log_loss']:.4f}", f"{adjusted['log_loss']-baseline['log_loss']:+.4f} vs Elo", delta_color="inverse")
        c3.metric("Accuracy", f"{adjusted['accuracy']*100:.1f}%", f"{(adjusted['accuracy']-baseline['accuracy'])*100:+.1f} pp vs Elo")
        c4.metric("Calibration error", f"{adjusted['expected_calibration_error']:.4f}", f"{adjusted['expected_calibration_error']-baseline['expected_calibration_error']:+.4f} vs Elo", delta_color="inverse")
        st.caption("Lower Brier score, log loss and expected calibration error are better. Calibration error is the weighted gap between predicted and observed win rates across probability bins.")
        with st.expander("Reliability table — predicted vs actual win rate"):
            st.dataframe(feature_evaluation["calibration"], use_container_width=True, hide_index=True)
        with st.expander("Learned feature coefficients"):
            st.json(feature_evaluation["coefficients"])
        st.dataframe(feature_evaluation["predictions"].tail(20), use_container_width=True, hide_index=True)

    walk_forward = st.session_state.get("nba_walk_forward")
    if walk_forward:
        st.subheader("Recent multi-season walk-forward validation")
        st.caption(f"Each season is tested separately using only earlier seasons for training. Combined results cover {walk_forward['seasons_tested']} seasons and {walk_forward['test_games']:,} decisive games ({walk_forward['first_test_season']}–{walk_forward['last_test_season']}).")
        baseline_wf = walk_forward["baseline"]
        feature_wf = walk_forward["feature_model"]
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Combined Brier", f"{feature_wf['brier_score']:.4f}", f"{feature_wf['brier_score']-baseline_wf['brier_score']:+.4f} vs Elo", delta_color="inverse")
        w2.metric("Combined log loss", f"{feature_wf['log_loss']:.4f}", f"{feature_wf['log_loss']-baseline_wf['log_loss']:+.4f} vs Elo", delta_color="inverse")
        w3.metric("Combined accuracy", f"{feature_wf['accuracy']*100:.1f}%", f"{(feature_wf['accuracy']-baseline_wf['accuracy'])*100:+.1f} pp vs Elo")
        w4.metric("Calibration error", f"{feature_wf['expected_calibration_error']:.4f}", f"{feature_wf['expected_calibration_error']-baseline_wf['expected_calibration_error']:+.4f} vs Elo", delta_color="inverse")
        st.dataframe(walk_forward["season_results"], use_container_width=True, hide_index=True)
        with st.expander("Combined reliability table"):
            st.dataframe(walk_forward["calibration"], use_container_width=True, hide_index=True)
        uncertainty = walk_forward.get("paired_date_bootstrap")
        if uncertainty:
            st.subheader("Paired date-block uncertainty")
            uncertainty_rows = [
                {
                    "Metric": metric.replace("_", " ").title(),
                    "Feature model minus Elo": values["feature_minus_elo"],
                    "95% interval low": values["ci_95_low"],
                    "95% interval high": values["ci_95_high"],
                }
                for metric, values in uncertainty.items()
            ]
            st.dataframe(pd.DataFrame(uncertainty_rows), use_container_width=True, hide_index=True)
            st.caption("Intervals resample whole game dates to keep same-day results together. For Brier score and log loss, negative differences favour the feature model; for accuracy, positive differences favour it. These are historical uncertainty estimates, not guarantees.")
        st.caption("Walk-forward results are pooled across held-out seasons. Lower Brier score and log loss are better; performance can vary by season and does not establish future profitability.")

    saved_ratings = st.session_state.get("nba_elo_ratings", {})
    saved_teams = st.session_state.get("nba_elo_teams", [])

    report = st.session_state.get("nba_elo_report")
    if report:
        m1, m2, m3 = st.columns(3)
        m1.metric("Games tested", f"{report['games_tested']:,}")
        m2.metric("Win accuracy", "N/A" if report["accuracy"] is None else f"{report['accuracy']*100:.1f}%")
        m3.metric("Brier score", f"{report['brier_score']:.4f}")
        st.caption(f"Log loss: {report['log_loss']:.4f}. Lower Brier score and log loss are better. This is a chronological historical backtest, not proof of future profitability.")
        st.subheader("Current Elo team ratings")
        ratings_df = pd.DataFrame([{"Team": team, "Elo rating": rating} for team, rating in saved_ratings.items()])
        st.dataframe(ratings_df, use_container_width=True, hide_index=True)
        st.subheader("Most recent pre-game predictions")
        st.dataframe(report["predictions"].tail(20), use_container_width=True, hide_index=True)

    if saved_teams:
        st.subheader("Compare current Elo ratings with available NBA odds")
        ratings_as_of = st.session_state.get("nba_elo_as_of")
        local_today = pd.Timestamp.now(tz="America/Edmonton").date()
        ratings_age = model_age_days(ratings_as_of, today=local_today)
        ratings_fresh = model_is_fresh(ratings_as_of, today=local_today, max_age_days=30)
        if ratings_age is None:
            st.error("Live model comparison is disabled because the ratings snapshot date is unknown. Reload verified historical data before using this comparison.")
        elif not ratings_fresh:
            st.error(f"Live model comparison is disabled: these ratings are {ratings_age} days old (last historical game: {ratings_as_of}). Refresh the model with current-season results before comparing it with live odds.")
        else:
            st.caption(f"Ratings snapshot: {ratings_as_of} ({ratings_age} days old).")
        model_note = st.session_state.get("nba_elo_model_note", "Reload the model to confirm its rating methodology.")
        st.caption("This is a model-versus-market comparison, not a betting recommendation. " + model_note + " Comparisons are disabled when the latest game is more than 30 days old.")
        comparison_key = config_value("ODDS_API_KEY")
        if not ratings_fresh:
            st.info("No model-versus-market edge or expected-value output is shown until current-season ratings are available.")
        elif not comparison_key:
            st.warning("To use this comparison, add ODDS_API_KEY to this test app under Manage app → Settings → Secrets. Secrets from your original Streamlit app are not copied automatically.")
        else:
            compare_region = st.selectbox("Odds region for comparison", ["ca", "us"], index=0, key="nba_compare_region")
            if st.button("Fetch NBA odds and compare with Elo", key="nba_compare_fetch"):
                # Never leave an old market snapshot visible after a failed refresh.
                st.session_state.pop("nba_odds_comparison", None)
                st.session_state.pop("nba_odds_unmatched", None)
                try:
                    with st.spinner("Fetching NBA moneyline odds..."):
                        events = fetch_odds("basketball_nba", regions=compare_region, markets="h2h", api_key=comparison_key)
                    # Map The Odds API's full NBA team names to abbreviations used by the historical dataset.
                    comparison_rows = []
                    unmatched_events = []
                    for event in events:
                        home_name, away_name = event.get("home_team", ""), event.get("away_team", "")
                        home_code, away_code = nba_team_code(home_name), nba_team_code(away_name)
                        if not home_code or not away_code or home_code not in saved_ratings or away_code not in saved_ratings:
                            unmatched_events.append(f"{away_name} at {home_name}")
                            continue
                        model_p = predict_matchup(home_code, away_code, saved_ratings)["home_win_probability"]
                        for book in event.get("bookmakers", []):
                            h2h = next((m for m in book.get("markets", []) if m.get("key") == "h2h"), None)
                            if not h2h:
                                continue
                            try:
                                market = two_way_market(h2h.get("outcomes", []), home_name, away_name)
                                home_comparison = compare_model_to_market(
                                    model_p, market["no_vig_first_probability"], market["first_odds"]
                                )
                                away_comparison = compare_model_to_market(
                                    1.0 - model_p, market["no_vig_second_probability"], market["second_odds"]
                                )
                            except (TypeError, ValueError):
                                # Skip incomplete, duplicate, or invalid two-way prices.
                                continue
                            freshness_label, freshness_age = quote_freshness(book.get("last_update"))
                            quote_is_fresh = freshness_label.startswith("Fresh")
                            comparison_rows.append({
                                "Event": f"{away_name} at {home_name}",
                                "Bookmaker": book.get("title", ""),
                                "Quote updated (UTC)": book.get("last_update", ""),
                                "Quote freshness": freshness_label,
                                "Quote age (min)": freshness_age,
                                "EV display status": "Fresh quote — indicative only" if quote_is_fresh else "Hidden — quote not fresh",
                                "Home odds": market["first_odds"],
                                "Away odds": market["second_odds"],
                                "Elo home probability": round(model_p * 100, 1),
                                "Market home probability (no-vig)": round(market["no_vig_first_probability"] * 100, 1),
                                "Home model-market gap (pp)": round(home_comparison["model_market_gap"] * 100, 1),
                                "Away model-market gap (pp)": round(away_comparison["model_market_gap"] * 100, 1),
                                "Market overround (%)": round(market["vig_percent"], 2),
                                "Home model EV at listed odds (%)": round(home_comparison["expected_value_per_unit"] * 100, 2) if quote_is_fresh else None,
                                "Away model EV at listed odds (%)": round(away_comparison["expected_value_per_unit"] * 100, 2) if quote_is_fresh else None,
                            })
                    st.session_state["nba_odds_comparison"] = comparison_rows
                    st.session_state["nba_odds_unmatched"] = unmatched_events
                    if not comparison_rows:
                        st.info("No comparable NBA moneyline prices were returned for this region. Try again later or select another region.")
                except Exception as exc:
                    st.error(f"Could not fetch or compare NBA odds: {exc}")
            comparison_rows = st.session_state.get("nba_odds_comparison", [])
            if comparison_rows:
                st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)
                st.caption("No-vig probabilities normalize the two-way market. Overround estimates the bookmaker margin. Indicative model EV is shown only for quotes updated within the last 15 minutes; stale, missing or future-dated quotes have EV hidden. Even fresh-quote EV is highly sensitive to model error and is not a betting recommendation or evidence of a durable edge.")

                st.markdown("**Multi-book market snapshot**")
                consensus_rows = []
                comparison_frame = pd.DataFrame(comparison_rows)
                for event_name, event_frame in comparison_frame.groupby("Event", sort=True):
                    fresh_frame = event_frame[
                        event_frame["Quote freshness"].str.startswith("Fresh", na=False)
                    ]
                    quotes = [{
                        "bookmaker": row["Bookmaker"],
                        "no_vig_first_probability": float(row["Market home probability (no-vig)"]) / 100.0,
                        "first_odds": float(row["Home odds"]),
                        "second_odds": float(row["Away odds"]),
                    } for _, row in fresh_frame.iterrows()]
                    if not quotes:
                        continue
                    try:
                        snapshot = summarize_book_quotes(quotes)
                    except (TypeError, ValueError, KeyError):
                        continue
                    consensus_rows.append({
                        "Event": event_name,
                        "Books": snapshot["book_count"],
                        "Median market home probability (%)": round(snapshot["median_no_vig_first_probability"] * 100, 1),
                        "Market probability range (%)": (
                            f"{snapshot['min_no_vig_first_probability'] * 100:.1f}–"
                            f"{snapshot['max_no_vig_first_probability'] * 100:.1f}"
                        ),
                        "Best home price": snapshot["best_first_odds"],
                        "Best away price": snapshot["best_second_odds"],
                    })
                if consensus_rows:
                    st.dataframe(pd.DataFrame(consensus_rows), use_container_width=True, hide_index=True)
                    st.caption("Consensus uses only bookmaker quotes updated within the last 15 minutes. Best prices are shown independently for each side and may come from different bookmakers. This is a descriptive snapshot, not confirmation that a price remains executable.")
            unmatched = st.session_state.get("nba_odds_unmatched", [])
            if unmatched:
                st.caption("Events not matched to historical team codes: " + "; ".join(unmatched[:8]))

        st.subheader("Try a matchup using offseason-adjusted ratings")
        p1, p2 = st.columns(2)
        home_pick = p1.selectbox("Home team", saved_teams, key="nba_elo_home")
        away_options = [team for team in saved_teams if team != home_pick]
        away_pick = p2.selectbox("Away team", away_options, key="nba_elo_away")
        neutral_pick = st.checkbox("Neutral-site game", key="nba_elo_neutral")
        if st.button("Estimate matchup probability"):
            estimate = predict_matchup(home_pick, away_pick, saved_ratings, neutral_site=neutral_pick)
            st.metric(f"{home_pick} estimated win probability", f"{estimate['home_win_probability']*100:.1f}%")
            st.write(f"{away_pick}: {estimate['away_win_probability']*100:.1f}%")
            st.caption("Baseline only. It does not yet include injuries, rest, lineups, player statistics or market calibration. Do not treat it as a betting recommendation.")
