# Research index — every test, its code, its result

One row per test. **Code** lives in `research/scripts/` (copied from the working scratchpad on 4 Dec 2026, paths fixed).
**Details** of each result are in `doc/todo.md`, `doc/research/buying-mindmap.md` (buying deep-dive, studies 1–20) and
`doc/research/selling-search.md` (selling search). Protocol unless noted: rules frozen before running, real prices,
broker charges, 1 lot, a search period and a test period looked at once.

How to run: most scripts use the repo venv (`.venv/bin/python research/scripts/<name>.py`). Scripts that need
torch / sklearn / LightGBM / XGBoost say so in their docstring (they were run with `../AI-trader/.venv`). Minute-data
caches are built from the HF parquet files with pyarrow (`ema_pullback_scalp.build()`, `build_oi_cache.py`,
`build_sensex_cache.py`); daily NIFTY / VIX history comes from the broker (`data/kite_history/`).

Verdicts: **PASS** (passed its pre-set bar) · **LEAD** (right sign everywhere, not yet significant) · **FAIL**.
Tests that did not become books — why not, and when to revisit each: `doc/research/NOT_BUILT.md`.

## Backtest protocol (from 5 Dec 2026)

Checked against the backtesting literature on 5 Dec 2026. What we already did matches it: rules frozen before running,
time split with one look, walk-forward, real costs and fills, random-timing baseline, year-by-year, rolling folds for
model choice, paper book before money. Two gaps found and closed from now on:

1. **The pass bar is t ≥ 3, not t ≥ 2** (Harvey, Liu & Zhu 2016, *RFS*: hundreds of strategies have been tried, so a
   new one needs t ≥ 3). For anything picked from a grid, also report the **Deflated Sharpe Ratio** (Bailey & López de
   Prado 2014, *JPM*) with the number of variants tried; bar DSR ≥ 0.95. Script: `vol_buy_dsr.py`.
2. **The Jan 2025 – Jul 2026 test period is used up.** Each study looked at it once, but 40+ buying studies (and the
   selling finals) all looked at the same 19 months, so together it is no longer unseen data (the "reused holdout"
   problem). A FAIL on it still stands; a PASS on it is only a candidate. **Clean evidence from now on = days after
   4 Dec 2026** (paper books, or a frozen re-test on new months). Every new study states how many times its test
   period had already been used.

Also: when a grid of variants is searched, compute the **probability of backtest overfitting** (Bailey, Borwein,
López de Prado & Zhu 2017, *J. Computational Finance*, CSCV; script `greeks_stack_pbo.py`); count every variant tried,
including ones dropped after a peek; prefer t on per-day totals when several trades share a day.

Reading list: Bailey & López de Prado, *The Deflated Sharpe Ratio* (2014); Bailey, Borwein, López de Prado & Zhu,
*The Probability of Backtest Overfitting* (2017) and *Pseudo-Mathematics and Financial Charlatanism* (Notices AMS,
2014); Harvey & Liu, *Backtesting* (JPM 2015); Harvey, Liu & Zhu, *…and the Cross-Section of Expected Returns* (RFS
2016); White, *A Reality Check for Data Snooping* (Econometrica 2000); Hansen, *A Test for Superior Predictive Ability*
(JBES 2005); Sullivan, Timmermann & White, *Data-Snooping, Technical Trading Rule Performance, and the Bootstrap* (JF
1999); Arnott, Harvey & Markowitz, *A Backtesting Protocol in the Era of Machine Learning* (JFDS 2019); López de Prado,
*Advances in Financial Machine Learning* (2018, ch. 7, 11–12); McLean & Pontiff, *Does Academic Research Destroy Stock
Return Predictability?* (JF 2016).

## Shared kits and data builders

| Script | What it is |
|---|---|
| `buy_research_kit.py` | Real 1-min option fills (buy at open + 0.5, sell at close − 0.5, stops on minute highs / lows), stats, splits |
| `sellkit.py` | Option-selling backtest kit on NSE daily prices (weekly expiries) |
| `build_oi_cache.py` | Minute open interest by strike → `data/hf_options/_nifty_oi_15m.pkl` (OI complete only to Dec 2024) |
| `build_sensex_cache.py` | SENSEX minute cache in the NIFTY format |
| `export_vol_buy_model.py` | Trains and exports the Vol-buy forecaster to `atlas_lite/vol_buy_model.json` |
| `nubra_login.py`, `nubra_history_download.py`, `nubra_to_parquet.py`, `nubra_kit.py` | Second broker's data: login (OTP + MPIN, two steps), history download (1-second bid / ask / price / volume / OI / greeks, kept ~7 days; 1-minute with bid / ask further back) for 8 indices (spot, futures, weekly + month-end options) and NSE / BSE stock pairs → Parquet in `data/nubra/parquet/<1s|1m>/<group>/<day>.parquet` (`load_day`, `load_grid`); charges at ₹5 a lot brokerage |

## Buying — indicators and price patterns

| Test | Script | Result | Verdict |
|---|---|---|---|
| Supertrend stop-and-reverse, 60 settings × 5 / 15 min | `st_grid.py` | 0 of 60 positive in all periods | FAIL |
| Supertrend on 1-min, 40 settings | `st_grid_1m.py` | ST(10,3) −₹2,167 / −₹1,938 / −₹1,963 a day; 0 of 40 positive | FAIL |
| Supertrend CE only / PE only / both sides | `st_ce_only.py` | CE −₹330 / −₹712 a day; same loss per trade as both sides | FAIL |
| Supertrend CE / PE with 144 option-based exits | `st_ce_exits.py` (`SIDE=PE` for puts) | 0 of 144 positive, either side | FAIL |
| Supertrend CE / PE with 27 chart-based exits | `st_ce_exits2.py` | Best = hold to 15:10 (+₹148 / −₹235 CE; +₹5 / −₹150 PE) | FAIL |
| Darvas box + Supertrend(10, 3) | `darvas_st.py` | ≈ break-even −₹70 / −₹248 / +₹2 a trade | FAIL |
| UT Bot (ATR trailing stop) | `ut_bot.py` | Loses in every bar size and period | FAIL |
| LazyBear Squeeze Momentum | `squeeze_momentum.py` | No positive cell in both periods | FAIL |
| Squeeze → buy straddle | `squeeze_straddle.py` | Straddles lose after squeezes | FAIL |
| Larry Williams volatility breakout / Oops!, futures | `williams_fut.py` | Loses after costs | FAIL |
| EMA9/21 pullback scalper (operator's screenshots) | `ema_pullback_scalp.py`, `buy_scalper_ema_vwap_bt.py` | Loses every year after costs | FAIL |
| Candlestick patterns → CE / PE | `candle_ce_pe.py` | 208 cells, 0 PASS | FAIL |
| NIFTY CE / PE, 1–2 min holds | `nifty_cepe_scalp_search.py` | 66 cells, 0 PASS (+0.4 pt drift ≈ −₹76 a trade) | FAIL |
| NIFTY CE / PE, full intraday holds | `nifty_cepe_hold_search.py` | 2 PASS, both the 14:00 ±0.75% stretch (index points) | → stretch below |
| Afternoon stretch on real option prices | `buy_stretch.py`, `day_stretch_buy_test.py` | 0 / 54; NIFTY drift real (+7 to +20 pts) but options ≈ ₹0 in 2025-26 | FAIL |
| 5-min open scalp: side from the previous 5-min candle, exit at ±10 / 20 / 30 NIFTY pts (5 Dec) | `scalp_5m_20pts.py` | ±20: −₹129 / −₹139 a trade, ~25 trades a day = −₹2,900 / −₹3,700 a day; target hit 49% = coin flip; follow = fade = random | FAIL |
| … same on 1-min candles (`BAR=1`), exit ±5 / 10 / 20 pts (5 Dec) | `scalp_5m_20pts.py` | −₹125 to −₹150 a trade in every version; ±5: ~210 trades a day = −₹26k to −₹29k a day; target hit 45–51% | FAIL |
| Gap exhaustion + VWAP reversal (outside write-up, Setup A; 5 Dec) | `gap_vwap_squeeze.py` | NIFTY pts 2019-26: best gross +5.5 / +2.0 / −4.7 a trade vs 15 cost, 0 of 12 positive; options: 1 of 48 cells positive both periods, chosen +₹342 → −₹289 (n 15 / 20) | FAIL |
| Genuine vs false breakouts (27 Dec, operator: "can you figure out genuine breakouts?"): NIFTY 1-min May 2019 – Nov 2026, 6,056 first breaks of the opening range (09:15–09:44), the previous day's high / low and tight 60-min boxes; genuine = +0.4% before −0.2% (also 0.3/0.15, 0.3/0.3, 0.6/0.3, 0.8/0.4, 1.0/0.25); 21 features at the break; quintiles and an L2 logistic regression trained 2019–23, tested 2024–26; traded as futures at 0.067% | `breakout_genuine.py [target% stop%]`, logs `breakout_genuine.log`, `breakout_genuine_robust.log` | Base: 23% of TEST breaks genuine, −5.8 bp a trade (−₹943 a lot), t −11. Breaks CAN be ranked (TEST AUC 0.60, 0.66 for wider targets), and the same features hold in both periods: a level tested many times in the last hour fails more (top touches quintile 14% genuine vs 29% fewest), late breaks fail more (after ~13:30 15% vs 28% early), higher VIX, momentum into the break and a move already in the break's direction help. But the best-ranked 20–30% still lose after costs in every target / stop: best TEST −0.4 bp (0.8/0.4 top 20%, ≈ +6 bp gross = about the cost). Ranking improves the odds, not enough to pay costs | FAIL (rankable, not tradable) |
| Compression → expansion breakout (Setup B; 5 Dec) | `gap_vwap_squeeze.py` | NIFTY pts best gross +8.4 / −3.6 / −0.9; options: 0 of 64 cells positive both periods, every 2023-24 cell negative | FAIL |
| Hero Zero (Sanket Thakar slide; 15 Dec): expiry-day ATM CE / PE, buy on +10% momentum after 09:20, stop 20%, target 600%, out 15:15 | `hero_zero.py` | 146 expiry days 2023-26, 3 readings of "momentum": +₹108 to +₹182 a trade (t 0.3–0.6), 12–14% win, 600% target hit 1 time in ~290 trades; without the best 5 trades −₹164 to −₹223; random entry −₹68 / −₹113; 48-cell grid best t 1.3 | FAIL (not ≥ t 3) |
| … Hero Zero reading D: +10% within the last N minutes (15 Dec) | `hero_zero.py` (mode `D<n>f/r`), `hero_zero_D.log` | 5 min: +₹4 to +₹388 a trade, t 0.9 both periods, −₹95 / −₹117 without best 5; windows 3–15 min: peak at 10 min (t 2.1) falls to t 0.5 by 12 min and −0.3 at 15 — a lucky window; every leg triggers by ~09:25 | FAIL |
| SMC order block + Fib discount/premium buyer (outside tool's paper algo, 5 trades +₹7,286; 18 Dec) | `smc_ob_fib.py` | 712 days 2023-26, tool's exact schedule and exits (+25% / −20% / 45 min), standard SMC definition, pivots 3 / 5 / 10: −₹157 to −₹294 a trade, t −3.5 to −5.3, won 35–39%, every period and side negative; random entries with the same rules −₹116 to −₹233 (no better or worse) | FAIL |
| Buy any time, exit at −2 / +5 option points (operator, 18 Dec) + 3/10, 5/15, 10/30, 5/5, 2/2 and NIFTY-point versions | `tight_bracket.py` | ~97k entries (every 5 min, ATM CE and PE, 712 days 2023-26): −2/+5 −₹85 to −₹137 a trade in every version; target hit 27–31% vs 29% needed before costs (a random walk's odds S/(S+T)); every bracket −₹78 to −₹161 a trade, both periods; costs ≈ 1.5–2 pts a round trip vs a 2-pt stop | FAIL |
| HFT-style on our order-book tape (18 Dec): book imbalance (option / future), futures-or-index lead vs option lag, passive bracket (join the bid, +T / −S ticks) | `hft_tape.py` | 50 days of broker 5-level depth (Oct-Dec 2026), 122k samples, real bid / ask after a 1-s delay. Lead-lag is real (top decile +0.15–0.20 pts at 5 s), imbalance ≈ +0.03; taker top 5% −₹68 to −₹132 a trade in every case; passive bracket −₹117 to −₹132 (66% filled; +0.1 to +0.5 pt targets never beat ₹75 of charges a round trip = 1.2 pts) | FAIL — signal ≈ 0.2 pt vs ~1.4 pts cost |
| Outside strategy sweep (22 Dec, operator: "all sources ... back test options buying", NIFTY only): 30 published buying rules from Quantsapp, AlgoTest, TradingView, GitHub paper bots (vigneshA46), Groww / Tradejini / Enrich blogs, Power of Stocks 5 EMA — most with the signal on the OPTION PREMIUM chart (own VWAP, EMA, RSI, first-candle line, own range, CE − PE cross, straddle VWAP), never tested before | `outside_buy_sweep.py`, `optchart_kit.py`, log `outside_buy_sweep.log` | 712 days 2023-26, rules frozen from the sources: **0 of 30 positive in both periods; every one negative in 2025-26** (−₹62 to −₹506 a trade; t down to −8). 2023-24 best: Options Vision 2nd premium high +₹107 (t 0.4), OCO own range +₹61, Rs-80 day-high +₹23 — all turn −₹347 to −₹506. Mean-reversion below VWAP wins 73–75% of trades yet loses −₹172 to −₹237 a trade (t −4 to −5). Against random entries the rules are mixed (two thirds lose less, by ₹30–200), never enough for costs. Quantsapp's own 1-year backtests agree (5 of 7 negative after costs; its 2 positives lose here). Not run: premium Renko (no >6-DTE data), max pain (no OI after 2024). YouTube: no transcript fetchable. Test period already used ~45 times | FAIL |
| YouTube option-buying videos (22 Dec, study 28's YouTube gap): rules read from the videos' descriptions / chapter titles (yt-dlp metadata; captions refused, HTTP 429) — PhonePe Trading Edge BTST (50% premium trigger, ₹50–75 at 09:20, −50% / +75 pts, next-day 09:25), SAHI / ₹10k EMA 9/21 + VWAP 5-min 1:2, Trading With Sidhant 2-day trend + 09:40 range retest, Trading with Groww EMA 9/21 15-min crossover, Dhan Tamil Fib 50–61.8% + EMA cloud | `youtube_buy_sweep.py`, log `youtube_buy_sweep.log` | 712 days 2023-26, rules frozen: **all 6 variants negative in both periods** (−₹31 to −₹614 a trade, t −0.2 to −3.4). BTST −₹131 / −₹203 (day before expiry only −₹332 / −₹614), despite the video's claimed 2019-26 backtest. Groww crossover: the NIFTY-point edge they report is there before costs (+4.9 / +8.9 pts a trade, t 1.0 / 1.7) but ATM options lose −₹191 / −₹37 and futures cost 10–17 pts. Most-viewed videos (Pushkar Raj Thakur 428k, AbhishekXTrades 139k) give no rule in text — not testable | FAIL |
| Buy at 09:15 with a target only | `open_buy_target.py` | Loses | FAIL |
| Opening long straddle 09:15 → 09:25 | `open_straddle.py` | Loses | FAIL |
| Session / quote-gap / chain-mispricing scalps | `session_buy_test.py`, `quote_gap_scalp_test.py`, `chain_mispricing_deeper.py` | Deviations real but gone at the next second's prices | FAIL |

## Buying — volatility, regimes, calendar

| Test | Script | Result | Verdict |
|---|---|---|---|
| Long straddle atlas (276 time × hold × day-type cells) | `buy_straddle_atlas.py` | **0 of 276 positive in 2025-26** — options over-priced everywhere | FAIL |
| Wide first hour / gap → straddle; expiry-afternoon momentum; trend-day follow | `buy_studies_345.py` | 0 / 18, 0 / 81, 0 / 12 | FAIL |
| Regime timing (trend, efficiency, own momentum) | `buy_regime.py` | No filter separates good years in advance | FAIL |
| Event-day ATM buy (RBI / Budget / FOMC / election) | `event_buy.py` | Fails its bar | FAIL |
| Turn-of-month (L−2 → 3rd day), NIFTY daily 1995-2026 | `buy_turn_of_month.py` | +1.16% / +0.89% / +0.51% per decade (t 4.1 / 2.5 / 2.3); flat 2024-26 | **LEAD** (later) |
| Size model vs straddle price, held to the close | `deep_buy_size.py` (`RICH=1`) | Top 10%, one a day: +₹151 / +₹484; positive every year 2023-26 | **LEAD** |
| … exits for it (48) | `deep_buy_exits.py` | +50% / −25%: +₹272 / +₹512, less best-day dependent | LEAD |
| … robustness (5 model settings × cut-offs) | `deep_buy_robust.py` | Top 10% positive in all 5 settings, both periods; top 15–20% ≈ 0 | **LEAD → Vol-buy paper book** |
| … Deflated Sharpe (5 Dec, protocol check) | `vol_buy_dsr.py` | 119 trades, t 1.42, Sharpe 0.130 = the best-of-48 luck level (0.125); DSR 0.52 / 0.38 / 0.26 for 48 / 210 / 1,000 tries; needs ~535 trades for t 3 | **Not distinguishable from luck** — paper only |
| White Reality Check + Hansen SPA over a buying universe (22 Dec): 22 entry times × 4 holds × 7 rules (straddle, CE, PE, follow / fade last 15 min, follow / fade move since open) × 3 day filters + 48 Vol-buy exits = 1,932 daily P&L series vs not trading | `reality_check_spa.py` | 712 days: 98 of 1,932 positive, best t 1.44; RC p 1.000, SPA p 1.000 (lower–upper 0.984–1.000); SEARCH RC 0.41 / SPA 0.99–1.00; TEST RC 1.000 / SPA 0.99–1.00; Vol-buy vs its own 48 exits RC 0.13, SPA 0.18 | FAIL — best of the search does not beat not trading |
| Buy fear (VIX spike → long NIFTY 5 / 10 / 20 days) | `repo_ideas.py` (A) | No excess with t ≥ 2; −17% to −34% worst trades | FAIL |
| Muravyev-Ni intraday long volatility on NIFTY | (inline check, 4 Dec; see mind map 17) | Gross ≈ 0 in 2023-26; negative after costs | FAIL |
| Goyal-Saretto realised vs implied, no ML | `literature_setups.py` (L3) | Top 10% / 20% −₹299 / −₹601 and −₹484 / −₹511 | FAIL (model needed) |

## Buying — flow, open interest, volume, breadth

| Test | Script | Result | Verdict |
|---|---|---|---|
| OI walls / writing flow / PCR change | `oi_direction.py` | Writing flow +4.1 pts / 60 min (t 3.7) 2023-24; options lose; OI data empty from 2025 | FAIL (colour real, small) |
| Writing flow re-scaled; as a selling side-chooser | `oi_flow_v2.py` | +4.6 pts (t 4.2) 2023-24; side-chooser −₹15k / −₹1k | FAIL |
| Size + colour combined | `size_colour.py` | −₹21 a trade (independent slots), −₹44 (one at a time, 30% bands) | FAIL → paper book (data collector) |
| Opening put / call volume (Maurer & Mueller) | `literature_setups.py` (L1) | The paper's direction wrong in 2023-24, gone in 2025-26 | FAIL |
| Intraday put / call volume flow (Pan-Poteshman style) | `literature_setups.py` (L2) | +3.3 pts (t 2.7) 2023-24 → +0.5 2025-26; options lose | FAIL |
| TRIN breadth (Arms index) | `repo_ideas.py` (B) | Close → close ≈ 0; intraday +0.08% (t 1.7) | FAIL (weak lean) |
| FII / Pro / Client positioning | `buy_fii.py` (stopped: already tested 23 Nov) | Rejected 23 Nov | FAIL |

## Buying — machine learning and models

| Test | Script | Result | Verdict |
|---|---|---|---|
| Candle-type GPT (64 types, transformer) | `candle_tokens.py` | Size corr 0.58; 15-min direction AUC 0.508 | FAIL (size only) |
| Chart-image CNN | `candle_images.py` | AUC 0.510 | FAIL |
| Size forecast vs straddle price, 30 / 60 min | `size_vs_implied.py` | Flat across deciles; both sides lose to costs | FAIL |
| ai_agent (ridge per action) retrained on 42k rows | `ai_agent_retrain.py` | Never buys; sells −₹142 out of sample; no skill | FAIL |
| LightGBM + Greeks + regimes (v1) | `greeks_lgbm.py` | Top 5%: CE +₹5, straddle −₹27 (vs −₹173 / −₹400 all) — skill, no profit | FAIL |
| LightGBM + XGBoost + HMM + IV forecast + risk engine (v2) | `greeks_stack_v2.py` | PE 60 min +₹223 (t 1.1, 109 trades); CE −₹92; straddle −₹518; IV forecast corr +0.08; risk engine cuts drawdown, not loss | FAIL |
| v3: 96 combinations × 3 targets, chosen on rolling 2024 folds | `greeks_stack_search.py` | CE winner −₹33 on 2025-26 (walk-forward +₹211, t 0.8); PE and straddle: no combination positive in all 3 folds | FAIL — no book |
| v3 overfitting check (PBO, 12,870 halvings, quarterly-refit out-of-sample P&L 2024-26) | `greeks_stack_pbo.py` | PBO 0.61 / 0.59 / 0.56 (CE / PE / straddle): picking the best combo is worse than a coin flip; CE family positive only from 2026 (2025 median +₹1/day) | FAIL (confirms) |

## Model-vote books

| Test | Script | Result | Verdict |
|---|---|---|---|
| Gap / big-move stress test | `vote_gap_stress.py` | Money only on ≥ 250-pt days; bleeds on quiet days | — |
| Exit rules on recorded days | `vote_exits.py` | Option stop −25% helps the aggressive copy (+₹19k, t 1.7) | FAIL (no change) |
| Exit rules offline, 712 days | `vote_exits_offline.py` | Aggressive opt25 2025 −₹33k / 2026 +₹18k; **both books lose on unseen 2025-26** | FAIL |

## Selling

| Test | Script | Result | Verdict |
|---|---|---|---|
| Families A–G (strangles, condors, asymmetric, rich-only, management, eve variants) | `sell_A.py`, `sell_A_validate.py`, `sell_B.py` … `sell_G.py` | See selling-search.md | mostly FAIL |
| Final 2025-26, run once | `sell_final.py` | All 3 candidates FAIL (2026 −₹66.9k for k3 ±1.5%) | FAIL |
| SENSEX weekly selling (BSE prices) | `sell_sensex.py` | Eve-close ±0.5% strangle +₹1,043 / +₹1,201 a week (t 3.2 / 3.3) | **PASS → SENSEX eve book** |
| SENSEX eve on real minute data / modelled stops / why SENSEX | `eve_intraday.py`, `eve_stop_model.py`, `sensex_vs_nifty_iv.py` | +₹705 a week on real minutes (t 3.2) | PASS (confirms) |
| … Deflated Sharpe before live (17 Dec) | `eve_strangle_dsr.py` | NIFTY eve ±1% (392 weeks 2019-26): t 5.4, DSR 0.98 / 0.83 / 0.44 at N 30 / 150 / 1,000; stressed fills t 2.85, DSR 0.85 / 0.67 / 0.46; all 30 grid cells positive, both halves t 3.8 / 3.9. SENSEX eve-close ±0.5% (143 weeks, real 1-min): t 3.2, DSR 0.92 / 0.79 / 0.66 at N 18 / 150 / 1,000; first half t 1.1, second 3.2 | **Below the 0.95 bar at a realistic N (~150)** — real, broad effect (every cell positive) but size uncertain; paper |
| Mixing the books (18 Dec, operator: "mix where there is an edge") | `books_mix.py` | A: NIFTY eve ±1% + SENSEX eve-close together, 143 common weeks 2023-26: +₹1,426 a week, t 4.0, correlation +0.16, both lose the same week 13 of 143, maxDD −₹20.7k, DSR 0.89 at N 150; first half t 0.7, second half t 4.5. B: Vol-buy forecast R as a skip filter on either strangle: skipped weeks were profitable (+₹920 / +₹787), no help | A: best combination found, still below DSR 0.95, edge mostly 2025-26; B: FAIL |
| Expiry-afternoon straddle on recorded expiries | `sell_pm.py` | 13:00 → 15:10 +₹676 an expiry (10 expiries) | small sample |
| Stress test of the expiry-selling core | `sell_stress.py` | See todo.md | — |
| Intraday selling scalper (36 cells) | `sell_scalp_1m.py` | None passes | FAIL |
| Expiry-day decay scalper (80 cells) | `expiry_theta_scalp.py` | Strong 2023-24, faded 2025-26 | FAIL |
| Self-adjusting (re-centring) intraday short straddle (22 Dec, from an outside slide): sell ATM 09:20 / 10:00; when NIFTY crosses a breakeven (strike ± credit; also ×0.5, 50 pts, 100 pts; close or high/low) buy back and sell the new ATM straddle; flat 15:14. Real 1-min prices, sell open −0.5 / buy close +0.5, charges, 1 lot | `adjusting_straddle.py`, log `adjusting_straddle.log` | 712 days. Slide rule (09:20, breakeven ×1, close): all days −₹225 / +₹29 a day (t −1.1 / +0.1), no better than the plain straddle (−₹363 / +₹141). Expiry days +₹149 / +₹466 (t 0.2 / 0.8); best of 20 expiry cells 10:00, 100 pts on high/low +₹147 / +₹740 (t 0.3 / 1.5). Tighter re-centring loses to costs: ×0.5 on expiry days 13–20 straddles a day, −₹1,400 to −₹3,000 a day; 50 pts −₹900 to −₹1,700 a day on other days. Re-centring cuts the worst day (−₹27.6k → −₹15k) but adds no edge | FAIL |
| Outside SELLING sweep (22 Dec, operator: "verify all strategies under the sun on selling"): 51 published rules from AlgoTest (920 straddle, trail / re-entry at cost, VWAP / SuperTrend / momentum straddles), TradesViz, marketcalls, TradingQnA, Tradetron (₹150 strangle), AlgoBulls, Samco, OpenAlgo rolling straddle, a Medium "optimized 920", a Stackademic 9:30 strangle sweep, an expiry strangle example, and the academic overnight test (close → next open); each as stated, every reading of vague ones | `outside_sell_sweep.py`, `sell_engine.py`, log `outside_sell_sweep.log` | 712 days, real 1-min prices, charges, 1 lot: **0 of 51 with t ≥ 3 in both periods; 6 positive in both, all expiry-day or overnight.** AlgoTest 920 (25% leg SL) −₹110 / −₹235 a day; iron condors −₹286 to −₹524 (t −2.6 to −4.2); VWAP / SuperTrend straddles all negative (1-min SuperTrend t −6 / −7); re-entry, trail-to-cost, rolling all negative. Best: expiry-day ±200 strangle, combined stop 1.9× credit, +₹180 / +₹664 an expiry (t 0.8 / 2.4, dd −₹6k); 920 on expiry days only +₹261 / +₹520 (t 0.8 / 1.3). Overnight 15:20 → 09:16 ATM straddle +₹18 / +₹74 (t 0.2 / 0.4), as the paper found (premium earned overnight, eaten by costs). Untestable here: monthly 30–60-day strangles, Cboe PUT / CNDR / BFLY, highest-OI strikes, delta adjustments | FAIL |
| Own selling grid + Reality Check / SPA (22 Dec): 8 entry times × 10 structures (straddle, strangles ±100/200/300, ₹20/50/100 premium, iron fly 200/400, condor 200) × 15 stop rules (none, leg 20–100%, trail to cost, 1 re-entry, combined 20/30/50%) × 3 targets × 3 day filters = 10,800 daily P&L series | `sell_grid_sweep.py`, log `sell_grid_sweep.log` | 374 of 10,710 positive in both periods, **358 of them expiry-day rules**; iron flies / condors 5 of 3,150. Whole universe: RC p 0.81, SPA 0.19–0.63 (SEARCH RC 0.995). **Expiry-day family alone (146 expiries, 3,600 rules): RC p 0.061, SPA 0.10–0.27 — close, not significant.** Best: 09:16 strangle ±100, combined stop +50%, +₹534 / +₹1,474 an expiry (t 1.4 / 2.8, dd −₹10k); moved to 09:17 / 09:18 / 09:20 it falls to +₹341–386 / +₹718–833 (t ≤ 1.8): part of the edge is the 09:16 opening print, which real fills miss by ~6%. Expiry-morning selling with a wide combined stop is the only family that leans positive; not a proven edge | FAIL (expiry-morning family a lean) |
| Operator's expiry-day rule (23 Dec): sell at 10:00 on the expiry day (NIFTY Tuesday, SENSEX Thursday), no stop, broker square-off ~15:25; ATM straddle / 0.5% / 1% strangles, also the buyer's side and a 15:15 exit. 1 lot (65 / 20), charges | `expiry_10am_sell.py` (A: 1-min last trades Aug 2023 – May 2026), `expiry_10am_sell_bidask.py` (B: 1-min bid / ask Aug – Dec 2026), logs alongside | **NIFTY sell ATM straddle:** A 2023–24 −₹176 a day, Jan–Aug 2025 −₹446, Sep 2025 on (Tuesdays) **+₹1,632 (t 2.3, 70% won, worst −₹10k)**; B 17 Tuesdays +₹894 (t 0.8, worst −₹10k). 1% strangle: Sep 2025 on +₹637 (t 4.5, 89% won), B +₹544 (t 2.9, 94% won, worst −₹1.8k), but Jan–Aug 2025 −₹450 a day with a −₹15.7k day. **SENSEX sell ATM straddle:** A Sep 2025 on (Thursdays) −₹633 a day, B 18 Thursdays −₹199; 1% strangle A −₹75 (worst −₹16.6k), B +₹683 (t 3.8). Buying the same legs loses in almost every period (NIFTY Sep 2025 on −₹2,084 a day, t −3.0). Selling's sign follows the period: positive only since the Tuesday expiry for NIFTY, mixed for SENSEX | NIFTY recent lean, not proven; SENSEX FAIL |
| Operator's weekly iron condor (23 Dec screenshot: NIFTY 29 Dec, spot 25,526, buy 24750 PE / sell 25100 PE / sell 26000 CE / buy 26350 CE, credit 24.5 pts = ₹1,593): same shape every week (short put −1.67%, short call +1.86%, wings 1.37% beyond), entered k = 1–4 sessions before expiry at 10:00 or 15:15, held to expiry, settled at intrinsic, charges and exercise STT, 1 lot | `ic_weekly_test.py`, log `ic_weekly_test.log` (A: raw 1-min last trades, every strike, 146 weeks Aug 2023 – Jul 2026; B: 1-min bid / ask, 17 Tuesdays Aug – Dec 2026) | Screenshot timing (k 3): A **+₹340 a week (t 0.8)**, 84% won, worst −₹21.4k, maxDD −₹35.8k; by period −₹181 / +₹525 / +₹1,206; B **−₹674 to −₹730 a week**, 81% won, worst −₹19.7k (two November weeks −₹16.5k and −₹18.5k erase ~10 winning weeks). Normal Wednesday (k 4): A −₹130 / −₹188 a week, maxDD −₹62k; B −₹941 / −₹1,084. k 1–2: A −₹98 to +₹205, B −₹247 to +₹575. Shape: small weekly wins (₹1–4k), one ₹15–20k loss every 6–8 weeks; no k / time positive in both datasets with t ≥ 2 | FAIL |
| Operator's overnight straddle (27 Dec): ATM straddle at 15:00, close 09:30 next session, long and short; nearest weekly expiry alive next morning; NIFTY and SENSEX, 1 lot, charges | `overnight_straddle.py`, log `overnight_straddle.log` (A: 1-min last trades ±0.5, Aug 2023 – Jul 2026; B: 1-min bid / ask, Aug – Dec 2026) | A NIFTY 693 nights: **long −₹461 a night (t −3.5, 27% won)**, short −₹69 (t −0.5, 62% won, worst −₹35.9k, maxDD −₹1.0 lakh). A SENSEX 665: long −₹367 (t −2.7), short +₹16 (t 0.1, worst −₹34.8k). B NIFTY 83: long −₹233, short −₹119; B SENSEX 84: long +₹24, short −₹404. Splits disagree between A and B (e.g. NIFTY long on expiry day A −₹146, B +₹927 on 16 nights; short on expiry eve A +₹222 t 0.6, B +₹968 on 17). Short over weekends / holidays loses in A (NIFTY −₹522, SENSEX −₹571 a night). Same as the outside sweep's 15:20 → 09:16 test: the overnight premium is small and costs and gaps take it | FAIL |
| Calm-filtered straddle selling | `deep_sell_calm.py` | Not run (operator: buying only) | — |
| Today's short straddle from the depth tape | `today_short_straddle.py` | One-day check | — |

## Arbitrage and mispricing

| Test | Script | Result | Verdict |
|---|---|---|---|
| Index option boxes and conversions / reversals (22 Dec, second broker's 1-second best bid / ask, 16–22 Dec): every box up to 20 strikes wide, both ways, on the nearest weekly and the month-end expiry; conversions / reversals of the month-end options against the same-expiry future. 1 lot a leg, held to expiry, all charges, STT on in-the-money long legs, interest at 6.5%; fill all legs L s after the signal | `nubra_opt_arb.py` | NIFTY, 5 days. Signals ≥ ₹100 net: weekly boxes 378 — +₹61,859 at L 0, **−₹15,688 at L 1**, −₹22,748 at L 2; month-end boxes 2 (+₹338 / −₹286); conversions / reversals 6 (+₹813 / +₹164 / −₹407). Median signal lives 1 s; most on the expiry day (some box > 0 in 41% of seconds on 22 Dec vs 1–3% on other days). Same-second "edges" are snapshot timing in fast markets (legs sampled at different moments within the second; e.g. a put 185 → 175 between snapshots); no quote size in the data, so even L 1 is optimistic. Other indices pending as their data converts | FAIL |
| Boxes and conversions on the other indices (30 Dec; same method as the NIFTY row, 1-second bid / ask 16–22 Dec): SENSEX weekly / next weekly / monthly, BANKNIFTY, FINNIFTY, MIDCPNIFTY, NIFTYNXT50, BANKEX monthly | `nubra_opt_arb.py --under …`, log `nubra_opt_arb_other.log` | Negative at L ≥ 1 s for BANKNIFTY (box ₹100+ −₹26k, conv −₹38.7k at L 2), MIDCPNIFTY, FINNIFTY, SENSEX weekly; NIFTYNXT50 / BANKEX boxes never > 0. Exceptions: **SENSEX monthly box ₹300+ 299 episodes, +₹97k at L 1, +₹77k at L 2, +₹19k at L 5** (same contracts as SENSEX next-weekly from 18 Dec, which agrees), BANKEX conv / rev ₹100+ 7 episodes +₹7.6k. Diagnosis: each day's SENSEX monthly episodes share ONE odd strike — 16 Dec 82900, 17 Dec 82600 (traded 1–5 seconds all day, quote 8–15 minutes old, a stale resting order), 22 Dec 83900 (fresh quote, mispriced ~85 s); 18 Dec only 1-second blips; 21 Dec none. So ~1 independent chance a day worth ₹1–1.8k a lot, size unknown (no depth) and possibly a single stale order | lean: SENSEX monthly worth watching live (size, exchange time), not proven |
| NSE–BSE stock pairs on 1-second quotes (22 Dec): gap = BSE bid − NSE ask or NSE bid − BSE ask, ₹1 lakh a trade, net of all 4 orders' charges ≥ ₹1 / 100 / 300 / 500; fill L = 0 / 1 / 2 / 5 s later; exit when the unwind is ≥ 0 or 15:15; gap persistence and whether each exchange traded in the signal second | `nubra_arb_nse_bse.py` (arg: group) | 5 days, ₹100 bar, L 1: large 55 trades **−₹11,913** (L 0 +₹19,793); mid 175 **−₹40,551** (L 0 +₹63,725); small 1,510 **−₹2.9 lakh** (L 0 +₹6.1 lakh). Small ₹300: 532, −₹49,378. Small ₹500: 246, **+₹7,660 (+₹31 a trade, 23% won)** at L 1, −₹22k at L 2, −₹41k at L 5; by day +1,299 / +8,388 / +1,519 / +3,051 / −6,596. Gaps last a median 1 s; NSE traded in 92–96% of signal seconds, BSE in 67–88% (large / mid). Zero bid / ask is a missing side, not a price (a bug that first showed ₹274 crore in the small group). Only small ₹500 at L 1 survived, and only on snapshots: the live paper book below lost ₹480 a trade on it | FAIL |
| Paper box / conversion logger on the live order book (from 23 Dec; no orders): NIFTY weekly ATM ±12, month-end chain + future, SENSEX weekly; every 100 ms all boxes up to 20 strikes and all conversions / reversals, same charges as `nubra_opt_arb.py`; a signal (net ≥ ₹100 a lot) is re-read at +0.1 / 0.5 / 1 / 2 / 5 s, with lots offered at the worst leg, the spread of the legs' exchange timestamps and the feed's age | `nubra_box_paper.py` (`--replay` dry run on 1 s history, `--report`) | Replay of 21 Dec: 181 signals, +₹23.5k as seen, −₹24.3k re-read 1 s later, none at or above break-even. **Live 23 Dec** (server; the order book comes at 1 s, the 100 ms rate is refused): 14,677 signals ≥ ₹100 from 09:17 to 09:55, +₹23.3 lakh as seen, only 685 (4.7%) still ≥ 0 one second later; median spread of the legs' exchange times 980 ms, so nearly every signal is legs quoted in different seconds. Paper-filling every signal: 7,347 fills in 6 minutes, −₹11.6 lakh, 444 won (set aside, `paper_arb_box.uncapped-*.jsonl`). Then the best signal per chain, at most one fill per chain every 10 s (`FILL_GAP`): 167 fills to 09:55, **−₹18,735**, 11 won (NIFTY 81 / −₹9,744, SENSEX 86 / −₹8,992). At ₹500 from 09:55: one burst of 113 signals in one second (14:12:53), 2 fills, −₹326; best re-read 1 s later +₹50 | FAIL |
| NSE–BSE stock-pair paper book on the live order book (from 23 Dec, server, no orders; operator: "run arb tomorrow and see the result"): 648 pairs (large / mid / small), every 100 ms gap = BSE bid − NSE ask or NSE bid − BSE ask, ₹1 lakh a trade; est net after all 4 orders' charges ≥ ₹100 → paper fill 1 s later at the quotes then; exit when the unwind is ≥ 0 (filled 1 s later) or 15:15; signals log the gap 0.1 / 0.5 / 1 / 2 s later, shares offered and the NSE–BSE quote time difference | `nubra_eq_paper.py` (hosted by `nubra_box_paper.py --eq`) | Replay of 22 Dec (45 large pairs, 1 s history): 18 signals, 18 fills, −₹5,755, 0 won. **Live 23 Dec**, ₹100 bar (09:17–09:55 entries): 394 trades, **−₹1,65,312**, 14 won; charges ₹66,117, so −₹99,194 before charges; the gap had closed or flipped by the fill in 366 of 394; large 18 / −₹7,134, mid 37 / −₹16,010, small 339 / −₹1,42,168. ₹500 bar (`--eq-thr 500`, from 09:55): 119 trades, **−₹57,048**, 3 won (−₹480 a trade); −₹37,090 before charges; gap gone or flipped at the fill in 105 of 119; of the signals, 14 of 119 still had a gap 1 s later; small 99 / −₹46,726, mid 18 / −₹9,572, large 2 / −₹750. A few illiquid names re-fire all day (MARSONS 12, MANAKCOAT 10 at ₹500). Day: 513 trades, −₹2,22,359, 17 won. The 1 s study's one survivor (small, ₹500, +₹31 a trade) is a snapshot effect | FAIL |
| Arb paper books: can the winners be picked? (30 Dec, live 23, 24, 28, 29 Dec; rules looked for on 23–24, checked on 28–29) | `arb_books_filter.py <copied data dir>` | **Stocks:** 85 trades signalled at 09:13 (pre-open, not fillable) 'won' 98%, +₹90,963: a logger bug (starts 09:13); fixed, no entries before 09:15 (`FIRST_ENTRY`). From 09:15 every day loses (677 ₹500+ trades, −₹3.05 lakh, 7% won). Best rule found: gap still ≥ 90% of itself 0.5 s after the signal: 151 trades −₹24,654 (25% won), only est ≥ ₹800 positive (56 trades, +₹9.9k, post-hoc); median shares on offer 2–4% of a ₹1 lakh trade, so even winners cannot be filled at size. Quote age, first signal of the day, group, hour, price, side: no reliable split. **Boxes:** 4,448 ₹500+ signals, 16–21% still positive at 1 s; 'still ≥ ₹500 at 0.5 s' −₹281 / −₹28 a signal; legs within 300 ms 25 signals, negative | FAIL: no filter picks the winners |

## LLM books

| Test | Script | Result |
|---|---|---|
| LLM buyer vs G2T10 guards, tracked | `llm_g2t10_guards_track.py` | Baseline 11–16 Nov: as is −₹6,076, + guards −₹782 |
| Scout + code risk veto on historical LLM buys | `scout_risk_code_veto.py` | Paper check (see todo.md) |

## Earlier tests whose scripts are gone

Before ~1 Dec the scratch scripts lived in each session's temporary folder and were lost when sessions ended. Their
rules and results are recorded in `doc/todo.md` (search the name): the 14-model vote and model zoo (`vote.py`,
`trees_only.py`, `dl_only.py`, `fm_forecast.py`, `zoo2.py`), all-inputs and post-2023 ML (`rich_models.py`, `post23.py`),
RL buyer (`rl_buyer.py`), 1,152-rule and 110,000-combination scans (`universe_scan.py`, `universe_combos.py`), ICT and
the operator's 8-item list (`ict2.py`, `stretch_spread.py`, `stretch_real.py`, `pead_calls.py`, `buy_regimes.py`,
`calendar_real.py`), results drift (`pead.py`, `pead8.py` — **PASS, 8 of 8 years**), institutional flow (`inst_flow.py`),
SSRN papers (`ssrn_stock.py`, `ssrn_nifty.py`, `ssrn_intraday.py`), long / short iron flies, equal-premium strangles,
expiry hedged strangles, real-price expiry checks, trade-flow and OI scalps, passive spread capture, ETF and option
arbitrage, Kronos on other markets.
