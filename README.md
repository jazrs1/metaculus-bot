# metaculus-bot

Forecasting bot for the Metaculus FutureEval tournaments (seasonal $50k tournament + biweekly $1k MiniBench).
Built on the official [Metaculus template](https://github.com/Metaculus/metac-bot-template); `main.py` is the template, `bot.py` is what runs.

## What bot.py adds to the template
- **Model ensemble**: each forecast on a question comes from a different model; the median is submitted.
- **Critic pass**: every draft is reviewed by a different model (resolution criteria, base rates, overconfidence), then revised.
- **Probability clamp**: binary forecasts stay inside 3%–97% so one confident miss can't erase many good forecasts.

## Setup (once)
1. Create a bot account and copy its token: https://www.metaculus.com/futureeval/participate/
2. Submit the participation form (required for prizes, and it is the free-credits application): https://forms.gle/aQdYMq9Pisrf1v7d8
3. Put this folder in a **public** GitHub repo (public = free Actions minutes, and open-source bots get a larger credit allocation).
4. In the repo: Settings → Secrets and variables → Actions → add secrets
   - `METACULUS_TOKEN` (from step 1)
   - `OPENROUTER_API_KEY` (the key Metaculus sends after step 2, or your own from https://openrouter.ai/keys)
   - optional: `ASKNEWS_CLIENT_ID`, `ASKNEWS_SECRET` (free for bot accounts, better research)
5. Actions tab → "Test bot" → Run workflow. It forecasts on the bot testing area (no prizes, safe).
6. Nothing else: the "Forecast on new AI tournament questions" workflow runs every 20 minutes and skips questions already forecasted.

## Settings (optional repo *variables*, same settings page)
| Variable | Default | Meaning |
|---|---|---|
| `FORECAST_MODELS` | `openrouter/anthropic/claude-opus-5.5,openrouter/openai/gpt-6.2-sol,openrouter/google/gemini-4-neon` | comma-separated models, one forecast each in rotation |
| `CRITIC_ROUNDS` | `1` | `0` turns the critic off (about a third of the cost) |
| `PREDICTIONS_PER_QUESTION` | `3` | forecasts per question |

MiniBench mode ignores the three model settings above. Its own switch is `MINIBENCH_EXTRA_RESEARCH` (default on): a second
AskNews search, the pages linked in the question, and US government weather data. Set it to `false` for one plain news search.

Cost per question is roughly (1 research call) + PREDICTIONS × (1 + 2 × CRITIC_ROUNDS) model calls + small parsing calls.
To stretch a small credit grant: set `CRITIC_ROUNDS=0` or swap the first model for `openrouter/anthropic/claude-sonnet-5.5`.

## Local commands
```
uv sync --locked
uv run python tests/test_offline.py          # no keys or network needed
uv run python bot.py --mode test_questions --no-publish
uv run python bot.py --mode minibench
```

## Known limits
- Never run live yet: logic is checked offline with faked model calls only. Run "Test bot" before trusting it.
- No calibration from past results yet; that needs a few resolved MiniBench rounds of our own forecasts first.
- Model names go stale. If a run fails with "model not found", update `FORECAST_MODELS`.
