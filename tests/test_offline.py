"""Offline check: no API keys, no network. Fakes every model call."""
import asyncio, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("METACULUS_TOKEN", "test")
from unittest.mock import patch
from forecasting_tools import GeneralLlm, BinaryQuestion, MultipleChoiceQuestion
import bot as b

calls = []
async def fake_invoke(self, prompt, system_prompt=None):
    kind = ("critique" if "reviewing another forecaster" in prompt
            else "revise" if "REVIEWER'S CRITIQUE" in prompt else "draft")
    calls.append((self.model, kind))
    if kind == "critique":
        return "Too confident; base rate is low. Move down."
    return "Rationale...\nProbability: 99.9%" if kind == "draft" else "Revised.\nProbability: 99.5%"

async def fake_structure(text, output_type, **kw):
    from forecasting_tools import BinaryPrediction
    assert "99.5" in text, "parser should see the REVISED answer"
    return BinaryPrediction(prediction_in_decimal=0.995)

async def run():
    models = ["m/a", "m/b", "m/c"]
    bot = b.EnsembleCriticBot(ensemble=b.build_ensemble(models, 1), probability_floor=0.03,
        research_reports_per_question=1, predictions_per_research_report=3,
        publish_reports_to_metaculus=False, llms={"default": "m/a"})
    q = BinaryQuestion(question_text="Will X happen?", id_of_post=1, id_of_question=1,
        background_info="bg", resolution_criteria="rc", fine_print="fp")
    with patch.object(GeneralLlm, "invoke", fake_invoke), patch("main.structure_output", fake_structure):
        preds = await asyncio.gather(*[bot._run_forecast_on_binary(q, "research") for _ in range(3)])
    assert [p.prediction_value for p in preds] == [0.97] * 3, preds
    drafts = sorted(m for m, k in calls if k == "draft")
    critics = {(m, k) for m, k in calls if k == "critique"}
    assert drafts == models, drafts                       # each model forecasts once
    assert len(calls) == 9, calls                          # draft + critique + revise, x3
    # critic is always a different model than the drafter
    seq = {}
    for m, k in calls: seq.setdefault(k, []).append(m)
    assert set(seq["critique"]) == set(models)
    # non-forecast prompts skip the critic
    calls.clear()
    with patch.object(GeneralLlm, "invoke", fake_invoke):
        await bot._ensemble[0].invoke("summarize this")
    assert len(calls) == 1
    # critic failure keeps the draft
    async def boom(self, prompt, system_prompt=None):
        if "reviewing another" in prompt: raise RuntimeError("down")
        return "Probability: 60%"
    with patch.object(GeneralLlm, "invoke", boom):
        out = await bot._ensemble[0].invoke("You are a professional forecaster ...")
    assert out == "Probability: 60%"
    assert b.clamp_probability(0.001, 0.03) == 0.03 and b.clamp_probability(0.5, 0.03) == 0.5
    assert b._env("NOPE_UNSET", "x") == "x"; os.environ["EMPTY_V"] = ""; assert b._env("EMPTY_V", "y") == "y"

    # --- clamped binary forecasts explain the changed number in the posted reasoning
    note = "Submitted as 97%: this bot never forecasts below 3% or above 97%."
    assert all(p.reasoning.rstrip().endswith(note) for p in preds), preds[0].reasoning
    async def mild(self, prompt, system_prompt=None): return "Probability: 60%"
    async def parse_60(text, output_type, **kw):
        from forecasting_tools import BinaryPrediction
        return BinaryPrediction(prediction_in_decimal=0.6)
    with patch.object(GeneralLlm, "invoke", mild), patch("main.structure_output", parse_60):
        unclamped = await bot._run_forecast_on_binary(q, "research")
    assert unclamped.prediction_value == 0.6 and "Submitted as" not in unclamped.reasoning

    await check_percentile_repair(bot)
    await check_empty_research(bot, q)
    print("ALL OFFLINE CHECKS PASSED")


def strictly_increasing(values):
    return all(a < b for a, b in zip(values, values[1:]))


async def check_percentile_repair(bot):
    from datetime import datetime, timezone
    from forecasting_tools import DateQuestion, NumericDistribution, NumericQuestion
    from forecasting_tools.data_models.numeric_report import DatePercentile, Percentile
    utc = timezone.utc
    now = datetime(2026, 12, 7, tzinfo=utc)
    lower, upper = datetime(2025, 6, 1, tzinfo=utc), datetime(2027, 5, 29, tzinfo=utc)
    early = datetime(2027, 4, 15, tzinfo=utc)
    dq = DateQuestion(question_text="When will martial law be lifted?", id_of_post=2, id_of_question=2,
        lower_bound=lower, upper_bound=upper, open_lower_bound=True, open_upper_bound=True)
    heights = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]

    # Question 43324 pattern: 10th percentile at one date, every other percentile at the upper bound.
    declared = [Percentile(percentile=h, value=(early if h == 0.1 else upper).timestamp()) for h in heights]
    fixed, notes = b.repair_percentiles(declared, dq, now=now)
    values = [p.value for p in fixed]
    assert strictly_increasing(values) and strictly_increasing([p.percentile for p in fixed]), fixed
    assert all(now.timestamp() <= v <= upper.timestamp() for v in values), fixed
    assert notes, "the change must be explained in the posted reasoning"
    cdf = NumericDistribution.from_question(fixed, dq).get_cdf()
    # the forecast itself must survive: ~80% still says "after the range", ~10% before the early date
    assert abs(cdf[-1].percentile - 0.2) < 0.03, cdf[-1]
    assert max(p.percentile for p in cdf if p.value <= now.timestamp()) < 0.03, "mass in the past"
    at_early = max(p.percentile for p in cdf if p.value <= early.timestamp())
    assert 0.05 < at_early < 0.13, at_early
    shown = NumericDistribution.from_question(cdf, dq).get_percentiles_at_target_heights()
    assert all(p.value >= now.timestamp() for p in shown), shown  # what the comment prints

    # Percentiles in the past and out of order are moved to now, sorted and spread.
    past = [Percentile(percentile=h, value=datetime(2026, 1 + i, 1, tzinfo=utc).timestamp())
            for i, h in enumerate(reversed(heights))]
    past.sort(key=lambda p: p.percentile)
    fixed, notes = b.repair_percentiles(past, dq, now=now)
    values = [p.value for p in fixed]
    assert strictly_increasing(values) and min(values) >= now.timestamp() and max(values) <= upper.timestamp()
    NumericDistribution.from_question(fixed, dq).get_cdf()

    # Closed bounds: ties at both ends and a value outside the range are spread inside it.
    nq = NumericQuestion(question_text="How many?", id_of_post=3, id_of_question=3, lower_bound=0, upper_bound=100,
        open_lower_bound=False, open_upper_bound=False)
    raw = [0, 0, 50, 100, 100, 140]
    fixed, notes = b.repair_percentiles([Percentile(percentile=h, value=v) for h, v in zip(heights, raw)], nq)
    values = [p.value for p in fixed]
    assert len(fixed) == 6 and strictly_increasing(values) and 0 < values[0] and values[-1] < 100, fixed
    assert values[2] == 50 and values[1] - values[0] < 3, fixed  # small step, untouched middle
    cdf = NumericDistribution.from_question(fixed, nq).get_cdf()
    assert cdf[0].percentile == 0 and abs(cdf[-1].percentile - 1) < 1e-9

    # A healthy forecast is left exactly as it was.
    good = [Percentile(percentile=h, value=v) for h, v in zip(heights, [10, 20, 40, 60, 80, 90])]
    fixed, notes = b.repair_percentiles(good, nq)
    assert fixed == good and notes == [], (fixed, notes)

    # Values that already increase are never moved, however close together (practice run 2 bug:
    # 1, 1.5, 2, 3, 4, 5.5 on a 16-outcome question was stretched to 1, 2, 3.3, 4.7, 6, 7).
    disc = NumericQuestion(question_text="How many of 15?", id_of_post=4, id_of_question=4, lower_bound=-0.5,
        upper_bound=15.5, open_lower_bound=False, open_upper_bound=False, cdf_size=17)
    close = [Percentile(percentile=h, value=v) for h, v in zip(heights, [1, 1.5, 2, 3, 4, 5.5])]
    fixed, notes = b.repair_percentiles(close, disc)
    assert fixed == close and notes == [], (fixed, notes)
    tight = [Percentile(percentile=h, value=v) for h, v in zip(heights, [40, 40.01, 40.02, 40.03, 40.04, 40.05])]
    fixed, notes = b.repair_percentiles(tight, nq)
    assert fixed == tight and notes == [], (fixed, notes)
    # a tie on that discrete question moves only the tied values, by well under one outcome each way
    tied = [Percentile(percentile=h, value=v) for h, v in zip(heights, [1, 2, 2, 3, 4, 5])]
    fixed, notes = b.repair_percentiles(tied, disc)
    values = [p.value for p in fixed]
    assert values[0] == 1 and values[3:] == [3, 4, 5] and notes, fixed
    assert 1.5 < values[1] < 2 < values[2] < 2.5 and abs(values[1] + values[2] - 4) < 1e-9, fixed
    NumericDistribution.from_question(fixed, disc).get_cdf()

    # Ties are centered on their value, not pushed up from it (dry run, question 47078: the source
    # said 8.94, and 8.94 / 8.94 / 8.94 / 8.94 became 8.94 / 8.967 / 8.993 / 9.02).
    river = NumericQuestion(question_text="River level?", id_of_post=5, id_of_question=5, lower_bound=7,
        upper_bound=11, open_lower_bound=True, open_upper_bound=True)
    known = [Percentile(percentile=h, value=v) for h, v in zip(heights, [8.8, 8.94, 8.94, 8.94, 8.94, 9.08])]
    fixed, notes = b.repair_percentiles(known, river)
    values = [p.value for p in fixed]
    assert (values[0], values[-1]) == (8.8, 9.08) and strictly_increasing(values) and notes, fixed
    assert abs(sum(values[1:5]) / 4 - 8.94) < 1e-9 and abs(values[1] + values[4] - 2 * 8.94) < 1e-9, fixed

    # Random forecasts full of ties: always increasing, inside the range, usable, and a mirrored
    # forecast gives the mirrored result, so neither direction is favored.
    import random
    rng = random.Random(0)
    even = [0.1, 0.3, 0.5, 0.7, 0.9]
    for trial in range(400):
        is_open = trial % 2 == 0
        rq = NumericQuestion(question_text="?", id_of_post=6, id_of_question=6, lower_bound=0, upper_bound=100,
            open_lower_bound=is_open, open_upper_bound=is_open)
        raw = sorted(rng.choice([2, 3, 3.1, 50, 50.2, 97, 98, rng.uniform(2, 98)]) for _ in even)
        fixed, _ = b.repair_percentiles([Percentile(percentile=h, value=v) for h, v in zip(even, raw)], rq)
        values = [p.value for p in fixed]
        assert strictly_increasing(values) and values[0] >= 0 and values[-1] <= 100, (raw, values)
        mirrored, _ = b.repair_percentiles(
            [Percentile(percentile=h, value=100 - v) for h, v in zip(even, reversed(raw))], rq)
        assert all(abs(100 - m.value - v) < 1e-6 for m, v in zip(reversed(mirrored), values)), (raw, values)
        if trial < 100:
            NumericDistribution.from_question(fixed, rq).get_cdf()

    # Through the bot itself (template code path): the repair runs and the reasoning says so.
    async def date_answer(self, prompt, system_prompt=None): return "Percentile 10: 2027-04-15 ... Percentile 90: 2027-05-29"
    async def parse_dates(text, output_type, **kw):
        return [DatePercentile(percentile=h, value=early if h == 0.1 else upper) for h in heights]
    with patch.object(GeneralLlm, "invoke", date_answer), patch("main.structure_output", parse_dates):
        made = await bot._date_prompt_to_forecast(dq, "You are a professional forecaster ...")
    declared_values = [p.value for p in made.prediction_value.declared_percentiles]
    assert strictly_increasing(declared_values) and max(declared_values) <= upper.timestamp()
    assert "Submitted percentiles differ" in made.reasoning, made.reasoning
    made.prediction_value.get_cdf()


async def check_empty_research(bot, q):
    from forecasting_tools import BinaryReport, ReasonedPrediction
    from forecasting_tools.data_models.forecast_report import ResearchWithPredictions
    async def must_not_run(self, prompt, system_prompt=None):
        raise AssertionError("summarizer was called with no research")
    with patch.object(GeneralLlm, "invoke", must_not_run):
        assert await bot.summarize_research(q, "") == ""
        assert await bot.summarize_research(q, "  \n ") == ""
    prediction = ReasonedPrediction(prediction_value=0.4, reasoning="Because.\nProbability: 40%")
    def comment(research, summary):
        collection = ResearchWithPredictions(research_report=research, summary_report=summary,
            errors=[], predictions=[prediction])
        return bot._create_comment(q, [collection], 0.4, 0.01, 1.0)
    empty = comment("", "")
    assert "Research Summary" not in empty and "paste" not in empty.lower(), empty
    assert b.NO_RESEARCH_TEXT in empty and "Forecaster 1" in empty and "Because." in empty, empty
    # with real research the summary is still made and shown
    async def summarize(self, prompt, system_prompt=None): return "Sources say X."
    with patch.object(GeneralLlm, "invoke", summarize):
        summary = await bot.summarize_research(q, "Article: X happened.")
    full = comment("Article: X happened.", summary)
    assert "### Research Summary" in full and "Sources say X." in full and b.NO_RESEARCH_TEXT not in full, full
asyncio.run(run())
