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
    print("ALL OFFLINE CHECKS PASSED")
asyncio.run(run())
