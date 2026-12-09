"""Offline checks for MiniBench mode: no API keys, no network, no model calls."""
import asyncio, os, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("METACULUS_TOKEN", "test")
from forecasting_tools import BinaryQuestion, GeneralLlm, MonetaryCostManager
import bot as b

SONNET, HAIKU = "anthropic/claude-sonnet-5-5", "anthropic/claude-haiku-5-5"


def check_models():
    # MiniBench ignores FORECAST_MODELS / HELPER_MODEL, even if they name a Fable model.
    with patch.dict(os.environ, {"FORECAST_MODELS": "anthropic/claude-fable-5-2", "HELPER_MODEL": "anthropic/claude-fable-5-2",
                                 "OPENROUTER_API_KEY": "x"}):
        bot = b.make_bot(False, "minibench")
        llms = bot._llms
        assert [llm.model for llm in bot._ensemble] == [SONNET], bot._ensemble
        assert bot._ensemble[0].critic.model == SONNET
        assert GeneralLlm.to_model_name(llms["default"]) == SONNET, llms
        assert GeneralLlm.to_model_name(llms["parser"]) == HAIKU, llms
        assert GeneralLlm.to_model_name(llms["summarizer"]) == HAIKU, llms
        b.assert_no_fable(bot)  # must not raise
        # tournament mode still reads FORECAST_MODELS exactly as before
        assert [llm.model for llm in b.make_bot(False)._ensemble] == ["anthropic/claude-fable-5-2"]
    # the guard does fire on a Fable model
    bot._ensemble[0].critic = GeneralLlm(model="anthropic/claude-fable-5-2")
    try:
        b.assert_no_fable(bot)
        raise AssertionError("assert_no_fable should have refused")
    except SystemExit:
        pass
    # research filtering uses Haiku when only Exa is available
    with patch.dict(os.environ, {"EXA_API_KEY": "x"}):
        os.environ.pop("ASKNEWS_CLIENT_ID", None); os.environ.pop("ASKNEWS_API_KEY", None)
        assert b.minibench_helper_llms()["researcher"] == f"smart-searcher/{HAIKU}"


def check_ledger(tmp: Path):
    ledger = tmp / "ledger.json"
    assert b.load_ledger(ledger) == {}
    assert b.record_spend(ledger, 33204, "MiniBench", 1.25) == 1.25
    assert b.record_spend(ledger, 33204, "MiniBench", 0.5) == 1.75
    assert b.record_spend(ledger, 40000, "Next", 0.1) == 0.1  # a new cycle starts from zero
    assert b.load_ledger(ledger)["33204"]["spent_usd"] == 1.75


def make_question(i):
    return BinaryQuestion(question_text=f"Q{i}?", id_of_post=i, id_of_question=i,
                          page_url=f"https://www.metaculus.com/questions/{i}", already_forecasted=False)


class FakeClient:
    def __init__(self, n): self.questions = [make_question(i) for i in range(1, n + 1)]
    def get_all_open_questions_from_tournament(self, tid): return list(self.questions)


async def check_stops_at_cap():
    bot = b.make_bot(False, "minibench")
    done = []

    async def fake_forecast(questions, return_exceptions=False):
        MonetaryCostManager.increase_current_usage_in_parent_managers(0.3)
        done.append(questions[0].id_of_post)
        return [f"report {questions[0].id_of_post}"]

    with patch.object(bot, "forecast_questions", fake_forecast):
        with MonetaryCostManager(1.0) as cm:  # $1 left, $0.50 reserve, $0.30 a question
            reports = await b.forecast_minibench(bot, FakeClient(5), 1, cm, 0.5, None, None)
    assert done == [1, 2], done  # third question would start with only $0.40 left
    assert reports == ["report 1", "report 2"]


def check_run_skips_when_cycle_spent(tmp: Path):
    ledger = tmp / "spent.json"
    b.record_spend(ledger, 33204, "MiniBench", 9.8)
    bot = b.make_bot(False, "minibench")
    args = SimpleNamespace(max_questions=None, post_ids=None)
    with patch.dict(os.environ, {"MINIBENCH_SPEND_LEDGER": str(ledger), "MINIBENCH_CYCLE_CAP_USD": "10"}), \
         patch.object(b, "resolve_minibench_cycle", lambda: (33204, "MiniBench")), \
         patch.object(b, "forecast_minibench", side_effect=AssertionError("must not forecast")):
        assert b.run_minibench(bot, FakeClient(3), args) == []
    assert b.load_ledger(ledger)["33204"]["spent_usd"] == 9.8  # nothing added


with tempfile.TemporaryDirectory() as d:
    check_models()
    check_ledger(Path(d))
    asyncio.run(check_stops_at_cap())
    check_run_skips_when_cycle_spent(Path(d))
print("ALL MINIBENCH OFFLINE CHECKS PASSED")
