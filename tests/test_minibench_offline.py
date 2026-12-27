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
                                 "OPENROUTER_API_KEY": "x", "CRITIC_ROUNDS": "2", "PREDICTIONS_PER_QUESTION": "5"}):
        bot = b.make_bot(False, "minibench")
        llms = bot._llms
        assert [llm.model for llm in bot._ensemble] == [SONNET], bot._ensemble
        assert bot._ensemble[0].critic.model == SONNET
        assert GeneralLlm.to_model_name(llms["default"]) == SONNET, llms
        assert GeneralLlm.to_model_name(llms["parser"]) == HAIKU, llms
        assert GeneralLlm.to_model_name(llms["summarizer"]) == HAIKU, llms
        b.assert_no_fable(bot)  # must not raise
        # 3 forecasts per question, no critic, whatever the repo variables say
        assert bot.predictions_per_research_report == 3 and bot.research_reports_per_question == 1
        assert bot._ensemble[0].critic_rounds == 0
        # tournament mode still reads FORECAST_MODELS exactly as before
        assert [llm.model for llm in b.make_bot(False)._ensemble] == ["anthropic/claude-fable-5-2"]
    # the repo variables as they are set today must not change MiniBench either
    with patch.dict(os.environ, {"FORECAST_MODELS": SONNET, "CRITIC_ROUNDS": "0", "PREDICTIONS_PER_QUESTION": "1"}):
        mb = b.make_bot(False, "minibench")
        assert mb.predictions_per_research_report == 3 and mb._ensemble[0].critic_rounds == 0
        assert GeneralLlm.to_model_name(mb._llms["parser"]) == HAIKU
        # tournament / test mode never forecast MiniBench, so MiniBench only runs with the settings above
        client = SimpleNamespace(CURRENT_AI_COMPETITION_ID="seasonal", CURRENT_MINIBENCH_ID="minibench")
        assert b.non_minibench_tournament_ids("tournament", client) == ["seasonal"]
        assert b.non_minibench_tournament_ids("test_questions", client) == ["bot-testing-area"]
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


ASKNEWS_KEYS = ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "ASKNEWS_API_KEY", "EXA_API_KEY", "PERPLEXITY_API_KEY")


def clean_search_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ASKNEWS_KEYS}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


class FakeNews:
    """Stands in for asknews_sdk.AsyncAskNewsSDK and records every search."""
    calls: list = []
    fail = False

    def __init__(self, **kwargs): self.news = self
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): return False

    async def search_news(self, **kwargs):
        FakeNews.calls.append(kwargs)
        if FakeNews.fail:
            raise RuntimeError("asknews down")
        return SimpleNamespace(as_dicts=[])


async def check_asknews_research():
    import asknews_sdk
    q = make_question(7)
    # no key (an unset GitHub secret arrives as an empty string): no research at all
    with clean_search_env(ASKNEWS_API_KEY=""):
        assert b.minibench_helper_llms()["researcher"] == "no_research"
    async def no_model(*args, **kwargs):
        raise RuntimeError("no model calls offline")

    with clean_search_env(ASKNEWS_API_KEY="k"), patch.object(asknews_sdk, "AsyncAskNewsSDK", FakeNews), \
         patch.object(b.GeneralLlm, "invoke", no_model):
        bot = b.make_bot(False, "minibench")
        assert bot._llms["researcher"] == b.LATEST_NEWS_RESEARCHER
        FakeNews.calls, FakeNews.fail = [], False
        assert await bot.run_research(q) == ""
        # the plan model can't run offline, so this is the fallback: one search, question text
        assert len(FakeNews.calls) == 1, FakeNews.calls
        assert FakeNews.calls[0]["query"] == q.question_text, FakeNews.calls
        assert FakeNews.calls[0]["strategy"] == "latest news", FakeNews.calls
        FakeNews.calls, FakeNews.fail = [], True  # a failed search skips the question
        try:
            await bot.run_research(q)
            raise AssertionError("a failed AskNews search should raise SearchFailedError")
        except b.SearchFailedError:
            pass
        assert len(FakeNews.calls) == 1
        # tournament mode is untouched: it still uses the library preset
    with clean_search_env(ASKNEWS_API_KEY="k", OPENROUTER_API_KEY="x"):
        assert b.make_bot(False)._llms["researcher"] != b.LATEST_NEWS_RESEARCHER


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


async def check_decided_forecasts_are_kept():
    """A forecast that calls the outcome "already known" must still be parsed in MiniBench mode,
    because research can find the published answer while a question is open."""
    import main
    sent = []

    async def fake_structure_output(*args, additional_instructions="", **kwargs):
        sent.append(additional_instructions)
        return SimpleNamespace(prediction_in_decimal=0.9)

    async def fake_invoke(*args, **kwargs):
        return "The outcome is already known.\n\nProbability: 90%"

    with patch.dict(os.environ, {"FORECAST_MODELS": SONNET, "CRITIC_ROUNDS": "0"}), \
         patch.object(main, "structure_output", fake_structure_output), \
         patch.object(b.CriticLlm, "invoke", fake_invoke):
        for mode in ("minibench", "tournament"):
            result = await b.make_bot(False, mode)._binary_prompt_to_forecast(make_question(1), "prompt")
            assert result.prediction_value == 0.9
    minibench, tournament = sent
    assert "still return the final forecast" in minibench and "DO NOT return" not in minibench, minibench
    # tournament mode keeps the template's rule
    assert "DO NOT return a parsed output" in tournament, tournament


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
    asyncio.run(check_asknews_research())
    asyncio.run(check_stops_at_cap())
    asyncio.run(check_decided_forecasts_are_kept())
    check_run_skips_when_cycle_spent(Path(d))
print("ALL MINIBENCH OFFLINE CHECKS PASSED")
