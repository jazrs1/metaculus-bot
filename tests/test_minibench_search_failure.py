"""Offline check: in MiniBench mode a failed AskNews search skips the question (no forecast
model call, nothing posted), and the run exits non-zero when every question was skipped."""
import asyncio, os, sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("METACULUS_TOKEN", "test")
from forecasting_tools import BinaryQuestion, MonetaryCostManager
import bot as b

SEARCH_KEYS = ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "ASKNEWS_API_KEY", "EXA_API_KEY", "PERPLEXITY_API_KEY")


class FailingNews:
    """Stands in for asknews_sdk.AsyncAskNewsSDK; every search fails like a bad key."""
    calls = 0

    def __init__(self, **kwargs): self.news = self
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): return False

    async def search_news(self, **kwargs):
        FailingNews.calls += 1
        raise RuntimeError("401000 - Unauthorized")


class FakeClient:
    def __init__(self, n):
        self.questions = [
            BinaryQuestion(question_text=f"Q{i}?", id_of_post=i, id_of_question=i,
                           page_url=f"https://www.metaculus.com/questions/{i}", already_forecasted=False)
            for i in range(1, n + 1)
        ]
    def get_all_open_questions_from_tournament(self, tid): return list(self.questions)


async def model_call_forbidden(*args, **kwargs):
    raise AssertionError("no forecast model call may happen after a failed search")


async def check_failed_search_skips_question():
    import asknews_sdk
    env = {k: v for k, v in os.environ.items() if k not in SEARCH_KEYS}
    env["ASKNEWS_API_KEY"] = "k"
    with patch.dict(os.environ, env, clear=True), \
         patch.object(asknews_sdk, "AsyncAskNewsSDK", FailingNews), \
         patch.object(b.GeneralLlm, "invoke", model_call_forbidden):
        bot = b.make_bot(False, "minibench")
        FailingNews.calls = 0
        with MonetaryCostManager(5.0) as cm:
            reports = await b.forecast_minibench(bot, FakeClient(2), 1, cm, 0.5, None, None)
    assert FailingNews.calls == 2, FailingNews.calls  # one search per question, no retry
    assert len(reports) == 2 and all(b.is_search_failure(r) for r in reports), reports
    assert b.minibench_exit_code(reports) == 1  # every question skipped -> non-zero exit
    assert b.minibench_exit_code([reports[0], "a real report"]) == 0  # some forecast -> success
    assert b.minibench_exit_code([]) == 0  # nothing to forecast is not a failure


class RateLimitedNews:
    """Stands in for AsyncAskNewsSDK; the first `limited` searches get an HTTP 429."""
    calls = 0
    limited = 0

    def __init__(self, **kwargs): self.news = self
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): return False

    async def search_news(self, **kwargs):
        from types import SimpleNamespace
        from asknews_sdk.errors import RateLimitExceededError
        RateLimitedNews.calls += 1
        if RateLimitedNews.calls <= RateLimitedNews.limited:
            raise RateLimitExceededError(response=None)
        return SimpleNamespace(as_dicts=[])


async def check_rate_limit_retries():
    import asknews_sdk
    q = FakeClient(1).questions[0]
    env = {k: v for k, v in os.environ.items() if k not in SEARCH_KEYS}
    env["ASKNEWS_API_KEY"] = "k"
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    with patch.dict(os.environ, env, clear=True), \
         patch.object(asknews_sdk, "AsyncAskNewsSDK", RateLimitedNews), \
         patch.object(b.GeneralLlm, "invoke", model_call_forbidden), \
         patch.object(b.asyncio, "sleep", fake_sleep):
        bot = b.make_bot(False, "minibench")
        # one 429, then success: research comes back, one 10 s wait
        RateLimitedNews.calls, RateLimitedNews.limited = 0, 1
        assert await bot.run_research(q) == ""
        assert RateLimitedNews.calls == 2 and waits == [10], (RateLimitedNews.calls, waits)
        # three 429s: two retries, then the question is skipped
        RateLimitedNews.calls, RateLimitedNews.limited, waits[:] = 0, 3, []
        try:
            await bot.run_research(q)
            raise AssertionError("three 429s should skip the question")
        except b.SearchFailedError:
            pass
        assert RateLimitedNews.calls == 3 and waits == [10, 10], (RateLimitedNews.calls, waits)


asyncio.run(check_failed_search_skips_question())
asyncio.run(check_rate_limit_retries())
print("MINIBENCH SEARCH-FAILURE CHECKS PASSED")
