"""Offline checks for the MiniBench run summary used by the workflow's status.json.
No API keys, no network, no model calls."""
import json, os, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("METACULUS_TOKEN", "test")
from forecasting_tools import BinaryQuestion, MonetaryCostManager
import bot as b


class FakeClient:
    def __init__(self, n):
        self.questions = [BinaryQuestion(question_text=f"Q{i}?", id_of_post=i, id_of_question=i,
                                         page_url=f"https://www.metaculus.com/questions/{i}",
                                         already_forecasted=False) for i in range(1, n + 1)]

    def get_all_open_questions_from_tournament(self, tid):
        return list(self.questions)

    def get_question_by_post_id(self, pid):
        return self.questions[pid - 1]


FIELDS = {"questions_open", "questions_forecast", "questions_skipped", "questions_remaining",
          "cycle_spend_usd", "cycle_cap_usd"}


def run_with_summary(tmp: Path, spent_before: float, fake_forecast, n_questions=4, max_questions=None,
                     post_ids=None, crash=None):
    ledger, summary = tmp / "ledger.json", tmp / "summary.json"
    if spent_before:
        b.record_spend(ledger, 1, "MiniBench", spent_before)
    bot = b.make_bot(False, "minibench")
    client = FakeClient(n_questions)
    client.questions[0].already_forecasted = True  # open, but done in an earlier run
    args = SimpleNamespace(max_questions=max_questions, post_ids=post_ids)
    env = {"MINIBENCH_SPEND_LEDGER": str(ledger), "MINIBENCH_SUMMARY_PATH": str(summary),
           "MINIBENCH_CYCLE_CAP_USD": "10", "MAX_SPEND_USD": "3"}
    with patch.dict(os.environ, env), patch.object(b, "resolve_minibench_cycle", lambda: (1, "MiniBench")), \
         patch.object(bot, "forecast_questions", fake_forecast):
        if post_ids:
            bot.skip_previously_forecasted_questions = False  # as bot.py does for --post-ids
        if crash:
            try:
                b.run_minibench(bot, client, args)
                raise AssertionError("the run should have crashed")
            except crash:
                reports = None
        else:
            reports = b.run_minibench(bot, client, args)
    return reports, json.loads(summary.read_text(encoding="utf-8"))


async def forecast_ok_except_3(questions, return_exceptions=False):
    MonetaryCostManager.increase_current_usage_in_parent_managers(0.25)
    if questions[0].id_of_post == 3:
        return [b.SearchFailedError("asknews down")]
    return [f"report {questions[0].id_of_post}"]


def check_counts_and_spend():
    with tempfile.TemporaryDirectory() as tmp:
        reports, s = run_with_summary(Path(tmp), 2.0, forecast_ok_except_3)
    assert len(reports) == 3  # questions 2, 3, 4 (1 was already forecast)
    assert set(s) == FIELDS, s  # numbers only, nothing else
    assert s["questions_open"] == 4 and s["questions_forecast"] == 2 and s["questions_skipped"] == 1, s
    assert s["questions_remaining"] == 1, s  # question 3 still has no forecast
    assert s["cycle_spend_usd"] == 2.75 and s["cycle_cap_usd"] == 10.0, s


def check_max_questions_not_counted_as_skipped():
    # questions left out by --max-questions are not "skipped", but they are still remaining
    with tempfile.TemporaryDirectory() as tmp:
        _, s = run_with_summary(Path(tmp), 0, forecast_ok_except_3, max_questions=1)
    assert s["questions_open"] == 4 and s["questions_forecast"] == 1 and s["questions_skipped"] == 0, s
    assert s["questions_remaining"] == 2, s  # questions 3 and 4


def check_crash_keeps_finished_forecasts():
    async def crash_on_4(questions, return_exceptions=False):
        MonetaryCostManager.increase_current_usage_in_parent_managers(0.25)
        if questions[0].id_of_post == 4:
            raise RuntimeError("boom")
        return [f"report {questions[0].id_of_post}"]
    with tempfile.TemporaryDirectory() as tmp:
        _, s = run_with_summary(Path(tmp), 0, crash_on_4, n_questions=5, crash=RuntimeError)
    assert s["questions_forecast"] == 2, s  # questions 2 and 3 finished before the crash
    assert s["questions_skipped"] == 2 and s["questions_remaining"] == 2, s  # questions 4 and 5
    assert s["cycle_spend_usd"] == 0.75, s  # the crashed question's spend is still recorded


def check_post_ids_remaining_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        _, s = run_with_summary(Path(tmp), 0, forecast_ok_except_3, post_ids=[2])
    assert s["questions_forecast"] == 1 and s["questions_open"] is None and s["questions_remaining"] is None, s


def check_cycle_cap_reached():
    async def must_not_forecast(questions, return_exceptions=False):
        raise AssertionError("must not forecast")
    with tempfile.TemporaryDirectory() as tmp:
        reports, s = run_with_summary(Path(tmp), 9.8, must_not_forecast)
    assert reports == []
    assert s == {"questions_open": None, "questions_forecast": 0, "questions_skipped": None,
                 "questions_remaining": None, "cycle_spend_usd": 9.8, "cycle_cap_usd": 10.0}, s


def check_no_path_writes_nothing_and_never_raises():
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MINIBENCH_SUMMARY_PATH", None)
        b.write_run_summary(["r"], 1.0, 10.0)  # no path: no file, no error
    with tempfile.TemporaryDirectory() as tmp:
        blocker = Path(tmp) / "file"
        blocker.write_text("x")
        with patch.dict(os.environ, {"MINIBENCH_SUMMARY_PATH": str(blocker / "summary.json")}):
            b.write_run_summary(["r"], 1.0, 10.0)  # unwritable path: logs a warning, doesn't raise


if __name__ == "__main__":
    check_counts_and_spend()
    check_max_questions_not_counted_as_skipped()
    check_crash_keeps_finished_forecasts()
    check_post_ids_remaining_unknown()
    check_cycle_cap_reached()
    check_no_path_writes_nothing_and_never_raises()
    print("MiniBench summary checks passed")
