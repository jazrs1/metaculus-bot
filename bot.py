"""
Ensemble + critic forecasting bot for the Metaculus FutureEval tournaments.

Built on the Metaculus template (main.py). What this file adds:

1. Model ensemble: each of the N forecasts per question comes from a different
   model (round-robin over FORECAST_MODELS), and the library takes the median.
2. Critic pass: every draft forecast is reviewed by a *different* model that
   hunts for misread resolution criteria, ignored base rates and overconfidence,
   then the original model writes a revised final answer.
3. Probability clamp: binary forecasts are kept inside [PROB_FLOOR, 1-PROB_FLOOR]
   so one confident miss cannot wipe out many good forecasts. When the clamp
   changes a forecast, the posted reasoning says so.
4. Percentile repair: numeric and date percentiles are made strictly increasing,
   kept inside the question's range, and (dates) never earlier than now.
5. No research, no summary: when research is empty the summarizer is not called
   and the posted comment has no "Research Summary" section.

No human is in the loop at any point (tournament rule).

Settings (environment variables, all optional):
    FORECAST_MODELS           comma-separated litellm model names
    CRITIC_ROUNDS             0 turns the critic off, default 1
    PREDICTIONS_PER_QUESTION  default 3
    PROB_FLOOR                default 0.03
    HELPER_MODEL              parser/summarizer model when only ANTHROPIC_API_KEY is set
    MAX_SPEND_USD             stop making model calls once a run has spent this much (0 = no cap)

MiniBench mode (--mode minibench) ignores FORECAST_MODELS and HELPER_MODEL: it always
forecasts with MINIBENCH_FORECAST_MODEL and uses MINIBENCH_HELPER_MODEL for parsing,
summarizing and search filtering. It also keeps a spend cap per two-week MiniBench cycle:
    MINIBENCH_CYCLE_CAP_USD   total model spend allowed per MiniBench cycle, default 12
    MINIBENCH_RESERVE_USD     stop starting new questions once less than this is left, default 0.5
    MINIBENCH_SPEND_LEDGER    JSON file that carries the cycle's spend between runs
    MINIBENCH_EXTRA_RESEARCH  "false" goes back to one news search with the raw question text;
                              otherwise see minibench_research.py, default "true"
"""

import argparse
import asyncio
import contextvars
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import dotenv
import requests

dotenv.load_dotenv()

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    DateQuestion,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MonetaryCostManager,
    NumericDistribution,
    NumericQuestion,
    ReasonedPrediction,
    clean_indents,
)
from forecasting_tools.data_models.numeric_report import Percentile  # noqa: E402

from bot_helpers import (  # noqa: E402
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
)
import main  # noqa: E402
import minibench_research  # noqa: E402
from main import FallTemplateBot2026  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_MODELS = (
    "openrouter/anthropic/claude-opus-5.5,"
    "openrouter/openai/gpt-6.2-sol,"
    "openrouter/google/gemini-4-neon"
)
MINIBENCH_FORECAST_MODEL = "anthropic/claude-sonnet-5-5"
MINIBENCH_HELPER_MODEL = "anthropic/claude-haiku-5-5"
MINIBENCH_PREDICTIONS = 3  # forecasts per question in MiniBench mode
MINIBENCH_CRITIC_ROUNDS = 0
# AskNews "latest news" searches only (1 call each, at most two per question). The
# library's "asknews/news-summaries" preset also runs a "news knowledge" archive search
# (5 calls), so MiniBench mode uses this instead.
LATEST_NEWS_RESEARCHER = "asknews/latest-news"
ARTICLES_PER_SEARCH = (6, 4)  # first search, second search
RATE_LIMIT_WAIT_SECONDS = 10  # wait after an AskNews HTTP 429 before retrying
RATE_LIMIT_RETRIES = 2  # retries after the first 429; then the question is skipped


class SearchFailedError(RuntimeError):
    """MiniBench: the AskNews search failed, so the question is skipped."""


def is_search_failure(item) -> bool:
    """True if a report is an exception caused by SearchFailedError. The library wraps
    question errors in ExceptionGroup / RuntimeError, so look through groups and causes."""
    pending = [item]
    while pending:
        error = pending.pop()
        if isinstance(error, SearchFailedError):
            return True
        if isinstance(error, BaseException):
            pending.extend(getattr(error, "exceptions", ()))
            if error.__cause__ is not None:
                pending.append(error.__cause__)
    return False

DEFAULT_LEDGER_PATH = ".minibench_spend/ledger.json"
METACULUS_API = "https://www.metaculus.com/api"
# Every forecasting prompt in the template opens with this phrase. The critic
# only runs on those prompts, never on research or parsing calls.
FORECAST_PROMPT_MARKER = "professional forecaster"


def _env(name: str, default: str) -> str:
    """Unset GitHub variables arrive as empty strings, so treat "" as missing."""
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def clamp_probability(p: float, floor: float) -> float:
    return max(floor, min(1 - floor, p))


def _percent(p: float) -> str:
    return f"{p * 100:g}%"


def clamp_note(submitted: float, floor: float) -> str:
    return (
        f"Submitted as {_percent(submitted)}: this bot never forecasts below "
        f"{_percent(floor)} or above {_percent(1 - floor)}."
    )


NO_RESEARCH_TEXT = "No research provider was configured for this run, so this forecast used no outside research."

# Metaculus caps how much probability one CDF bin may hold (0.2 on a 200-bin
# question, proportionally more on discrete ones). Tied percentiles are spread
# far enough apart to use at most this share of that cap.
_MAX_MASS_SHARE = 0.75
# Height of the "nothing before now" anchor added to date forecasts.
_NOW_ANCHOR_HEIGHT = 0.001


def _spread_ties(
    values: list[float], steps: list[float], floor: float, ceiling: float
) -> list[float]:
    """Separate tied values by at least steps[i], moving everything as little as possible
    (least squares), so a tied group ends up centered on its own value instead of drifting
    to one side. Neighbors move only if the group needs their room. values must be sorted."""
    # Smallest allowed gaps: the step for ties, and never more than the gap a pair already has.
    offsets = [0.0]
    for i in range(1, len(values)):
        gap = values[i] - values[i - 1]
        offsets.append(offsets[-1] + (min(steps[i - 1], gap) if gap > 0 else steps[i - 1]))
    if floor + offsets[-1] > ceiling:  # range too narrow for those steps: space evenly
        gap = (ceiling - floor) / max(len(values) - 1, 1)
        return [floor + gap * i for i in range(len(values))]

    # With the gaps subtracted this is isotonic regression: merge neighbors that are out of
    # order and give each merged group its average.
    tolerance = 1e-9 * (ceiling - floor)
    groups: list[tuple[float, int]] = []  # (average, size)
    for value, offset in zip(values, offsets):
        average, size = value - offset, 1
        while groups and groups[-1][0] > average + tolerance:
            previous, count = groups.pop()
            average = (previous * count + average * size) / (count + size)
            size += count
        groups.append((average, size))

    spread: list[float] = []
    for average, size in groups:
        kept = min(max(average, floor), ceiling - offsets[-1])
        for _ in range(size):
            i = len(spread)
            untouched = size == 1 and abs(kept - average) <= tolerance
            spread.append(values[i] if untouched else kept + offsets[i])
    return spread


def repair_percentiles(
    percentiles: list[Percentile],
    question: NumericQuestion | DateQuestion,
    now: datetime | None = None,
) -> tuple[list[Percentile], list[str]]:
    """Make declared percentiles safe to submit. Returns (percentiles, notes).

    - values end up strictly increasing and inside the question's range
    - date questions: no value earlier than the current time, and a tiny anchor
      at "now" so the curve puts (almost) nothing in the past
    - ties, and only ties, are spread around their value by a step sized to the
      question's range

    An OPEN bound is the exception to spreading. Several percentiles sitting at
    or past an open bound mean "the answer is beyond the range", so they are
    merged into one point at the bound. Spreading them back into the range
    would move that probability to just inside the bound and change the forecast.
    """
    is_date = isinstance(question, DateQuestion)
    lower = question.lower_bound.timestamp() if is_date else float(question.lower_bound)
    upper = question.upper_bound.timestamp() if is_date else float(question.upper_bound)
    span = upper - lower
    bins = max((question.cdf_size or 201) - 1, 1)
    bin_width = span / bins
    notes: list[str] = []

    by_height = {round(p.percentile, 6): float(p.value) for p in percentiles}
    heights = sorted(by_height)
    original = [by_height[h] for h in heights]
    values = sorted(original)
    if values != original:
        notes.append("values were out of order and were sorted")

    # The library moves anything within this distance of a CLOSED bound onto one
    # shared value, which would create new ties, so stay just clear of it.
    buffer = 1 if span > 100 else 0.01 * span
    floor = lower if question.open_lower_bound else lower + 1.5 * buffer
    ceiling = upper if question.open_upper_bound else upper - 1.5 * buffer

    now_ts = (now or datetime.now(timezone.utc)).timestamp()
    floor_is_now = is_date and floor < now_ts < ceiling - bin_width
    if floor_is_now:
        floor = now_ts

    # Open upper bound: keep the first percentile that reaches it, drop the rest.
    if question.open_upper_bound:
        for i, value in enumerate(values):
            if value >= upper:
                if i + 1 < len(values) or value > upper:
                    notes.append(
                        f"percentiles from {_percent(heights[i])} up sit at or past the "
                        "question's upper limit, so they were merged into one point there "
                        f"({_percent(1 - heights[i])} stays beyond the range)"
                    )
                values, heights = values[: i + 1], heights[: i + 1]
                values[i] = upper
                break
    # Open lower bound (and not a date floored at "now"): same idea, mirrored.
    if question.open_lower_bound and not floor_is_now:
        for i in range(len(values) - 1, -1, -1):
            if values[i] <= lower:
                if i > 0 or values[i] < lower:
                    notes.append(
                        f"percentiles up to {_percent(heights[i])} sit at or past the "
                        "question's lower limit, so they were merged into one point there"
                    )
                values, heights = values[i:], heights[i:]
                values[0] = lower
                break

    before_clamp = list(values)
    values = [min(max(v, floor), ceiling) for v in values]
    if values != before_clamp:
        notes.append(
            "values before the current time were moved to now"
            if floor_is_now and any(v < floor for v in before_clamp)
            else "values outside the question's range were moved inside it"
        )

    if floor_is_now and heights[0] > _NOW_ANCHOR_HEIGHT:
        heights.insert(0, min(_NOW_ANCHOR_HEIGHT, heights[0] / 2))
        values.insert(0, floor)
    if len(values) < 2:  # the library needs two points to draw a curve
        heights.insert(0, heights[0] / 2)
        values.insert(0, max(floor, values[0] - bin_width))

    # Spread ties, and only ties: values that already increase are left alone.
    # The step is the share of one CDF bin that the tied probability needs to
    # stay under Metaculus's per-bin limit (a fraction of a bin on discrete
    # questions, about one bin on continuous ones).
    mass_per_bin = _MAX_MASS_SHARE * 0.2 * 200 / bins
    steps = [
        bin_width * max(0.05, (heights[i] - heights[i - 1]) / mass_per_bin)
        for i in range(1, len(values))
    ]
    before_spread = list(values)
    if any(values[i] <= values[i - 1] for i in range(1, len(values))):
        values = _spread_ties(values, steps, floor, ceiling)
    if values != before_spread:
        notes.append("tied values were spread a small step apart")

    return [Percentile(percentile=h, value=v) for h, v in zip(heights, values)], notes


# Notes from repair_percentiles for the forecast being made in the current task,
# so they can be added to that forecast's posted reasoning.
_repair_notes: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "repair_notes", default=None
)


class _RepairedDistribution(NumericDistribution):
    """main.py builds every numeric/date forecast through
    NumericDistribution.from_question. Pointing main's name at this class runs
    repair_percentiles first, without editing the template."""

    @classmethod
    def from_question(cls, percentiles, question, standardize_cdf=None):
        fixed, notes = repair_percentiles(percentiles, question)
        collected = _repair_notes.get()
        if collected is not None:
            collected.extend(notes)
        return NumericDistribution.from_question(fixed, question, standardize_cdf)


main.NumericDistribution = _RepairedDistribution


class CriticLlm(GeneralLlm):
    """A forecasting model whose drafts are challenged by a second model."""

    def __init__(self, model: str, **kwargs) -> None:
        super().__init__(model=model, **kwargs)
        self.critic: GeneralLlm | None = None
        self.critic_rounds: int = 0

    async def invoke(self, prompt, system_prompt=None) -> str:
        answer = await super().invoke(prompt, system_prompt)
        if (
            self.critic is None
            or self.critic_rounds < 1
            or not isinstance(prompt, str)
            or FORECAST_PROMPT_MARKER not in prompt
        ):
            return answer

        for round_number in range(self.critic_rounds):
            try:
                critique = await self.critic.invoke(
                    clean_indents(
                        f"""
                        You are reviewing another forecaster's work. Find what is wrong with it.

                        ===== THE TASK THEY WERE GIVEN =====
                        {prompt}

                        ===== THEIR ANSWER =====
                        {answer}

                        ===== YOUR JOB =====
                        Check, in this order:
                        1. Resolution criteria: did they answer the exact question as written,
                           including dates, thresholds, sources and fine print?
                        2. Base rates: how often do events like this happen, and did they anchor on that?
                        3. Status quo and time left: is the forecast consistent with how little
                           usually changes in the time remaining?
                        4. Evidence: is anything in the research stale, misread or given too much weight?
                        5. Confidence: is the forecast more extreme than the evidence supports?
                           For numeric answers, are the tails wide enough?

                        List only real problems, most important first, and say which direction
                        each one should move the forecast. If the answer is sound, say so briefly.
                        Do not give your own final answer.
                        """
                    )
                )
                answer = await super().invoke(
                    clean_indents(
                        f"""
                        {prompt}

                        ===== YOUR FIRST DRAFT =====
                        {answer}

                        ===== A REVIEWER'S CRITIQUE =====
                        {critique}

                        Reconsider. Accept the points that are right and ignore the ones that are wrong.
                        Write your final rationale, then end with your final answer in exactly the
                        format the original instructions asked for.
                        """
                    ),
                    system_prompt,
                )
            except Exception as error:  # a failed critique must never lose the draft
                logger.warning(
                    f"Critic round {round_number + 1} failed for {self.model}, keeping previous answer: {error}"
                )
                break
        return answer


def build_ensemble(model_names: list[str], critic_rounds: int) -> list[CriticLlm]:
    ensemble = [
        CriticLlm(model=name, temperature=0.3, timeout=240, allowed_tries=2)
        for name in model_names
    ]
    for index, llm in enumerate(ensemble):
        llm.critic_rounds = critic_rounds
        # The critic is the next model in the list, so a model never grades itself
        # (unless only one model is configured).
        critic_name = model_names[(index + 1) % len(model_names)]
        llm.critic = GeneralLlm(
            model=critic_name, temperature=0.3, timeout=240, allowed_tries=2
        )
    return ensemble


class EnsembleCriticBot(FallTemplateBot2026):
    def __init__(
        self,
        *args,
        ensemble: list[CriticLlm],
        probability_floor: float = 0.03,
        accept_decided_forecasts: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._accept_decided_forecasts = accept_decided_forecasts
        self._ensemble = ensemble
        self._next_model = 0
        self._probability_floor = probability_floor

    def get_llm(self, purpose="default", guarantee_type=None):
        if purpose == "default" and guarantee_type in (None, "llm") and self._ensemble:
            llm = self._ensemble[self._next_model % len(self._ensemble)]
            self._next_model += 1
            return llm
        return super().get_llm(purpose, guarantee_type)

    def _create_resolved_question_parsing_message(self) -> str:
        """The template tells the parser to drop a forecast whose text treats the question as
        decided. MiniBench research can find the published answer while a question is still
        open, and then that rule would throw away the best forecasts."""
        if not self._accept_decided_forecasts:
            return super()._create_resolved_question_parsing_message()
        return (
            "- The text may say that the outcome is already known, published or decided. That is fine: "
            "still return the final forecast exactly as the text gives it. Only if the text gives no "
            "final forecast, indicate that the answer is not explicitly given in the text, and do not "
            "make one up from the known outcome.\n"
        )

    async def _binary_prompt_to_forecast(
        self, question: BinaryQuestion, prompt: str
    ) -> ReasonedPrediction[float]:
        prediction = await super()._binary_prompt_to_forecast(question, prompt)
        clamped = clamp_probability(prediction.prediction_value, self._probability_floor)
        if clamped != prediction.prediction_value:
            # Without this line the comment would show two different final numbers.
            prediction.reasoning = (
                f"{prediction.reasoning.rstrip()}\n\n"
                f"{clamp_note(clamped, self._probability_floor)}"
            )
        prediction.prediction_value = clamped
        return prediction

    async def _with_repair_note(self, forecast_coroutine) -> ReasonedPrediction:
        notes: list[str] = []
        _repair_notes.set(notes)
        try:
            prediction = await forecast_coroutine
        finally:
            _repair_notes.set(None)
        if notes:
            prediction.reasoning = (
                f"{prediction.reasoning.rstrip()}\n\n"
                f"Submitted percentiles differ from the ones above: {'; '.join(notes)}."
            )
        return prediction

    async def _numeric_prompt_to_forecast(self, question, prompt):
        return await self._with_repair_note(
            super()._numeric_prompt_to_forecast(question, prompt)
        )

    async def _date_prompt_to_forecast(self, question, prompt):
        return await self._with_repair_note(
            super()._date_prompt_to_forecast(question, prompt)
        )

    async def run_research(self, question: MetaculusQuestion) -> str:
        if self._llms.get("researcher") != LATEST_NEWS_RESEARCHER:
            return await super().run_research(question)
        async with self._concurrency_limiter:
            extra = _env("MINIBENCH_EXTRA_RESEARCH", "true").lower() != "false"
            if extra:
                plan = await minibench_research.plan_research(question, self.get_llm("parser", "llm"))
                queries = plan.queries
                logger.info(f"Research plan for {question.page_url}: {plan}")
            else:
                queries = [question.question_text]
            try:
                research = await search_latest_news(queries)
            except Exception as error:
                # A key is configured, so a failed search (bad key, rate limit, no credits,
                # network) skips the question instead of forecasting blind. Raising here
                # stops the question before any forecast model call or post.
                message = (
                    f"AskNews latest-news search failed, skipping {question.page_url}: "
                    f"{error.__class__.__name__}: {error}"
                )
                logger.error(message)
                raise SearchFailedError(message) from error
            if extra:
                found = await minibench_research.extra_research(question, plan)
                research = "\n\n".join(part for part in (found, research) if part)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    async def summarize_research(self, question: MetaculusQuestion, research: str) -> str:
        if not research or not research.strip():
            return ""  # nothing to summarize: no model call, no section in the comment
        return await super().summarize_research(question, research)

    @classmethod
    def _format_and_expand_research_summary(
        cls, report_number, report_type, predicted_research
    ) -> str:
        text = super()._format_and_expand_research_summary(
            report_number, report_type, predicted_research
        )
        summary = predicted_research.summary_report
        if summary and summary.strip():
            return text
        return text.split("### Research Summary")[0].rstrip() + "\n"

    @classmethod
    def _format_main_research(cls, report_number, predicted_research) -> str:
        research = predicted_research.research_report
        if not research or not research.strip():
            return f"## Report {report_number} Research\n{NO_RESEARCH_TEXT}"
        text = super()._format_main_research(report_number, predicted_research)
        return minibench_research.hide_page_text(text)


async def search_latest_news(queries: list[str]) -> str:
    """AskNews searches with the "latest news" strategy (1 call each), never "news knowledge"
    or any other archive search (5 calls). On an HTTP 429 (rate or concurrency limit) it
    waits RATE_LIMIT_WAIT_SECONDS and retries, at most RATE_LIMIT_RETRIES times per search.
    If the first search still fails it raises, so the question is skipped. A failed second
    search is only logged: the first one already found what it could."""
    from asknews_sdk import AsyncAskNewsSDK
    from asknews_sdk.errors import ConcurrencyLimitExceededError, RateLimitExceededError
    from forecasting_tools import AskNewsSearcher

    searcher = AskNewsSearcher()  # reads the credentials, raises if none are set
    articles: dict = {}  # by address, so an article found twice is listed once
    async with AsyncAskNewsSDK(
        client_id=searcher.client_id,
        client_secret=searcher.client_secret,
        api_key=searcher.api_key,
        scopes={"news"},
    ) as ask:

        async def search(query: str, n_articles: int) -> list:
            for attempt in range(RATE_LIMIT_RETRIES + 1):
                try:
                    response = await ask.news.search_news(
                        query=query,
                        n_articles=n_articles,
                        return_type="both",
                        strategy="latest news",
                    )
                    return response.as_dicts or []
                except (RateLimitExceededError, ConcurrencyLimitExceededError) as error:
                    if attempt == RATE_LIMIT_RETRIES:
                        raise
                    logger.warning(
                        f"AskNews rate limit ({error}); retry {attempt + 1} of {RATE_LIMIT_RETRIES} "
                        f"in {RATE_LIMIT_WAIT_SECONDS}s"
                    )
                    await asyncio.sleep(RATE_LIMIT_WAIT_SECONDS)
            return []

        for index, (query, n_articles) in enumerate(zip(queries, ARTICLES_PER_SEARCH)):
            try:
                for article in await search(query, n_articles):
                    articles.setdefault(str(article.article_url), article)
            except Exception as error:
                if index == 0:
                    raise
                logger.warning(f"Second AskNews search failed, using the first only: {error}")
    if not articles:
        return ""
    return "Here are the latest relevant news articles:\n\n" + searcher._format_articles(
        list(articles.values())
    )


def helper_llms() -> dict:
    """Parser/summarizer/researcher for an Anthropic-only setup.

    The library picks these from whichever keys exist. With only ANTHROPIC_API_KEY
    its picks are a retired Claude model (parser, summarizer) and the Metaculus
    proxy that no longer exists (researcher), so set working ones here.
    With an OpenRouter or OpenAI key the library defaults work and are left alone.
    """
    if (
        os.getenv("OPENROUTER_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or not os.getenv("ANTHROPIC_API_KEY")
    ):
        return {}
    helper_name = _env("HELPER_MODEL", "anthropic/claude-haiku-5-5")
    llms: dict = {
        "parser": GeneralLlm(model=helper_name, timeout=120, allowed_tries=2),
        "summarizer": GeneralLlm(model=helper_name, timeout=120, allowed_tries=2),
    }
    has_search = (
        (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
        or os.getenv("ASKNEWS_API_KEY")
        or os.getenv("PERPLEXITY_API_KEY")
        or os.getenv("EXA_API_KEY")
    )
    if not has_search:
        logger.warning(
            "No search provider key set: forecasting WITHOUT research. "
            "Add ASKNEWS_CLIENT_ID and ASKNEWS_SECRET before real tournament runs."
        )
        llms["researcher"] = "no_research"
    return llms


def minibench_helper_llms() -> dict:
    """Parser, summarizer and researcher for MiniBench mode, pinned to Haiku.

    Unlike helper_llms(), this never falls back to the library's key-based picks
    (gpt-4o-mini, older Claude models, gpt-4o-search-preview)."""
    helper = GeneralLlm(model=MINIBENCH_HELPER_MODEL, temperature=0.3, timeout=120, allowed_tries=2)
    if (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET")) or os.getenv("ASKNEWS_API_KEY"):
        researcher: str | GeneralLlm = LATEST_NEWS_RESEARCHER
    elif os.getenv("EXA_API_KEY"):
        researcher = f"smart-searcher/{MINIBENCH_HELPER_MODEL}"  # Haiku filters the search results
    elif os.getenv("PERPLEXITY_API_KEY"):
        researcher = GeneralLlm(model="perplexity/sonar-pro", temperature=0.1)
    else:
        logger.warning("No search provider key set: MiniBench forecasts will use no outside research.")
        researcher = "no_research"
    return {"parser": helper, "summarizer": helper, "researcher": researcher}


def assert_no_fable(bot: "EnsembleCriticBot") -> None:
    """MiniBench mode must never call a Claude Fable model."""
    names = [llm.model for llm in bot._ensemble]
    names += [llm.critic.model for llm in bot._ensemble if llm.critic is not None]
    names += [GeneralLlm.to_model_name(value) for value in bot._llms.values() if value]
    bad = [name for name in names if "fable" in str(name).lower()]
    if bad:
        raise SystemExit(f"Refusing to run MiniBench mode with a Fable model: {bad}")


def make_bot(publish: bool, mode: str = "tournament") -> EnsembleCriticBot:
    if mode == "minibench":
        model_names = [MINIBENCH_FORECAST_MODEL]
        extra_llms = minibench_helper_llms()
    else:
        model_names = [
            name.strip()
            for name in _env("FORECAST_MODELS", DEFAULT_MODELS).split(",")
            if name.strip()
        ]
        extra_llms = helper_llms()
    if mode == "minibench":
        # Fixed for MiniBench, whatever the CRITIC_ROUNDS / PREDICTIONS_PER_QUESTION variables say.
        critic_rounds = MINIBENCH_CRITIC_ROUNDS
        predictions = MINIBENCH_PREDICTIONS
    else:
        critic_rounds = int(_env("CRITIC_ROUNDS", "1"))
        predictions = int(_env("PREDICTIONS_PER_QUESTION", "3"))
    floor = float(_env("PROB_FLOOR", "0.03"))
    print(
        f"Models: {model_names} | critic rounds: {critic_rounds} | "
        f"forecasts per question: {predictions} | probability floor: {floor}"
    )
    return EnsembleCriticBot(
        ensemble=build_ensemble(model_names, critic_rounds),
        probability_floor=floor,
        research_reports_per_question=1,
        predictions_per_research_report=predictions,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        accept_decided_forecasts=mode == "minibench",
        llms={"default": model_names[0], **extra_llms},
    )


################################ MINIBENCH CYCLE SPEND CAP ################################


def resolve_minibench_cycle() -> tuple[int, str]:
    """The "minibench" slug always points at the current two-week cycle; each cycle
    is its own tournament with its own id, which keys the spend ledger."""
    response = requests.get(
        f"{METACULUS_API}/projects/tournaments/minibench/",
        headers={"Authorization": f"Token {os.getenv('METACULUS_TOKEN', '')}"},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    return int(data["id"]), str(data.get("name") or "MiniBench")


def load_ledger(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def record_spend(path: Path, cycle_id: int, cycle_name: str, amount: float) -> float:
    """Add amount to the cycle's total and return the new total."""
    ledger = load_ledger(path)
    entry = ledger.setdefault(str(cycle_id), {"name": cycle_name, "spent_usd": 0.0})
    entry["spent_usd"] = round(entry["spent_usd"] + amount, 6)
    entry["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return entry["spent_usd"]


def is_cost_limit_error(item) -> bool:
    return isinstance(item, BaseException) and "exceeding the hard limit" in str(item)


# Question counts from the latest MiniBench run, kept only for the run summary below.
_run_counts: dict = {}


def write_run_summary(reports: list, cycle_spend: float, cap: float) -> None:
    """Write a few numbers about this run to MINIBENCH_SUMMARY_PATH (if set) for the
    workflow's status.json. Never raises: a failure here must not affect the run."""
    path = os.getenv("MINIBENCH_SUMMARY_PATH")
    if not path:
        return
    try:
        forecast = sum(1 for report in reports if not isinstance(report, BaseException))
        selected = _run_counts.get("selected")
        summary = {
            "questions_open": _run_counts.get("open"),
            "questions_forecast": forecast,
            "questions_skipped": max(selected - forecast, 0) if selected is not None else None,
            "cycle_spend_usd": round(float(cycle_spend), 4),
            "cycle_cap_usd": float(cap),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(summary), encoding="utf-8")
    except Exception as error:  # noqa: BLE001
        logger.warning(f"Could not write the MiniBench run summary: {error}")


async def forecast_minibench(
    bot: EnsembleCriticBot,
    client: MetaculusClient,
    tournament_id: int,
    cost_manager: MonetaryCostManager,
    reserve: float,
    max_questions: int | None,
    post_ids: list[int] | None,
) -> list:
    """Forecast one question at a time, stopping before the budget runs out."""
    _run_counts.clear()
    if post_ids:
        questions = [client.get_question_by_post_id(pid) for pid in post_ids]
    else:
        questions = client.get_all_open_questions_from_tournament(tournament_id)
        _run_counts["open"] = len(questions)
        if bot.skip_previously_forecasted_questions:
            questions = [q for q in questions if not q.already_forecasted]
    if max_questions is not None:
        questions = questions[:max_questions]
    _run_counts["selected"] = len(questions)
    print(f"MiniBench questions to forecast this run: {len(questions)}")

    reports: list = []
    for index, question in enumerate(questions):
        if cost_manager.amount_left < reserve:
            message = (
                f"MiniBench spend cap reached: ${cost_manager.amount_left:.4f} left, below the "
                f"${reserve:.2f} reserve. Stopped forecasting; {len(questions) - index} question(s) skipped."
            )
            logger.warning(message)
            print(message)
            break
        before = cost_manager.current_usage
        results = await bot.forecast_questions([question], return_exceptions=True)
        if not results:  # skipped as already forecasted
            continue
        report = results[0]
        reports.append(report)
        print(f"Question cost: ${cost_manager.current_usage - before:.4f} | {question.page_url}")
        if is_search_failure(report):
            logger.error(f"Skipped {question.page_url}: the AskNews search failed, so no forecast was made.")
        if is_cost_limit_error(report):
            message = "MiniBench spend cap reached during a question. Stopped forecasting."
            logger.warning(message)
            print(message)
            break
    return reports


def non_minibench_tournament_ids(mode: str, client: MetaculusClient) -> list:
    """Tournaments for tournament / test_questions mode. MiniBench is never included:
    it runs only in MiniBench mode (its own workflow), which pins 3 Sonnet forecasts, no
    critic, Haiku helpers and the per-cycle spend cap. Tournament mode reads the
    FORECAST_MODELS / CRITIC_ROUNDS / PREDICTIONS_PER_QUESTION variables and has no cycle cap."""
    if mode == "test_questions":
        return ["bot-testing-area"]
    return [client.CURRENT_AI_COMPETITION_ID]


def minibench_exit_code(reports: list) -> int:
    """1 if questions were attempted and every one was skipped by a failed search, else 0."""
    if reports and all(is_search_failure(report) for report in reports):
        return 1
    return 0


def run_minibench(bot: EnsembleCriticBot, client: MetaculusClient, args) -> list:
    cycle_id, cycle_name = resolve_minibench_cycle()
    cap = float(_env("MINIBENCH_CYCLE_CAP_USD", "12"))
    reserve = float(_env("MINIBENCH_RESERVE_USD", "0.5"))
    ledger_path = Path(_env("MINIBENCH_SPEND_LEDGER", DEFAULT_LEDGER_PATH))
    spent = load_ledger(ledger_path).get(str(cycle_id), {}).get("spent_usd", 0.0)
    remaining = cap - spent
    print(
        f"MiniBench cycle: {cycle_name} (tournament {cycle_id}) | spent so far ${spent:.4f} "
        f"of ${cap:.2f} | left ${max(remaining, 0):.4f}"
    )
    if remaining < reserve:
        message = (
            f"MiniBench spend cap reached for {cycle_name}: ${spent:.4f} of ${cap:.2f} spent. "
            "Not forecasting until the next cycle."
        )
        logger.warning(message)
        print(message)
        _run_counts.clear()
        write_run_summary([], spent, cap)
        return []

    max_spend = float(_env("MAX_SPEND_USD", "0"))
    run_cap = min(remaining, max_spend) if max_spend > 0 else remaining
    reports: list = []
    with MonetaryCostManager(run_cap) as cost_manager:
        try:
            reports = asyncio.run(
                forecast_minibench(
                    bot, client, cycle_id, cost_manager, reserve, args.max_questions, args.post_ids
                )
            )
        finally:
            # Record the spend even if the run crashed: the money is gone either way.
            used = cost_manager.current_usage
            total = record_spend(ledger_path, cycle_id, cycle_name, used) if used > 0 else spent
            print(f"Model spend this run: ${used:.4f} | cycle total ${total:.4f} of ${cap:.2f}")
            write_run_summary(reports, total, cap)
    if reports and cost_manager.current_usage == 0:
        logger.warning(
            "Forecasts were made but the tracked cost is $0: cost tracking is not working, "
            "so the spend cap cannot protect this run."
        )
    return reports


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Run the ensemble + critic bot")
    parser.add_argument(
        "--mode",
        choices=["tournament", "minibench", "test_questions"],
        default="tournament",
        help="tournament = seasonal tournament only (default); "
        "minibench = MiniBench only; test_questions = bot testing area",
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="Forecast without posting anything to Metaculus",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="MiniBench mode only: forecast at most this many questions this run",
    )
    parser.add_argument(
        "--post-ids",
        type=lambda s: [int(x) for x in s.split(",") if x.strip()],
        default=None,
        help="MiniBench mode only: forecast these post IDs instead of the open questions "
        "(for dry runs; combine with --no-publish)",
    )
    parser.add_argument(
        "--save-reports",
        default=None,
        help="MiniBench mode only: folder to save each forecast report (with its comment) as JSON",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "minibench", "test_questions"] = args.mode

    check_environment(strict=True)
    publish = not args.no_publish
    print_startup_banner(run_mode, will_publish=publish)
    bot = make_bot(publish, run_mode)
    client = MetaculusClient()

    if run_mode == "minibench":
        assert_no_fable(bot)
        if args.post_ids:
            bot.skip_previously_forecasted_questions = False
        if args.save_reports:
            bot.folder_to_save_reports_to = args.save_reports
        reports = run_minibench(bot, client, args)
        bot.log_report_summary(reports)
        print_run_summary_banner(reports, will_publish=publish, tournament_url=None)
        exit_code = minibench_exit_code(reports)
        if exit_code:
            logger.error(f"All {len(reports)} MiniBench question(s) were skipped: every AskNews search failed.")
        raise SystemExit(exit_code)

    reports: list = []
    if run_mode == "test_questions":
        bot.skip_previously_forecasted_questions = False
    tournament_ids = non_minibench_tournament_ids(run_mode, client)

    # Once the cap is passed every further model call raises, so the remaining
    # questions fail fast instead of spending more. Calls already in flight finish.
    max_spend = float(_env("MAX_SPEND_USD", "0"))
    with MonetaryCostManager(max_spend if max_spend > 0 else 1e9) as cost_manager:
        for tournament_id in tournament_ids:
            reports += asyncio.run(
                bot.forecast_on_tournament(tournament_id, return_exceptions=True)
            )
        cap = f"${max_spend:.2f}" if max_spend > 0 else "none"
        print(f"Model spend this run: ${cost_manager.current_usage:.4f} (cap: {cap})")

    bot.log_report_summary(reports)
    print_run_summary_banner(reports, will_publish=publish, tournament_url=None)
