"""
Ensemble + critic forecasting bot for the Metaculus FutureEval tournaments.

Built on the Metaculus template (main.py). What this file adds:

1. Model ensemble: each of the N forecasts per question comes from a different
   model (round-robin over FORECAST_MODELS), and the library takes the median.
2. Critic pass: every draft forecast is reviewed by a *different* model that
   hunts for misread resolution criteria, ignored base rates and overconfidence,
   then the original model writes a revised final answer.
3. Probability clamp: binary forecasts are kept inside [PROB_FLOOR, 1-PROB_FLOOR]
   so one confident miss cannot wipe out many good forecasts.

No human is in the loop at any point (tournament rule).

Settings (environment variables, all optional):
    FORECAST_MODELS           comma-separated litellm model names
    CRITIC_ROUNDS             0 turns the critic off, default 1
    PREDICTIONS_PER_QUESTION  default 3
    PROB_FLOOR                default 0.03
    HELPER_MODEL              parser/summarizer model when only ANTHROPIC_API_KEY is set
    MAX_SPEND_USD             stop making model calls once a run has spent this much (0 = no cap)
"""

import argparse
import asyncio
import logging
import os
from typing import Literal

import dotenv

dotenv.load_dotenv()

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    GeneralLlm,
    MetaculusClient,
    MonetaryCostManager,
    ReasonedPrediction,
    clean_indents,
)

from bot_helpers import (  # noqa: E402
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
)
from main import FallTemplateBot2026  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_MODELS = (
    "openrouter/anthropic/claude-opus-5.5,"
    "openrouter/openai/gpt-6.2-sol,"
    "openrouter/google/gemini-4-neon"
)
# Every forecasting prompt in the template opens with this phrase. The critic
# only runs on those prompts, never on research or parsing calls.
FORECAST_PROMPT_MARKER = "professional forecaster"


def _env(name: str, default: str) -> str:
    """Unset GitHub variables arrive as empty strings, so treat "" as missing."""
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def clamp_probability(p: float, floor: float) -> float:
    return max(floor, min(1 - floor, p))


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
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._ensemble = ensemble
        self._next_model = 0
        self._probability_floor = probability_floor

    def get_llm(self, purpose="default", guarantee_type=None):
        if purpose == "default" and guarantee_type in (None, "llm") and self._ensemble:
            llm = self._ensemble[self._next_model % len(self._ensemble)]
            self._next_model += 1
            return llm
        return super().get_llm(purpose, guarantee_type)

    async def _binary_prompt_to_forecast(
        self, question: BinaryQuestion, prompt: str
    ) -> ReasonedPrediction[float]:
        prediction = await super()._binary_prompt_to_forecast(question, prompt)
        prediction.prediction_value = clamp_probability(
            prediction.prediction_value, self._probability_floor
        )
        return prediction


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


def make_bot(publish: bool) -> EnsembleCriticBot:
    model_names = [
        name.strip()
        for name in _env("FORECAST_MODELS", DEFAULT_MODELS).split(",")
        if name.strip()
    ]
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
        llms={"default": model_names[0], **helper_llms()},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Run the ensemble + critic bot")
    parser.add_argument(
        "--mode",
        choices=["tournament", "minibench", "test_questions"],
        default="tournament",
        help="tournament = seasonal tournament + MiniBench (default); "
        "minibench = MiniBench only; test_questions = bot testing area",
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="Forecast without posting anything to Metaculus",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "minibench", "test_questions"] = args.mode

    check_environment(strict=True)
    publish = not args.no_publish
    print_startup_banner(run_mode, will_publish=publish)
    bot = make_bot(publish)
    client = MetaculusClient()

    reports: list = []
    if run_mode == "test_questions":
        bot.skip_previously_forecasted_questions = False
        tournament_ids = ["bot-testing-area"]
    elif run_mode == "minibench":
        tournament_ids = [client.CURRENT_MINIBENCH_ID]
    else:
        tournament_ids = [client.CURRENT_AI_COMPETITION_ID, client.CURRENT_MINIBENCH_ID]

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
