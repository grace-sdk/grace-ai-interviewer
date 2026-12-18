"""A spoken AI job interviewer — you are the candidate, in your browser.

A standard Pipecat voice pipeline; what makes it an interviewer is the
instructions in interview.py:

    browser microphone -> Whisper (speech-to-text, on the GPU if there is one)
                       -> conversation context -> LLM
                       -> Kokoro (text-to-speech) -> browser speaker

Pipecat does the listening and the talking: it notices when you start and stop
speaking, decides when your turn is over, stops the interviewer's voice when
you interrupt, and keeps in the conversation only what was actually spoken.
The LLM ends the interview by calling `end_interview`; a candidate who stays
silent is prompted twice, then the interview is closed. Afterwards a written
assessment is printed in this terminal.

    python ai_interviewer/standalone/bot.py
    python ai_interviewer/standalone/bot.py --position "Data Scientist" --skills "Python, statistics"
    python ai_interviewer/standalone/bot.py --input text

then open http://localhost:7860/client and press Connect. Everything except
the LLM runs on this machine; nothing goes through a call service.

With `--input text` the candidate types instead of speaking, in the text field
of Pipecat's page: the hearing stages (Whisper, the voice-activity detector)
are left out of the pipeline. A typed answer enters the conversation context
as a user message, the same way a transcribed one does. The interviewer still
speaks.

Requires `pip install -r ai_interviewer/standalone/requirements.txt`
and an `OPENAI_API_KEY` (environment or `.env`). The LLM defaults to
gpt-6-luna; `INTERVIEWER_MODEL` and `INTERVIEWER_BASE_URL` point it at
another model or at any OpenAI-compatible server. The first run downloads
the speech models.
"""

import argparse
import os
import platform
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from interview import (
    assessment_prompt,
    format_transcript,
    parse_skills,
    system_prompt,
    transcript,
)
from loguru import logger
from openai import AsyncOpenAI
from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    EndWorkerFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.runner.types import RunnerArguments, SmallWebRTCRunnerArguments
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.whisper.stt import (
    MLXModel,
    Model,
    WhisperSTTService,
    WhisperSTTServiceMLX,
)
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

# Seconds of silence (nobody speaking) before the candidate is prompted —
# and, when the candidate types, seconds without an answer: typing takes longer.
IDLE_SECS = 20.0
TYPING_IDLE_SECS = 120.0


# cancel_on_interruption=False: the goodbye must not be undone by a noise that
# is taken for the candidate interrupting.
@tool_options(cancel_on_interruption=False)
async def end_interview(params: FunctionCallParams):
    """End the interview. Call this when the interview is over, or as soon as
    the candidate says they want to stop or leave. Afterwards, thank the
    candidate and say goodbye."""
    logger.info("The interviewer ends the interview")
    # The result goes back to the LLM first, so that it says its goodbye; the
    # end frame then lets everything already queued be spoken before the
    # pipeline shuts down.
    await params.result_callback({"ended": True})
    await params.llm.push_frame(EndWorkerFrame())


class SilenceHandler:
    """What to do when the candidate says nothing: ask twice, then close.
    `typed`: the candidate answers by typing, so the notes say so."""

    def __init__(self, typed: bool = False) -> None:
        self._prompts = 0
        self._typed = typed

    def reset(self) -> None:
        self._prompts = 0

    async def handle(self, aggregator: FrameProcessor) -> None:
        self._prompts += 1
        if self._prompts <= 2:
            silent = "has not answered" if self._typed else "has been silent"
            still = "still has not answered" if self._typed else "is still silent"
            nudge = (
                f"The candidate {silent} for a while. Briefly ask whether they "
                "need more time or would like you to repeat the question."
                if self._prompts == 1
                else f"The candidate {still}. Ask whether they would like to continue the interview."
            )
            message: LLMContextMessage = {"role": "developer", "content": nudge}
            await aggregator.push_frame(LLMMessagesAppendFrame([message], run_llm=True))
        else:
            await aggregator.push_frame(
                TTSSpeakFrame("It seems you are no longer there, so I will end the interview here. Goodbye.")
            )
            await aggregator.push_frame(EndWorkerFrame())


def speech_to_text(model: str | None) -> WhisperSTTService:
    """Whisper on the fastest hardware this machine has: on a Mac with Apple
    Silicon MLX Whisper on the Apple GPU; elsewhere faster-whisper, on an
    NVIDIA GPU if there is one and otherwise on the CPU — by default with an
    English-only distilled model, quick enough there. `model` replaces the
    default model."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return WhisperSTTServiceMLX(
            settings=WhisperSTTServiceMLX.Settings(model=model or MLXModel.MEDIUM.value),
        )
    return WhisperSTTService(
        device="auto",
        compute_type="auto",
        settings=WhisperSTTService.Settings(model=model or Model.DISTIL_MEDIUM_EN.value),
    )


def cli_args(runner_args: RunnerArguments) -> argparse.Namespace:
    """The command line as the runner parsed it in `main`. Optional in the
    runner's type, since a bot can be started without one; this one cannot."""
    if runner_args.cli_args is None:
        raise RuntimeError("No command-line arguments: start the interviewer through main() (the Pipecat runner)")
    return runner_args.cli_args


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    args = cli_args(runner_args)
    position, skills = args.position, parse_skills(args.skills)
    typed = args.input == "text"
    logger.info(
        f"Interview for: {position} (skills: {', '.join(skills) or 'none given'}; "
        f"the candidate {'types' if typed else 'speaks'})"
    )

    # Typed answers need no hearing: the pipeline has no speech recognition
    # and no voice-activity detector then.
    stt = None if typed else speech_to_text(args.whisper_model)

    tts = KokoroTTSService(
        settings=KokoroTTSService.Settings(voice=args.voice),
    )

    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("INTERVIEWER_BASE_URL") or None,
        settings=OpenAILLMService.Settings(
            model=os.getenv("INTERVIEWER_MODEL", "gpt-6-luna"),
            system_instruction=system_prompt(position, skills, args.questions),
        ),
    )

    context = LLMContext(tools=[end_interview])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=None if typed else SileroVADAnalyzer(),
            user_idle_timeout=TYPING_IDLE_SECS if typed else IDLE_SECS,
        ),
    )

    # A typed answer arrives from the browser as a message to append to the
    # context (Pipecat's RTVI processor, which the worker adds, turns the
    # page's send-text into one), so it needs no stage of its own.
    pipeline = Pipeline(
        [
            transport.input(),  # the candidate's voice
            *([] if stt is None else [stt]),
            user_aggregator,  # the candidate's turns -> context
            llm,
            tts,
            transport.output(),  # the interviewer's voice
            assistant_aggregator,  # what the interviewer actually said -> context
        ]
    )

    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    silence = SilenceHandler(typed)

    @user_aggregator.event_handler("on_user_turn_idle")
    async def on_user_turn_idle(aggregator: FrameProcessor) -> None:
        await silence.handle(aggregator)

    @user_aggregator.event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator: FrameProcessor, strategy: Any) -> None:
        silence.reset()

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport: BaseTransport, client: Any) -> None:
        logger.info("The candidate has joined")
        # In the record and the report too: the note is part of the transcript.
        joined = (
            "The candidate has joined the call. They answer by typing, not by speaking; "
            "your replies are spoken to them. Begin the interview."
            if typed
            else "The candidate has joined the call. Begin the interview."
        )
        context.add_message({"role": "developer", "content": joined})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport: BaseTransport, client: Any) -> None:
        logger.info("The candidate has left")
        await runner.cancel()

    await runner.run()

    await report(position, skills, context, args.report)


async def report(position: str, skills: list[str], context: LLMContext, path: str | None) -> None:
    """Print the transcript and a written assessment of the finished interview
    (and save both to `path` if one was given)."""
    turns = transcript(context.get_messages())
    if not any(speaker == "candidate" for speaker, _ in turns):
        logger.info("The candidate said nothing — no assessment")
        return
    client = AsyncOpenAI(base_url=os.getenv("INTERVIEWER_BASE_URL") or None)
    response = await client.chat.completions.create(
        model=os.getenv("INTERVIEWER_MODEL", "gpt-6-luna"),
        messages=[{"role": "user", "content": assessment_prompt(position, skills, turns)}],
    )
    assessment = (response.choices[0].message.content or "").strip()
    text = (
        f"================ TRANSCRIPT: {position} ================\n"
        f"{format_transcript(turns)}\n\n"
        f"================ ASSESSMENT ================\n{assessment}\n"
    )
    print(f"\n{text}")
    if path:
        Path(path).write_text(text)
        logger.info(f"Report saved to {path}")


async def bot(runner_args: SmallWebRTCRunnerArguments) -> None:
    """Entry point: called by the Pipecat runner once per connecting candidate.
    The browser page talks to this process directly (peer-to-peer WebRTC)."""
    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=TransportParams(
            audio_in_enabled=cli_args(runner_args).input != "text",  # no microphone when typing
            audio_out_enabled=True,
        ),
    )
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    parser = argparse.ArgumentParser(description="A spoken AI job interviewer.")
    parser.add_argument("--position", default="Junior Software Engineer")
    parser.add_argument("--skills", default="", help="required skills, comma-separated")
    parser.add_argument("--questions", type=int, default=5, help="number of interview questions")
    parser.add_argument(
        "--input",
        choices=("voice", "text"),
        default="voice",
        help="how the candidate answers: by speaking (voice) or by typing in the browser page (text)",
    )
    parser.add_argument(
        "--whisper-model",
        default=None,
        help=f"Whisper model (a Hugging Face repo); default {MLXModel.MEDIUM.value} on "
        f"Apple Silicon, {Model.DISTIL_MEDIUM_EN.value} elsewhere",
    )
    parser.add_argument("--voice", default="af_heart", help="Kokoro voice")
    parser.add_argument("--report", default=None, help="also save transcript and assessment to this file")
    main(parser)
