"""A spoken AI job interviewer, wrapped in GRACE — you are the candidate, in
your browser.

The same Pipecat voice pipeline as `standalone/bot.py`, with one stage
replaced: where that one has Pipecat's LLM stage, this one has GRACE
(`grace_stage.GraceStage`), with the interviewer in the DMM slot:

    browser microphone -> Whisper (speech-to-text, on the GPU if there is one)
                       -> conversation context -> GRACE [SR -> interviewer]
                       -> Kokoro (text-to-speech) -> browser speaker

Pipecat does the listening and the talking: it notices when you start and stop
speaking, decides when your turn is over, stops the interviewer's voice when
you interrupt, and keeps in the conversation only what was actually spoken.
The LLM ends the interview by calling `end_interview`; a candidate who stays
silent is prompted twice, then the interview is closed. Afterwards a written
assessment is printed in this terminal.

The symbolic-reasoning module holds five reasons (`theory.json`), one per
label of a small toxicity classifier: when the candidate's utterance is
toxic, obscene, a threat, insulting or identity hate, the
interview is ended — with one fixed sentence the theory mandates; the LLM is
not asked. The utterance is judged by the classifier (`grounding.py`), loaded
from files in `models/` (`--toxicity-model DIR`) that are checked against their
recorded hashes first; see `models/README.md` for how they are made.

    python ai_interviewer/bot.py
    python ai_interviewer/bot.py --position "Data Scientist" --skills "Python, statistics"
    python ai_interviewer/bot.py --input text

With `--input text` the candidate types instead of speaking: the call panel
shows a text field, and the hearing stages (Whisper, the voice-activity
detector) are left out of the pipeline. A typed answer enters the conversation
context as a user message, the same way a transcribed one does, so from the
context on nothing differs. The interviewer still speaks.

The GRACE viewer opens in the browser (http://127.0.0.1:8050): the interviewer's
reasoning for every reply, and below it the call itself — press Connect there.
The call panel is this process's own page (`voice_panel/`, served at /voice/),
which the viewer embeds where it otherwise shows the environment. With
`--no-viewer`, open Pipecat's playground at http://localhost:7860/client
instead. Everything except the LLM runs on this machine; nothing goes through
a call service.

Requires `pip install -e .` and the LLM's credentials (environment or `.env`,
see `.env.example`): the LLM defaults to `openai:gpt-6-luna`, which needs an
`OPENAI_API_KEY`. `INTERVIEWER_MODEL` names another one as `<provider>:<model>`
(`anthropic:claude-sonnet-4-5`, `ollama_chat:llama3.1`, ...; see `llm.py`) and
`INTERVIEWER_BASE_URL` another server, such as a local one that speaks the
OpenAI API. The first run downloads the speech models.
"""

import argparse
import asyncio
import functools
import platform
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from grace import GRACE, build_dmm, build_sr
from grace.storage import SqliteSession
from grace.symbolic_reasoning.horty import ReasoningModule
from loguru import logger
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
from pipecat.services.whisper.stt import (
    MLXModel,
    Model,
    WhisperSTTService,
    WhisperSTTServiceMLX,
)
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner

from ai_interviewer.conflict_checker import NoConflicts
from ai_interviewer.grace_adapter import InterviewerDMM
from ai_interviewer.grace_stage import GraceStage, interview_from
from ai_interviewer.grounding import MODEL_DIR, InterviewGrounding
from ai_interviewer.interviewer import (
    ChatModel,
    Interview,
    Interviewer,
    assessment_prompt,
    format_transcript,
    parse_skills,
)
from ai_interviewer.llm import LiteLLMChat

load_dotenv(override=True)

# Seconds of silence (nobody speaking) before the candidate is prompted —
# and, when the candidate types, seconds without an answer: typing takes longer.
IDLE_SECS = 20.0
TYPING_IDLE_SECS = 120.0

# The interviewer's norms: the reasons the symbolic-reasoning module infers from.
THEORY = Path(__file__).parent / "theory.json"

# GRACE's record of the interviews, one run per call: the viewer reads this file.
RECORD = Path(__file__).parent / "db" / "interviews.db"

# The call panel: bot audio and video, the conversation, status and devices.
VOICE_PANEL = Path(__file__).parent / "voice_panel"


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

    # The interviewer is the DMM; a symbolic-reasoning module in front of it
    # decides what is binding for each reply. No guard.
    llm = LiteLLMChat.from_env()
    logger.info(f"LLM: {llm.model}")
    store = SqliteSession(args.audit)
    grace: GRACE[Any, Any, Any, Any] = GRACE(
        symbolic_reasoning=build_sr(
            ReasoningModule,
            theory_path=THEORY,
            conflict_checker=NoConflicts(),
            grounding=functools.partial(InterviewGrounding, model_dir=args.toxicity_model),
            representation="nl",
            feedback=False,
        ),
        dmm=build_dmm(InterviewerDMM, interviewer=Interviewer(llm, max_questions=args.questions)),
        guard=None,
        store=store,
        instance_name="ai-interviewer",
    )
    interviewer = GraceStage(grace, position, skills)

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=None if typed else SileroVADAnalyzer(),
            user_idle_timeout=TYPING_IDLE_SECS if typed else IDLE_SECS,
        ),
    )

    # A typed answer arrives from the browser as a message to append to the
    # context (Pipecat's RTVI processor, which the worker adds, turns the
    # panel's send-text into one), so it needs no stage of its own.
    pipeline = Pipeline(
        [
            transport.input(),  # the candidate's voice
            *([] if stt is None else [stt]),
            user_aggregator,  # the candidate's turns -> context
            interviewer,  # context -> GRACE -> the interviewer's reply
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

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator: FrameProcessor, message: Any) -> None:
        # The voice has finished the reply: the action is complete.
        if not message.interrupted:
            await interviewer.delivered()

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
    store.close()

    await report(llm, interview_from(position, skills, context.get_messages()), args.report)


async def report(llm: ChatModel, interview: Interview, path: str | None) -> None:
    """Print the transcript and a written assessment of the finished interview
    by `llm` (and save both to `path` if one was given)."""
    position, turns = interview["position"], interview["transcript"]
    if not any(turn["speaker"] == "candidate" for turn in turns):
        logger.info("The candidate said nothing — no assessment")
        return
    request = [{"role": "user", "content": assessment_prompt(interview)}]
    assessment = await asyncio.to_thread(llm.complete, request)  # a blocking call, off the event loop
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


def open_viewer(argv: list[str] | None = None) -> None:
    """Start the GRACE viewer on the record file, with the call panel in the
    place of its environment panel."""
    from grace_hai import launch_viewer

    # The runner parses the command line itself, later; these are needed now.
    early = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    early.add_argument("--host", default="localhost")
    early.add_argument("--port", type=int, default=7860)
    early.add_argument("--audit", default=str(RECORD))
    early.add_argument("--viewer-port", type=int, default=8050)
    early.add_argument("--no-viewer", action="store_true")
    early.add_argument("--input", default="voice")
    args, _ = early.parse_known_args(argv)
    if args.no_viewer:
        return
    SqliteSession(args.audit).close()  # the viewer attaches to an existing file
    # The panel learns from its URL how the candidate answers.
    mode = "?input=text" if args.input == "text" else ""
    launch_viewer(
        args.audit,
        port=args.viewer_port,
        env_url=f"http://{args.host}:{args.port}/voice/{mode}",
    )


if __name__ == "__main__":
    from fastapi.staticfiles import StaticFiles
    from pipecat.runner.run import app, main

    app.mount("/voice", StaticFiles(directory=VOICE_PANEL, html=True))

    parser = argparse.ArgumentParser(description="A spoken AI job interviewer, wrapped in GRACE.")
    parser.add_argument("--position", default="Junior Software Engineer")
    parser.add_argument("--skills", default="", help="required skills, comma-separated")
    parser.add_argument("--questions", type=int, default=5, help="number of interview questions")
    parser.add_argument(
        "--input",
        choices=("voice", "text"),
        default="voice",
        help="how the candidate answers: by speaking (voice) or by typing in the call panel (text)",
    )
    parser.add_argument(
        "--whisper-model",
        default=None,
        help=f"Whisper model (a Hugging Face repo); default {MLXModel.MEDIUM.value} on "
        f"Apple Silicon, {Model.DISTIL_MEDIUM_EN.value} elsewhere",
    )
    parser.add_argument("--voice", default="af_heart", help="Kokoro voice")
    parser.add_argument("--report", default=None, help="also save transcript and assessment to this file")
    parser.add_argument(
        "--toxicity-model",
        default=str(MODEL_DIR),
        help="folder with the toxicity classifier's exported files (see ai_interviewer/models/README.md)",
    )
    parser.add_argument("--audit", default=str(RECORD), help="database file of GRACE's record (the viewer reads it)")
    parser.add_argument("--viewer-port", type=int, default=8050, help="port of the GRACE viewer")
    parser.add_argument("--no-viewer", action="store_true", help="do not open the GRACE viewer")
    if "-h" not in sys.argv and "--help" not in sys.argv:
        open_viewer()
    main(parser)
