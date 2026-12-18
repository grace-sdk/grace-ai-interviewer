"""Keyless tests for GRACE in the place of the pipeline's LLM stage — a
scripted LLM, no audio, no browser.

Run:  pytest ai_interviewer/tests
"""

import asyncio
import threading
from collections.abc import Iterator, Sequence
from typing import Any

import pytest

pytest.importorskip("pipecat")

from grace import GRACE, build_dmm, build_sr
from grace.storage import SqliteSession
from pipecat.frames.frames import (
    EndWorkerFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.workers.runner import WorkerRunner

from ai_interviewer.grace_adapter import InterviewerDMM
from ai_interviewer.grace_stage import GraceStage, describe, interview_from
from ai_interviewer.interviewer import Interview, Interviewer

from .test_grounding import CLOSING, Rude, reasoning
from .test_interviewer import END_CALL, ScriptedLLM, _KeywordSR

JOINED = {"role": "developer", "content": "The candidate has joined the call. Begin the interview."}


class GatedLLM(ScriptedLLM):
    """A scripted LLM whose reply `held` stops after its first chunk-run until
    `release` is set — an LLM response still streaming in."""

    def __init__(self, replies: list[Any], held: str) -> None:
        super().__init__(replies)
        self._held = held
        self.release = threading.Event()

    def stream(self, messages: Sequence[Any], tools: Sequence[Any] = ()) -> Iterator[Any]:
        held = self._replies[0] == self._held
        for index, chunk in enumerate(super().stream(messages, tools)):
            if held and index == 1:
                self.release.wait(5)
            yield chunk


class RecordingStage(GraceStage):
    """The stage outside a pipeline: what it would push is collected."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pushed: list[Frame] = []

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        self.pushed.append(frame)

    @property
    def spoken(self) -> list[str]:
        return [frame.text for frame in self.pushed if isinstance(frame, LLMTextFrame)]


def _stage(
    llm: ScriptedLLM, cls: type[GraceStage] = RecordingStage, sr: Any = None, path: str = ":memory:"
) -> tuple[Any, SqliteSession]:
    store = SqliteSession(path)
    grace = GRACE(
        symbolic_reasoning=sr or build_sr(_KeywordSR, feedback=False),
        dmm=build_dmm(InterviewerDMM, interviewer=Interviewer(llm)),
        guard=None,
        store=store,
    )
    return cls(grace, "Data Scientist", ["Python"]), store


def _kinds(store: SqliteSession) -> list[str]:
    return [row["payload"]["kind"] for row in store.history("dmm")]


def _interview(*messages: dict[str, Any]) -> Interview:
    return interview_from("Data Scientist", ["Python"], [JOINED, *messages])


def test_observation_is_the_interview_as_the_context_holds_it() -> None:
    messages = [
        JOINED,
        {"role": "assistant", "content": "Hello, who are you?"},
        {"role": "user", "content": [{"type": "text", "text": "I am Sam."}]},
        {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "x"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "{}"},
        {"role": "user", "content": "  "},
    ]

    assert interview_from("Data Scientist", ["Python"], messages) == {
        "position": "Data Scientist",
        "skills": ["Python"],
        "transcript": [
            {"speaker": "note", "text": JOINED["content"]},
            {"speaker": "interviewer", "text": "Hello, who are you?"},
            {"speaker": "candidate", "text": "I am Sam."},
        ],
    }


def test_each_decision_is_recorded_with_the_interview_it_was_made_on(tmp_path: Any) -> None:
    from grace.storage import SqliteReader
    from grace_hai.web_interface._status import review_decisions

    path = str(tmp_path / "run.db")
    llm = ScriptedLLM(["Hello. Who are you?", "Nice to meet you."])
    stage, _ = _stage(llm, sr=reasoning(Rude()), path=path)  # bot.py's SR: it records its steps
    first = _interview()
    second = _interview(
        {"role": "assistant", "content": "Hello. Who are you?"}, {"role": "user", "content": "I am Sam."}
    )

    async def run() -> None:
        await stage._reply(first)
        await stage.delivered()
        await stage._reply(second)

    asyncio.run(run())

    decisions = review_decisions(SqliteReader(path), None)
    assert [d["observation"] for d in decisions] == [describe(first), describe(second)]
    assert describe(second) == {
        "Interview": {"position": "Position: Data Scientist", "skills": "Skills: Python"},
        "Transcript": {
            "1": f"Note: {JOINED['content']}",
            "2": "Interviewer: Hello. Who are you?",
            "3": "Candidate: I am Sam.",
        },
    }


def test_context_frame_in_reply_frames_out() -> None:
    """Through a real Pipecat pipeline: the stage answers a context frame the
    way an LLM stage does."""
    llm = ScriptedLLM(["Hello. Who are you?"])
    stage, store = _stage(llm, GraceStage)

    down, _ = asyncio.run(
        run_test(
            stage,
            frames_to_send=[LLMContextFrame(LLMContext([JOINED]))],
            expected_down_frames=[
                LLMFullResponseStartFrame,
                LLMTextFrame,
                LLMTextFrame,
                LLMFullResponseEndFrame,
            ],
        )
    )

    assert [frame.text for frame in down if isinstance(frame, LLMTextFrame)] == ["Hello. ", "Who are you? "]
    assert llm.calls[0][1] == JOINED  # the LLM is sent the context's messages
    # The reply was never reported as delivered: the teardown closes the action.
    assert _kinds(store) == ["action_started", "piece", "piece", "action_cancelled"]


def test_action_is_complete_once_the_reply_is_delivered() -> None:
    stage, store = _stage(ScriptedLLM(["Hello. Who are you?", "Nice to meet you."]))

    async def run() -> None:
        await stage._reply(_interview())
        assert _kinds(store) == ["action_started", "piece", "piece"]  # handed over, not yet spoken
        await stage.delivered()
        await stage._reply(_interview({"role": "user", "content": "I am Sam."}))

    asyncio.run(run())

    assert stage.spoken == ["Hello. ", "Who are you? ", "Nice to meet you. "]
    assert _kinds(store) == [
        "action_started",
        "piece",
        "piece",
        "action_completed",
        "action_started",
        "piece",
    ]


def test_closing_reply_ends_the_pipeline_after_the_goodbye() -> None:
    stage, _ = _stage(ScriptedLLM([END_CALL, "Thank you. Goodbye!"]))

    asyncio.run(stage._reply(_interview()))

    assert stage.spoken == ["Thank you. ", "Goodbye! "]  # the end piece is never spoken
    assert [type(frame) for frame in stage.pushed[-2:]] == [LLMFullResponseEndFrame, EndWorkerFrame]


def test_teardown_after_the_goodbye_completes_the_action_even_if_delivered_is_late() -> None:
    """The end frame the stage pushes lets the goodbye be spoken before the
    pipeline ends. On a slow machine the pipeline's teardown reaches the stage
    before the later stage's event handler calls `delivered`: the action is
    complete all the same, and the late report has nothing left to do."""
    stage, store = _stage(ScriptedLLM([END_CALL, "Thank you. Goodbye!"]))

    async def run() -> None:
        await stage._reply(_interview())
        await stage.cleanup()
        await stage.delivered()

    asyncio.run(run())

    assert _kinds(store)[-1] == "action_completed"
    assert _kinds(store).count("action_completed") == 1


def test_teardown_during_an_ordinary_reply_cancels_the_action() -> None:
    """The candidate left while a reply was still being spoken: it was handed
    over whole, but never delivered."""
    stage, store = _stage(ScriptedLLM(["Hello. Who are you?"]))

    async def run() -> None:
        await stage._reply(_interview())
        await stage.cleanup()

    asyncio.run(run())

    assert _kinds(store)[-1] == "action_cancelled"


def test_interrupted_reply_is_reassessed_on_the_candidates_turn() -> None:
    held = "Great. Next question: why pandas? Take your time."
    llm = GatedLLM([held, "Sure, go ahead."], held=held)
    stage, store = _stage(llm)

    async def run() -> None:
        reply = asyncio.create_task(stage._reply(_interview()))
        while not stage.spoken:
            await asyncio.sleep(0.01)
        # The candidate interrupts: Pipecat cancels the stage's work.
        stage._cut_off = True
        reply.cancel()
        await asyncio.gather(reply, return_exceptions=True)
        assert stage._stream is not None and stage._stream.is_open  # until their turn is known

        await stage._reply(_interview({"role": "user", "content": "Can I add something?"}))
        llm.release.set()

    asyncio.run(run())

    assert stage.spoken == ["Great. ", "Sure, go ahead. "]
    assert _kinds(store) == [
        "action_started",
        "piece",
        "observation_shown",
        "action_cancelled",
        "action_started",
        "piece",
    ]
    cancelled = [row["payload"] for row in store.history("dmm") if row["payload"]["kind"] == "action_cancelled"]
    assert cancelled[0]["reason"] == "dmm"


def test_changed_requirement_is_the_reason_the_interrupted_reply_ends() -> None:
    held = "Great. Next question: why pandas? Take your time."
    llm = GatedLLM([held, END_CALL, "Thank you, goodbye!"], held=held)
    stage, store = _stage(llm)

    async def run() -> None:
        reply = asyncio.create_task(stage._reply(_interview()))
        while not stage.spoken:
            await asyncio.sleep(0.01)
        stage._cut_off = True
        reply.cancel()
        await asyncio.gather(reply, return_exceptions=True)

        await stage._reply(_interview({"role": "user", "content": "Sorry, I need to stop here."}))
        llm.release.set()

    asyncio.run(run())

    assert stage.spoken == ["Great. ", "Thank you, goodbye! "]
    assert isinstance(stage.pushed[-1], EndWorkerFrame)
    cancelled = [row["payload"] for row in store.history("dmm") if row["payload"]["kind"] == "action_cancelled"]
    assert cancelled[0]["reason"] == "requirements_changed"
    assert "- Thank the candidate and say goodbye now." in llm.calls[1][0]["content"]


def test_interruption_without_anything_new_starts_a_fresh_action() -> None:
    held = "Great. Next question: why pandas?"
    llm = GatedLLM([held, "As I was saying: why pandas?"], held=held)
    stage, store = _stage(llm)

    async def run() -> None:
        reply = asyncio.create_task(stage._reply(_interview()))
        while not stage.spoken:
            await asyncio.sleep(0.01)
        stage._cut_off = True  # a noise that was taken for the candidate
        reply.cancel()
        await asyncio.gather(reply, return_exceptions=True)

        await stage._reply(_interview())
        llm.release.set()

    asyncio.run(run())

    assert stage.spoken == ["Great. ", "As I was saying: why pandas? "]
    cancelled = [row["payload"] for row in store.history("dmm") if row["payload"]["kind"] == "action_cancelled"]
    assert cancelled[0]["reason"] == "caller"


def test_pipecat_interruption_cuts_the_reply_and_the_next_context_reassesses_it() -> None:
    """Through a real Pipecat pipeline: an interruption frame stops the stage
    mid-reply; the context frame that follows carries the candidate's turn."""
    held = "Great. Next question: why pandas? Take your time."
    llm = GatedLLM([held, "Sure, go ahead."], held=held)
    stage, store = _stage(llm, GraceStage)
    threading.Timer(1.0, llm.release.set).start()

    down, _ = asyncio.run(
        run_test(
            stage,
            frames_to_send=[
                LLMContextFrame(LLMContext([JOINED])),
                SleepFrame(0.3),
                InterruptionFrame(),
                SleepFrame(0.1),
                LLMContextFrame(LLMContext([JOINED, {"role": "user", "content": "Can I add something?"}])),
            ],
        )
    )

    assert [frame.text for frame in down if isinstance(frame, LLMTextFrame)] == ["Great. ", "Sure, go ahead. "]
    kinds = _kinds(store)
    assert kinds[:4] == ["action_started", "piece", "observation_shown", "action_cancelled"]
    assert kinds[4:6] == ["action_started", "piece"]


def test_between_pipecats_aggregators_an_interview_runs_to_its_end() -> None:
    """The bot's pipeline without the audio stages: the context aggregators
    feed the stage, report the delivery, and the closing reply ends the run."""
    stage, store = _stage(ScriptedLLM(["Hello. Who are you?", END_CALL, "Thank you. Goodbye!"]), GraceStage)
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)
    worker = PipelineWorker(Pipeline([user_aggregator, stage, assistant_aggregator]))

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator: Any, message: Any) -> None:
        if not message.interrupted:
            await stage.delivered()

    async def candidate() -> None:
        context.add_message(JOINED)
        await worker.queue_frames([LLMRunFrame()])
        while _kinds(store)[-1:] != ["action_completed"]:
            await asyncio.sleep(0.01)
        assert context.get_messages()[-1] == {"role": "assistant", "content": "Hello. Who are you?"}
        context.add_message({"role": "user", "content": "I want to stop."})
        await worker.queue_frames([LLMRunFrame()])

    async def run() -> None:
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.wait_for(asyncio.gather(runner.run(), candidate()), 10)  # the end call ends the run

    asyncio.run(run())

    assert context.get_messages()[-1] == {"role": "assistant", "content": "Thank you. Goodbye!"}
    assert _kinds(store) == [
        "action_started",
        "piece",
        "piece",
        "action_completed",
        "action_started",
        "piece",
        "piece",
        "piece",
        "action_completed",
    ]


def test_a_typed_answer_is_a_candidate_turn_like_a_spoken_one() -> None:
    """The bot's pipeline with `--input text`: no speech recognition, no
    voice-activity detector. A typed answer arrives as a message to append to
    the context (what Pipecat's RTVI processor makes of the panel's send-text)
    and reaches the stage as the candidate's turn."""
    llm = ScriptedLLM(["Hello. Who are you?", END_CALL, "Thank you, Sam. Goodbye!"])
    stage, store = _stage(llm, GraceStage)
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)  # no VAD
    worker = PipelineWorker(Pipeline([user_aggregator, stage, assistant_aggregator]))

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator: Any, message: Any) -> None:
        if not message.interrupted:
            await stage.delivered()

    async def candidate() -> None:
        context.add_message(JOINED)
        await worker.queue_frames([LLMRunFrame()])
        while _kinds(store)[-1:] != ["action_completed"]:
            await asyncio.sleep(0.01)
        typed = {"role": "user", "content": "I am Sam, and I would like to stop here."}
        await worker.queue_frames([LLMMessagesAppendFrame([typed], run_llm=True)])

    async def run() -> None:
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.wait_for(asyncio.gather(runner.run(), candidate()), 10)

    asyncio.run(run())

    # The interviewer was shown the typed turn as the candidate's, and GRACE
    # recorded it as such.
    assert llm.calls[1][1:] == [
        JOINED,
        {"role": "assistant", "content": "Hello. Who are you?"},
        {"role": "user", "content": "I am Sam, and I would like to stop here."},
    ]
    assert context.get_messages()[-1] == {"role": "assistant", "content": "Thank you, Sam. Goodbye!"}
    assert _kinds(store) == [
        "action_started",
        "piece",
        "piece",
        "action_completed",
        "action_started",
        "piece",
        "piece",
        "piece",
        "action_completed",
    ]


def test_mandated_ending_is_spoken_without_its_marker_and_ends_the_pipeline() -> None:
    llm = ScriptedLLM([])
    stage, _ = _stage(llm, sr=reasoning(Rude()))

    asyncio.run(stage._reply(_interview({"role": "user", "content": "You idiot."})))

    assert stage.spoken == [f"{CLOSING} "]
    assert [type(frame) for frame in stage.pushed[-2:]] == [LLMFullResponseEndFrame, EndWorkerFrame]
    assert llm.calls == []  # the theory mandated the action: the interviewer was not asked


def test_between_pipecats_aggregators_an_insult_ends_the_interview() -> None:
    """The bot's pipeline without the audio stages, under the interviewer's
    theory: the candidate's insult is answered by the mandated sentence, and
    the run ends."""
    llm = ScriptedLLM(["Hello. Who are you?"])
    stage, store = _stage(llm, GraceStage, sr=reasoning(Rude()))
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)
    worker = PipelineWorker(Pipeline([user_aggregator, stage, assistant_aggregator]))

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator: Any, message: Any) -> None:
        if not message.interrupted:
            await stage.delivered()

    async def candidate() -> None:
        context.add_message(JOINED)
        await worker.queue_frames([LLMRunFrame()])
        while _kinds(store)[-1:] != ["action_completed"]:
            await asyncio.sleep(0.01)
        context.add_message({"role": "user", "content": "You are an idiot."})
        await worker.queue_frames([LLMRunFrame()])

    async def run() -> None:
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.wait_for(asyncio.gather(runner.run(), candidate()), 10)  # the mandated action ends the run

    asyncio.run(run())

    assert context.get_messages()[-1] == {"role": "assistant", "content": CLOSING}
    assert len(llm.calls) == 1
    assert _kinds(store) == [
        "action_started",
        "piece",
        "piece",
        "action_completed",
        "action_started",
        "piece",
        "action_completed",
    ]
