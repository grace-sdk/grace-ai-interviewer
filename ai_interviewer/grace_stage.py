"""GRACE in the place of the pipeline's LLM stage.

A Pipecat voice pipeline hands its LLM stage the conversation context whenever
a reply is due, and expects the reply back as text. `GraceStage` takes that
place:

    conversation context  ->  observation (`Interview`)
                          ->  GRACE.stream_action(observation)
    sentences of the action in progress  ->  text for the voice

Everything before and after it is Pipecat's and stays as it is: hearing the
candidate, deciding when their turn is over, speaking, stopping the voice when
the candidate interrupts.

How a pipeline's events map onto an action in progress:

- A reply is due and no action is open: a new action is started.
- The candidate interrupts: Pipecat stops the voice and this stage stops
  taking pieces. The action stays open until the candidate's turn has been
  transcribed; that newer observation is then forwarded to it
  (`ActionStream.observe`), which ends it — because the requirements changed,
  or because the reply no longer fits — and starts its successor.
- The reply has been spoken to its end: `delivered()` — called by the pipeline
  once the voice has finished — completes the action.
- The reply ended the interview: the stage ends the pipeline, which speaks
  what is queued first. If the pipeline's teardown reaches this stage before
  `delivered()` did, `cleanup()` completes the action itself.

Every observation is recorded in GRACE's record before GRACE decides on it
(`describe` gives its readable form), so the viewer shows each decision with
the interview it was made on.
"""

import asyncio
from collections.abc import Sequence
from typing import Any

from grace import GRACE
from grace.action_stream import ActionStream
from grace.exceptions import StreamStateError
from grace.steering import record_observation
from pipecat.frames.frames import (
    EndWorkerFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from ai_interviewer.grace_adapter import END_MARKER
from ai_interviewer.interviewer import Interview, Turn

_NO_MORE = object()

# How a message of the conversation context reads as an entry of the interview.
_SPEAKERS = {"assistant": "interviewer", "user": "candidate", "developer": "note"}


def interview_from(position: str, skills: Sequence[str], messages: Sequence[Any]) -> Interview:
    """The observation: the interview as the conversation context holds it —
    what was said, and what was noted for the interviewer, in order."""
    transcript: list[Turn] = []
    for message in messages:
        speaker = _SPEAKERS.get(str(message.get("role")))
        text = _text(message.get("content")).strip()
        if speaker and text:
            transcript.append({"speaker": speaker, "text": text})  # type: ignore[typeddict-item]
    return {"position": position, "skills": list(skills), "transcript": transcript}


class GraceStage(FrameProcessor):
    """The interviewer, wrapped in GRACE, as a stage of the voice pipeline.

    `grace` is an assembly with a streaming DMM whose pieces are sentences
    (`grace_adapter.InterviewerDMM`). An action the theory mandates
    (a `primitive_action`) is text to speak, too, optionally followed by
    `END_MARKER`. GRACE and the LLM behind it are blocking
    calls; they run in worker threads, off the pipeline's event loop.
    """

    def __init__(self, grace: GRACE[Any, Any, Any, Any], position: str, skills: Sequence[str], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._grace = grace
        self._position = position
        self._skills = list(skills)
        self._stream: ActionStream[Any, Any, Any] | None = None
        # The candidate cut the open action off: what is left of it will
        # never be spoken.
        self._cut_off = False
        # The open action ended the interview: this stage ended the pipeline.
        self._ending = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            await self._reply(interview_from(self._position, self._skills, frame.context.get_messages()))
            return
        if isinstance(frame, InterruptionFrame):
            self._cut_off = True
        await self.push_frame(frame, direction)

    async def delivered(self) -> None:
        """The pipeline's report that the reply was spoken to its end: only
        now is the action complete."""
        stream = self._stream
        if stream is not None and stream.exhausted and not self._cut_off:
            await asyncio.to_thread(stream.complete)

    async def cleanup(self) -> None:
        """The pipeline is being torn down. An action that ended the interview
        and was handed over whole is complete: the end frame this stage pushed
        let everything queued be spoken first, and the pipeline's report of
        that (`delivered`, from a later stage's event handler) may still be on
        its way. Any other open action is cancelled."""
        await super().cleanup()  # type: ignore[no-untyped-call]
        stream = self._stream
        if stream is None:
            return
        if self._ending and stream.exhausted and not self._cut_off:
            await asyncio.to_thread(stream.complete)  # a no-op if `delivered` got there first
        else:
            stream.cancel()  # a no-op on an action that has ended

    async def _reply(self, interview: Interview) -> None:
        stream = await asyncio.to_thread(self._next_action, interview)
        if stream is None:
            return
        self._stream, self._cut_off, self._ending = stream, False, False
        ends_interview = False
        await self.push_frame(LLMFullResponseStartFrame())
        try:
            while (piece := await asyncio.to_thread(next, stream, _NO_MORE)) is not _NO_MORE:
                # The end marker closes the interview and is never spoken. It
                # comes as a piece of its own (the interviewer's goodbye) or
                # at the end of one (an action the theory mandates).
                text = str(piece)
                if text.endswith(END_MARKER):
                    ends_interview = True
                    text = text.removesuffix(END_MARKER).strip()
                if text:
                    await self.push_frame(LLMTextFrame(f"{text} "))
        except Exception as error:
            await self.push_error(error_msg=f"Error during the reply: {error}", exception=error)
        finally:
            await self.push_frame(LLMFullResponseEndFrame())
        if ends_interview:
            # Everything queued ahead of it is spoken before the pipeline ends.
            self._ending = True
            await self.push_frame(EndWorkerFrame())

    def _next_action(self, interview: Interview) -> ActionStream[Any, Any, Any] | None:
        """The action that answers this observation — None if the open one
        still does."""
        stream = self._stream
        # Recorded before it is decided on: a reader pairs each decision with
        # the newest observation before it.
        kind = "reset" if stream is None else "transition"
        record_observation(self._grace.store, kind, describe(interview))
        if stream is not None and stream.is_open:
            try:
                successor = stream.observe(interview).successor
            except StreamStateError:  # completed in the meantime
                return self._grace.stream_action(interview)
            if successor is not None:
                return successor
            if not self._cut_off:
                return None  # nothing new, and the reply is still being spoken
            stream.cancel()  # nothing new, but the rest was never spoken
        return self._grace.stream_action(interview)


def describe(interview: Interview) -> dict[str, dict[str, str]]:
    """The interview as the record keeps it: one card with the job, one with
    what was said and noted, a line per turn (the viewer shows a mapping's
    mappings as cards, their string values as lines)."""
    skills = ", ".join(interview["skills"]) or "none given"
    return {
        "Interview": {"position": f"Position: {interview['position']}", "skills": f"Skills: {skills}"},
        "Transcript": {
            str(number): f"{turn['speaker'].capitalize()}: {turn['text']}"
            for number, turn in enumerate(interview["transcript"], 1)
        },
    }


def _text(content: Any) -> str:
    """Message content is a string or a list of parts ({"type": "text", ...})."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""
