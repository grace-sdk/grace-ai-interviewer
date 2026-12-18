"""Keyless tests for the interviewer and its GRACE adapter — a scripted LLM.

Run:  pytest ai_interviewer/tests
"""

import importlib.util
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from grace import GRACE, build_dmm, build_sr
from grace.storage import SqliteSession

from ai_interviewer import interviewer as hand_built
from ai_interviewer.grace_adapter import END_MARKER, InterviewerDMM
from ai_interviewer.interviewer import (
    END_INTERVIEW,
    Delta,
    Interview,
    Interviewer,
    ToolCall,
    assessment_prompt,
    format_transcript,
)

# A scripted reply in which the LLM calls `end_interview` (and says nothing).
END_CALL = object()


class ScriptedLLM:
    """A `ChatModel` that answers with canned replies in order and records
    what it was sent."""

    def __init__(self, replies: list[Any]) -> None:
        self._replies = list(replies)
        self.calls: list[list[Any]] = []
        self.tools: list[Any] = []
        self.streams_closed = 0

    def complete(self, messages: Sequence[Any]) -> str:
        self.calls.append(list(messages))
        return self._replies.pop(0)

    def stream(self, messages: Sequence[Any], tools: Sequence[Any] = ()) -> Iterator[Delta]:
        """The same reply in small pieces, cut without regard to words."""
        self.calls.append(list(messages))
        self.tools = list(tools)
        reply = self._replies.pop(0)
        try:
            if reply is END_CALL:
                yield Delta(tool_calls=(ToolCall(END_INTERVIEW, "call_1"),))
                return
            for start in range(0, len(reply), 7):
                yield Delta(reply[start : start + 7])
        finally:
            self.streams_closed += 1


START: Interview = {
    "position": "Data Scientist",
    "transcript": [{"speaker": "note", "text": "The candidate has joined the call. Begin the interview."}],
}
ASKED: Interview = {
    "position": "Data Scientist",
    "transcript": [
        {"speaker": "interviewer", "text": "Tell me about yourself."},
        {"speaker": "candidate", "text": "I like pandas."},
    ],
}


# ---------------------------------------------------------------------------
# The interviewer on its own
# ---------------------------------------------------------------------------


def test_the_llm_is_sent_the_interview_so_far() -> None:
    llm = ScriptedLLM(["Thanks."])
    interview: Interview = {
        **START,
        "transcript": [*START["transcript"], *ASKED["transcript"]],
    }

    list(Interviewer(llm, max_questions=3).reply(interview))

    system, *rest = llm.calls[0]
    assert system["role"] == "system" and "the position: Data Scientist." in system["content"]
    assert "ask 3 interview questions" in system["content"]
    assert rest == [
        {"role": "developer", "content": "The candidate has joined the call. Begin the interview."},
        {"role": "assistant", "content": "Tell me about yourself."},
        {"role": "user", "content": "I like pandas."},
    ]
    assert llm.tools[0]["function"]["name"] == END_INTERVIEW


def test_reply_arrives_sentence_by_sentence() -> None:
    llm = ScriptedLLM(["Welcome to the interview! I am the AI interviewer. Who are you?"])

    reply = Interviewer(llm).reply(START)

    assert llm.calls == []  # the LLM is asked when the first sentence is requested
    assert list(reply) == ["Welcome to the interview!", "I am the AI interviewer.", "Who are you?"]
    assert not reply.ends_interview


def test_goodbye_follows_the_result_of_the_end_call() -> None:
    llm = ScriptedLLM([END_CALL, "Thank you. Goodbye!"])

    reply = Interviewer(llm).reply(START)

    assert not reply.ends_interview  # nothing asked of the LLM yet
    assert list(reply) == ["Thank you.", "Goodbye!"]
    assert reply.ends_interview
    call, result = llm.calls[1][-2:]
    assert call["tool_calls"][0]["function"]["name"] == END_INTERVIEW
    assert result == {"role": "tool", "tool_call_id": "call_1", "content": '{"ended": true}'}


def test_closing_a_reply_stops_the_llm_response() -> None:
    llm = ScriptedLLM(["One. Two. Three."])
    reply = Interviewer(llm).reply(START)
    assert next(reply) == "One."

    reply.close()

    assert llm.streams_closed == 1
    assert list(reply) == []


def test_instructions_are_rendered_into_the_prompt() -> None:
    free, bound = ScriptedLLM(["Hi."]), ScriptedLLM(["Hi."])

    list(Interviewer(free).reply(START))
    list(Interviewer(bound).reply(START, ["Ask about teamwork."]))

    assert "Requirements for this turn" not in free.calls[0][0]["content"]
    assert "- Ask about teamwork." in bound.calls[0][0]["content"]


def test_required_skills_are_in_the_instructions_and_the_assessment() -> None:
    llm = ScriptedLLM(["Hello."])
    interview: Interview = {**ASKED, "skills": ["Python", "statistics"]}

    list(Interviewer(llm).reply(interview))

    assert "The role requires these skills: Python, statistics." in llm.calls[0][0]["content"]
    assert "Required skills: Python, statistics." in assessment_prompt(interview)
    assert "Required skills" not in assessment_prompt(ASKED)


def test_assessment_and_transcript_leave_the_notes_out() -> None:
    interview: Interview = {
        **START,
        "transcript": [*START["transcript"], *ASKED["transcript"]],
    }

    assert format_transcript(interview["transcript"]) == (
        "INTERVIEWER: Tell me about yourself.\nCANDIDATE: I like pandas."
    )
    assert "has joined" not in assessment_prompt(interview)
    assert "CANDIDATE: I like pandas." in assessment_prompt(interview)


def test_texts_are_the_same_as_in_the_pipecat_only_version() -> None:
    folder = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("standalone_interview", folder / "standalone" / "interview.py")
    assert spec and spec.loader
    standalone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(standalone)

    for name in ("SYSTEM_PROMPT", "SKILLS_CLAUSE", "ASSESSMENT_PROMPT", "ASSESSMENT_SKILLS_CLAUSE"):
        assert getattr(standalone, name) == getattr(hand_built, name), name
    turns = [(t["speaker"], t["text"]) for t in ASKED["transcript"]]
    assert standalone.assessment_prompt("Data Scientist", ["Python"], turns) == assessment_prompt(
        {**ASKED, "skills": ["Python"]}
    )
    # The function the LLM calls to end the interview is described alike.
    their_bot = " ".join((folder / "standalone" / "bot.py").read_text().split())
    assert hand_built.END_INTERVIEW_TOOL["function"]["description"] in their_bot


def test_the_two_bots_differ_only_around_the_llm_stage() -> None:
    """Everything the pipeline does outside the LLM stage is copied from the
    Pipecat-only bot: the silence handling and the event handlers."""
    folder = Path(__file__).parents[1]
    ours, theirs = (folder / "bot.py").read_text(), (folder / "standalone" / "bot.py").read_text()

    def part(source: str, start: str, end: str) -> str:
        return source[source.index(start) : source.index(end)].rstrip()

    connected = '    @transport.event_handler("on_client_connected")'
    for start, our_end, their_end in (
        ("class SilenceHandler:", "async def run_bot(", "async def run_bot("),
        ("    typed = args.input", "    # The interviewer is the DMM", "    llm = OpenAILLMService("),
        ("    worker = PipelineWorker(", "    @assistant_aggregator.event_handler", connected),
        (connected, "    await runner.run()", "    await runner.run()"),
    ):
        assert part(ours, start, our_end) == part(theirs, start, their_end), start


# ---------------------------------------------------------------------------
# Connected to GRACE through the adapter: driven by GRACE.stream_action
# ---------------------------------------------------------------------------


def test_adapter_passes_rules_on_as_instructions() -> None:
    class Reason:
        conclusion = "Ask about teamwork."

    llm = ScriptedLLM(["Hi."])
    list(InterviewerDMM(Interviewer(llm)).act_stream([Reason(), "Be brief."], START))

    assert "- Ask about teamwork." in llm.calls[0][0]["content"]
    assert "- Be brief." in llm.calls[0][0]["content"]


def test_adapter_ends_a_closing_reply_with_the_marker_piece() -> None:
    llm = ScriptedLLM([END_CALL, "Thank you. Goodbye!"])

    pieces = list(InterviewerDMM(Interviewer(llm)).act_stream([], START))

    assert pieces == ["Thank you.", "Goodbye!", END_MARKER]


def test_reply_still_fits_until_the_candidate_says_something_new() -> None:
    llm = ScriptedLLM(["One. Two. Three."])
    asked: Interview = {
        "position": "Data Scientist",
        "transcript": [
            {"speaker": "interviewer", "text": "Tell me about yourself."},
            {"speaker": "candidate", "text": "I like pandas."},
        ],
    }
    reply = InterviewerDMM(Interviewer(llm)).act_stream([], asked)
    assert next(reply) == "One."

    own_sentence: Interview = {
        **asked,
        "transcript": [*asked["transcript"], {"speaker": "interviewer", "text": "One."}],
    }
    candidate_spoke: Interview = {
        **own_sentence,
        "transcript": [*own_sentence["transcript"], {"speaker": "candidate", "text": "Wait!"}],
    }
    silent: Interview = {
        **own_sentence,
        "transcript": [*own_sentence["transcript"], {"speaker": "note", "text": "The candidate is silent."}],
    }
    assert reply.observe(own_sentence)
    assert not reply.observe(silent)
    assert not reply.observe(candidate_spoke)


class _KeywordSR:
    """A stand-in SR: `say goodbye` binds once the candidate asks to stop."""

    @property
    def theory(self) -> None:
        return None

    def infer(self, observation: Interview) -> list[str]:
        said = " ".join(t["text"] for t in observation["transcript"] if t["speaker"] == "candidate")
        return ["Thank the candidate and say goodbye now."] if "stop" in said.lower() else []


def _wrapped(llm: ScriptedLLM) -> tuple[Any, SqliteSession]:
    store = SqliteSession(":memory:")
    grace = GRACE(
        symbolic_reasoning=build_sr(_KeywordSR, feedback=False),
        dmm=build_dmm(InterviewerDMM, interviewer=Interviewer(llm)),
        guard=None,
        store=store,
    )
    return grace, store


def test_adapted_interviewer_is_a_streaming_dmm() -> None:
    grace, _ = _wrapped(ScriptedLLM(["Hello. Who are you?"]))

    assert grace.streams
    assert list(grace.stream_action(START)) == ["Hello.", "Who are you?"]


def test_changed_requirement_cuts_the_reply_and_binds_the_next() -> None:
    llm = ScriptedLLM(["Great. Next question: why pandas? Take your time.", END_CALL, "Thank you, goodbye!"])
    grace, store = _wrapped(llm)
    asked: Interview = {
        "position": "Data Scientist",
        "transcript": [{"speaker": "candidate", "text": "I like pandas."}],
    }
    stream = grace.stream_action(asked)
    assert next(stream) == "Great."

    wants_out: Interview = {
        **asked,
        "transcript": [
            *asked["transcript"],
            {"speaker": "interviewer", "text": "Great."},
            {"speaker": "candidate", "text": "Sorry, I need to stop here."},
        ],
    }
    result = stream.observe(wants_out)

    assert result.verdict == "requirements_changed"
    assert list(stream) == []  # the rest of the first reply is never handed over
    assert llm.streams_closed == 1
    assert list(result.successor) == ["Thank you, goodbye!", END_MARKER]
    assert "- Thank the candidate and say goodbye now." in llm.calls[1][0]["content"]
    kinds = [row["payload"]["kind"] for row in store.history("dmm")]
    assert kinds == [
        "action_started",
        "piece",
        "action_cancelled",
        "action_started",
        "piece",
        "piece",
    ]


def test_new_candidate_turn_restarts_the_reply_under_the_same_requirements() -> None:
    llm = ScriptedLLM(["Great. Next question: why pandas?", "Sure, go ahead."])
    grace, _ = _wrapped(llm)
    asked: Interview = {
        "position": "Data Scientist",
        "transcript": [{"speaker": "candidate", "text": "I like pandas."}],
    }
    stream = grace.stream_action(asked)
    assert next(stream) == "Great."

    interrupted: Interview = {
        **asked,
        "transcript": [*asked["transcript"], {"speaker": "candidate", "text": "Can I add something?"}],
    }
    result = stream.observe(interrupted)

    assert result.verdict == "dmm"
    assert result.successor.rules == stream.rules == []
    assert list(result.successor) == ["Sure, go ahead."]
