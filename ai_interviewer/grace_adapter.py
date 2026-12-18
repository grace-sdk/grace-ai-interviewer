"""Connects the interviewer to GRACE — the only place where the two meet.

`Interviewer` knows nothing about GRACE; GRACE expects a DMM architecture.
`InterviewerDMM` is that architecture, a STREAMING one (see docs/guide.md,
"Two kinds of DMM"): `act_stream(rules, observation)` hands the binding rules
to the interviewer as instructions for the turn and returns its reply as an
action in progress — one sentence per piece.

    dmm = build_dmm(InterviewerDMM, interviewer=Interviewer(llm))
    grace = GRACE(symbolic_reasoning=sr, dmm=dmm, guard=None, store=db)
    stream = grace.stream_action(interview)

The observation is the interview itself (`interviewer.Interview`).
"""

from collections.abc import Generator, Sequence
from typing import Any

from ai_interviewer.interviewer import Interview, Interviewer, InterviewReply

# The last piece of a reply that closes the interview.
END_MARKER = "[END_INTERVIEW]"


class InterviewerDMM:
    """The interviewer in GRACE's DMM slot."""

    def __init__(self, interviewer: Interviewer) -> None:
        self._interviewer = interviewer

    def act_stream(self, rules: Sequence[Any], observation: Interview) -> "GovernedReply":
        # NL reasons carry their requirement in `.conclusion`.
        instructions = [str(getattr(rule, "conclusion", rule)) for rule in rules]
        return GovernedReply(self._interviewer.reply(observation, instructions), _news(observation))


class GovernedReply:
    """A reply as GRACE's action in progress: its pieces are the sentences;
    a reply that closes the interview ends with one extra piece, `END_MARKER`
    — a signal for the run loop, not to be spoken (a piece is all a run loop
    gets to see of an action)."""

    def __init__(self, reply: InterviewReply, news: int) -> None:
        self._reply = reply
        self._news = news
        self._pieces = self._with_end_marker()

    def __iter__(self) -> "GovernedReply":
        return self

    def __next__(self) -> str:
        return next(self._pieces)

    def observe(self, observation: Interview) -> bool:
        """Shown a newer observation while the reply is in progress: does the
        rest still fit? Yes — unless the candidate has said something new or
        something new was noted. (The interviewer's own delivered sentences
        are news to nobody.)"""
        return _news(observation) == self._news

    def close(self) -> None:
        self._pieces.close()
        self._reply.close()

    def _with_end_marker(self) -> Generator[str, None, None]:
        yield from self._reply
        if self._reply.ends_interview:
            yield END_MARKER


def _news(interview: Interview) -> int:
    """How many entries of the interview are not the interviewer's own."""
    return sum(turn["speaker"] != "interviewer" for turn in interview["transcript"])
