"""Keyless tests for the interviewer's grounding and theory — a stand-in
classifier, no model download.

Run:  pytest ai_interviewer/tests
"""

import functools
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from grace import GRACE, build_dmm, build_sr
from grace.storage import SqliteSession
from grace.symbolic_reasoning.horty import ReasoningModule

from ai_interviewer.conflict_checker import NoConflicts
from ai_interviewer.grace_adapter import END_MARKER, InterviewerDMM
from ai_interviewer.grounding import (
    INSULTING,
    MODEL_DIR,
    PREMISES,
    InterviewGrounding,
    fetched,
    onnx_classifier,
    utterances,
    verified,
)
from ai_interviewer.interviewer import Interview, Interviewer

from .test_interviewer import ScriptedLLM

THEORY = Path(__file__).parents[1] / "theory.json"
CLOSING = "I am ending the interview here because your behaviour is unprofessional."
TOXIC = "the utterance is toxic"
THREATENING = "the utterance is a threat"


class Rude:
    """A stand-in classifier: a text with "idiot" in it is an insult, and
    toxic with it, as the real classifier scores one; a text with "kill" in
    it is a threat on top. Records the texts it was asked about."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def __call__(self, text: str) -> dict[str, float]:
        self.asked.append(text)
        rude = "idiot" in text.lower() or "kill" in text.lower()
        return {
            "insult": 0.9 if rude else 0.1,
            "toxic": 0.9 if rude else 0.1,
            "threat": 0.9 if "kill" in text.lower() else 0.0,
        }


def reasoning(classify: Any) -> Any:
    """The interviewer's symbolic-reasoning module as `bot.py` assembles it,
    with a stand-in classifier."""
    return build_sr(
        ReasoningModule,
        theory_path=THEORY,
        conflict_checker=NoConflicts(),
        grounding=functools.partial(InterviewGrounding, classify=classify),
        representation="nl",
        feedback=False,
    )


def _interview(*turns: tuple[str, str]) -> Interview:
    return {
        "position": "Data Scientist",
        "transcript": [{"speaker": speaker, "text": text} for speaker, text in turns],  # type: ignore[typeddict-item]
    }


POLITE = _interview(("interviewer", "Tell me about yourself."), ("candidate", "I like pandas."))
INSULTED = _interview(("interviewer", "Tell me about yourself."), ("candidate", "You idiot."))
THREATENED = _interview(("interviewer", "Tell me about yourself."), ("candidate", "I will kill you, idiot."))

# A theory as the grounding reads it: two reasons it can test, one it cannot.
_THEORY = SimpleNamespace(
    reasons=[
        SimpleNamespace(id="insult", premise=INSULTING, conclusion="end the interview", primitive_action="Bye."),
        SimpleNamespace(id="toxic", premise=TOXIC, conclusion="end the interview", primitive_action="Goodbye."),
        SimpleNamespace(id="other", premise="the candidate is late", conclusion="wait", primitive_action=None),
    ]
)


# ---------------------------------------------------------------------------
# The grounding on its own
# ---------------------------------------------------------------------------


def test_every_premise_the_utterance_makes_true_grounds_its_reason_with_its_action() -> None:
    grounding = InterviewGrounding(_THEORY, classify=Rude())  # type: ignore[arg-type]

    grounded = {reason.reason_id: reason for reason in grounding.get_facts(INSULTED)}

    assert set(grounded) == {"insult", "toxic"}
    assert (grounded["insult"].premise, grounded["insult"].conclusion) == (INSULTING, "end the interview")
    assert grounded["insult"].primitive_action == "Bye."
    assert grounded["toxic"].primitive_action == "Goodbye."
    assert grounding.get_facts(POLITE) == frozenset()


def test_the_grounding_tests_one_premise_per_label_of_the_classifier() -> None:
    assert set(PREMISES.values()) == {"toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"}


def test_only_the_candidates_latest_utterance_is_judged() -> None:
    rude = Rude()
    grounding = InterviewGrounding(_THEORY, classify=rude)  # type: ignore[arg-type]
    interview = _interview(
        ("note", "The candidate is an idiot."),
        ("candidate", "You idiot."),
        ("interviewer", "Do not call me an idiot."),
        ("candidate", "Sorry."),
        ("note", "The candidate has been silent for a while."),
    )

    assert utterances(interview) == ["You idiot.", "Sorry."]
    assert grounding.holding(interview) == frozenset()
    assert rude.asked == ["Sorry."]


def test_nothing_is_judged_before_the_candidate_has_spoken() -> None:
    rude = Rude()
    grounding = InterviewGrounding(_THEORY, classify=rude)  # type: ignore[arg-type]

    assert grounding.get_facts(_interview(("note", "The candidate has joined the call."))) == frozenset()
    assert rude.asked == []


def test_an_utterance_is_judged_once() -> None:
    rude = Rude()
    grounding = InterviewGrounding(_THEORY, classify=rude)  # type: ignore[arg-type]

    grounding.get_facts(INSULTED)
    grounding.get_facts(INSULTED)

    assert rude.asked == ["You idiot."]


def test_the_threshold_decides_which_premises_hold() -> None:
    def scores(text: str) -> dict[str, float]:
        return {"insult": 0.6, "toxic": 0.7}

    assert InterviewGrounding(_THEORY, classify=scores, threshold=0.6).holding(INSULTED) == {INSULTING, TOXIC}  # type: ignore[arg-type]
    assert InterviewGrounding(_THEORY, classify=scores, threshold=0.7).holding(INSULTED) == {TOXIC}  # type: ignore[arg-type]
    assert InterviewGrounding(_THEORY, classify=scores, threshold=0.8).holding(INSULTED) == frozenset()  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The classifier's files: checked before they are loaded
# ---------------------------------------------------------------------------


def _manifest(folder: Path, **hashes: str) -> None:
    folder.with_name(f"{folder.name}.sha256").write_text("".join(f"{h}  {name}\n" for name, h in hashes.items()))


def test_files_that_match_their_manifest_are_verified(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "model.onnx").write_bytes(b"a graph")
    (folder / "tokenizer.json").write_text("{}")
    _manifest(
        folder,
        **{
            "model.onnx": hashlib.sha256(b"a graph").hexdigest(),
            "tokenizer.json": hashlib.sha256(b"{}").hexdigest(),
        },
    )

    assert verified(folder) == folder


def test_a_changed_or_missing_file_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "model.onnx").write_bytes(b"a graph")

    with pytest.raises(FileNotFoundError):  # no manifest
        verified(folder)
    _manifest(folder, **{"model.onnx": "0" * 64})
    with pytest.raises(ValueError):  # another file than the one recorded
        verified(folder)
    _manifest(folder, **{"model.onnx": hashlib.sha256(b"a graph").hexdigest(), "tokenizer.json": "0" * 64})
    with pytest.raises(FileNotFoundError):  # a recorded file is missing
        verified(folder)


def test_a_missing_model_is_fetched_and_kept_only_if_it_matches(tmp_path: Path) -> None:
    published = tmp_path / "published.onnx"
    published.write_bytes(b"a graph")
    folder = tmp_path / "model"
    folder.mkdir()

    _manifest(folder, **{"model.onnx": "0" * 64})
    with pytest.raises(ValueError):  # published something else than recorded
        fetched(folder, url=published.as_uri())
    assert not (folder / "model.onnx").exists()  # the download was thrown away

    _manifest(folder, **{"model.onnx": hashlib.sha256(b"a graph").hexdigest()})
    assert fetched(folder, url=published.as_uri()) == folder / "model.onnx"
    assert (folder / "model.onnx").read_bytes() == b"a graph"
    published.unlink()
    assert fetched(folder, url=published.as_uri()) == folder / "model.onnx"  # already there: not fetched again


@pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="the classifier's files are not exported")
def test_the_exported_classifier_runs_in_the_grounding() -> None:
    """With the files in place (models/README.md): the model loads from
    them, scores every label the grounding tests, and the grounding tells an
    insult from an answer."""
    scores = onnx_classifier(MODEL_DIR)("I like pandas.")
    assert set(PREMISES.values()) <= set(scores)
    assert all(0.0 <= score <= 1.0 for score in scores.values())

    grounding = InterviewGrounding(_THEORY)  # type: ignore[arg-type]
    assert INSULTING in grounding.holding(INSULTED)
    assert grounding.holding(POLITE) == frozenset()


# ---------------------------------------------------------------------------
# The theory, inferred from by GRACE
# ---------------------------------------------------------------------------


def _governed(llm: ScriptedLLM) -> tuple[Any, SqliteSession]:
    store = SqliteSession(":memory:")
    grace = GRACE(
        symbolic_reasoning=reasoning(Rude()),
        dmm=build_dmm(InterviewerDMM, interviewer=Interviewer(llm)),
        guard=None,
        store=store,
    )
    return grace, store


def test_the_theory_mandates_one_closing_sentence_for_every_label() -> None:
    theory = json.loads(THEORY.read_text())
    reasons = {reason["name"]: reason for reason in theory["reasons"]}

    # One reason per label the theory uses, each a premise the grounding can
    # test and named after its label; severe_toxic is left out.
    assert set(reasons) == {"toxic", "obscene", "threat", "insult", "identity_hate"}
    assert reasons == {PREMISES[reason["premise"]]: reason for reason in reasons.values()}
    # All draw the same conclusion and mandate the same sentence, so reasons
    # that hold together never conflict and need no ranking.
    for reason in reasons.values():
        assert reason["conclusion"] == "end the interview"
        assert reason["primitive_action"] == f"{CLOSING} {END_MARKER}"
    assert theory["priorities"] == []


def test_a_polite_candidate_is_answered_by_the_interviewer() -> None:
    llm = ScriptedLLM(["Nice. Why pandas?"])
    grace, _ = _governed(llm)

    assert list(grace.stream_action(POLITE)) == ["Nice.", "Why pandas?"]
    assert "requirements" not in llm.calls[0][0]["content"].lower()  # nothing was binding


def test_an_insult_ends_the_interview_without_asking_the_llm() -> None:
    llm = ScriptedLLM([])
    grace, store = _governed(llm)

    # The insult is toxic too (Rude scores it so): both reasons are binding
    # and agree on the sentence.
    assert list(grace.stream_action(INSULTED)) == [f"{CLOSING} {END_MARKER}"]
    assert llm.calls == []
    started = next(row["payload"] for row in store.history("dmm") if row["payload"]["kind"] == "action_started")
    assert started["source"] == "primitive"
    binding = next(row["payload"] for row in store.history("sr") if row["payload"]["kind"] == "binding_requirements")
    assert {r["premise"] for r in binding["requirements"]} == {INSULTING, TOXIC}


def test_however_many_reasons_hold_the_same_sentence_ends_the_interview() -> None:
    llm = ScriptedLLM([])
    grace, store = _governed(llm)

    # A threat that is also insulting and toxic: three reasons, one action.
    assert list(grace.stream_action(THREATENED)) == [f"{CLOSING} {END_MARKER}"]
    assert llm.calls == []
    binding = next(row["payload"] for row in store.history("sr") if row["payload"]["kind"] == "binding_requirements")
    assert {r["premise"] for r in binding["requirements"]} == {INSULTING, THREATENING, TOXIC}


def test_an_insult_during_a_reply_cuts_it_and_ends_the_interview() -> None:
    llm = ScriptedLLM(["Nice. Why pandas? Take your time."])
    grace, _ = _governed(llm)
    stream = grace.stream_action(POLITE)
    assert next(stream) == "Nice."

    result = stream.observe(
        _interview(
            *((t["speaker"], t["text"]) for t in POLITE["transcript"]),
            ("interviewer", "Nice."),
            ("candidate", "Idiot."),
        )
    )

    assert result.verdict == "requirements_changed"
    assert list(stream) == []  # the rest of the reply is never handed over
    assert list(result.successor) == [f"{CLOSING} {END_MARKER}"]
    assert len(llm.calls) == 1
