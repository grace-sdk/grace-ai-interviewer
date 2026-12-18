"""Tests for the interviewer's instructions, transcript and assessment request.

Run:  pytest ai_interviewer/standalone
"""

from interview import (
    assessment_prompt,
    format_transcript,
    parse_skills,
    system_prompt,
    transcript,
)


def test_instructions_name_the_position_and_the_question_budget() -> None:
    prompt = system_prompt("Data Scientist", questions=3)

    assert "the position: Data Scientist." in prompt
    assert "ask 3 interview questions" in prompt
    assert "requires these skills" not in prompt
    assert "end_interview" in prompt


def test_instructions_list_the_required_skills() -> None:
    prompt = system_prompt("Data Scientist", ["Python", "statistics"])

    assert "The role requires these skills: Python, statistics." in prompt


def test_skills_are_parsed_from_the_command_line() -> None:
    assert parse_skills(" Python, statistics ,, SQL") == ["Python", "statistics", "SQL"]
    assert parse_skills("") == []


def test_transcript_keeps_only_what_was_said() -> None:
    messages = [
        {"role": "developer", "content": "The candidate has joined the call. Begin the interview."},
        {"role": "assistant", "content": "Hello, I am the AI interviewer."},
        {"role": "user", "content": [{"type": "text", "text": "Hi, I am Sam."}]},
        {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "end_interview"}}]},
        {"role": "tool", "tool_call_id": "1", "content": '{"ended": true}'},
        {"role": "assistant", "content": "  Thank you, goodbye.  "},
        {"role": "user", "content": ""},
    ]

    assert transcript(messages) == [
        ("interviewer", "Hello, I am the AI interviewer."),
        ("candidate", "Hi, I am Sam."),
        ("interviewer", "Thank you, goodbye."),
    ]


def test_assessment_request_carries_position_skills_and_transcript() -> None:
    turns = [("interviewer", "Tell me about yourself."), ("candidate", "I like pandas.")]

    prompt = assessment_prompt("Data Scientist", ["Python"], turns)

    assert "the position: Data Scientist." in prompt
    assert "Required skills: Python." in prompt
    assert "INTERVIEWER: Tell me about yourself.\nCANDIDATE: I like pandas." in prompt
    assert format_transcript(turns) in prompt
    assert "Required skills" not in assessment_prompt("Data Scientist", [], turns)
