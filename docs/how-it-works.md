# How the GRACE version works

![The GRACE interviewer: the same Pipecat adapters as in the standalone version, with the GRACE stage in the place of the LLM stage; it turns the conversation context into an observation for the wrapped agent, where the symbolic-reasoning module infers the requirements and the interviewer, in the DMM slot, replies sentence by sentence](assets/grace_sdk_ai_interviewer.svg)

```
browser microphone -> Whisper -> conversation context -> GRACE [SR -> interviewer] -> Kokoro -> browser speaker
```

The same pipeline with one stage replaced: where the standalone version has
Pipecat's LLM stage, this one has GRACE. GRACE wraps the reasoner only.
Hearing and speaking are Pipecat's stages on either side of it, unchanged.

| File | Role |
|---|---|
| [interviewer.py](../ai_interviewer/interviewer.py) | The interviewer: `Interviewer.reply(interview)` returns its next turn sentence by sentence. No audio, no pipeline, no GRACE, no state — the whole interview so far is passed in on every call. Also the instructions and the assessment request. |
| [llm.py](../ai_interviewer/llm.py) | The LLM behind the interviewer, at any provider: `INTERVIEWER_MODEL` names it as `<provider>:<model>`, called through LiteLLM. The interviewer itself sees only the small `ChatModel` interface. |
| [grace_adapter.py](../ai_interviewer/grace_adapter.py) | Connects the interviewer to GRACE: `InterviewerDMM`, a streaming DMM around it. |
| [grace_stage.py](../ai_interviewer/grace_stage.py) | Puts GRACE into the pipeline in the place of the LLM stage: conversation context in, the sentences of the action in progress out. |
| [theory.json](../ai_interviewer/theory.json) | The interviewer's norms: the reasons the symbolic-reasoning module infers from. |
| [grounding.py](../ai_interviewer/grounding.py) | Which premises of the theory does the interview make true? Judges the candidate's latest utterance with a toxicity classifier, one premise per label. |
| [models/](../ai_interviewer/models/) | The classifier's files (an ONNX graph, its tokenizer and label map) with the manifest of their hashes, and how they were exported. |
| [conflict_checker.py](../ai_interviewer/conflict_checker.py) | When two reasons of the theory conflict: never, they all mandate the same action. |
| [bot.py](../ai_interviewer/bot.py) | The pipeline and its events — `standalone/bot.py` with the LLM stage replaced. |
| [review.py](../ai_interviewer/review.py) | The viewer on the record, read-only, without running an interview. |
| [voice_panel/](../ai_interviewer/voice_panel/) | The call panel, a page this process serves at `/voice/` and the GRACE viewer embeds in the place of its environment panel (`launch_viewer(..., env_url=...)`). Plain HTML, CSS and JavaScript on Pipecat's JS client, which is vendored as one file. |
| [tests/](../ai_interviewer/tests/) | Keyless tests with a scripted LLM and a stand-in classifier, including the stage inside real Pipecat pipelines. `pytest ai_interviewer/tests` |
| [standalone/](../ai_interviewer/standalone/) | The same interviewer without GRACE: a plain Pipecat pipeline. |

## The observation

The observation GRACE decides on is the interview as the conversation context
holds it: the position, the required skills, and in order what was said and
what was noted for the interviewer ("the candidate has joined", "the candidate
has been silent for a while"). As long as nothing is binding, the interviewer
sends the LLM the same messages as the standalone version does. A typed answer
(`--input text`) enters the conversation context as a user message, exactly as
a transcribed one does, so the observation, the record and the assessment are
the same either way; [assets/grace_sdk_ai_interviewer_voice_vs_text.svg](assets/grace_sdk_ai_interviewer_voice_vs_text.svg)
shows the two pipelines one above the other.

Every observation is written to GRACE's record before GRACE decides on it,
in a readable form (`describe` in [grace_stage.py](../ai_interviewer/grace_stage.py)): the
position and skills, then the transcript, one line per turn. In the viewer,
**Runs & Review** shows each decision next to the interview it was made on.

## An action in progress

One reply of the interviewer is one GRACE action, delivered in pieces (its
sentences):

- **A reply is due** (the candidate's turn is over, or they have been silent
  for 20 seconds): the symbolic-reasoning module infers what is binding, and
  the interviewer starts its reply under those requirements.
- **The candidate interrupts**: Pipecat stops the voice. The action stays open
  until the candidate's turn has been transcribed; that newer observation is
  then forwarded to it. The symbolic-reasoning module infers again: if the
  requirements changed, that ends the action; otherwise the reply itself is
  asked whether it still fits, and a new candidate turn means it does not.
  Either way the next action starts under the inference just made.
- **The reply has been spoken to its end**: only then is the action complete.
- **The interview ends**: the LLM calls `end_interview` and says goodbye; the
  reply's last piece tells the stage to shut the pipeline down afterwards. An
  action the theory mandates ends the interview in the same way (see below).

The audit record (`--audit FILE`) shows each of these steps.

One thing the interviewer says is not a GRACE action: the fixed goodbye after
the third silence. The pipeline speaks it itself, as in the standalone
version, so it is not in the record.

## The symbolic-reasoning module

The interviewer's theory is read from [theory.json](../ai_interviewer/theory.json).
It holds five reasons, one per label of the classifier it uses (the sixth
label, `severe_toxic`, is left out), all mandating the
same closing sentence, "I am ending the interview here because your
behaviour is unprofessional.":

| Premise | Conclusion |
|---|---|
| the utterance is toxic | end the interview |
| the utterance is obscene | end the interview |
| the utterance is a threat | end the interview |
| the utterance is insulting | end the interview |
| the utterance is identity hate | end the interview |

Whether a premise holds is decided by the grounding
([grounding.py](../ai_interviewer/grounding.py)): the candidate's latest utterance — the one the
interviewer is about to answer — is scored per label by
[unitary/toxic-bert](https://huggingface.co/unitary/toxic-bert), a small text
classifier (the model behind Detoxify), which runs on this machine with ONNX
Runtime from files exported once and checked against their recorded hashes
before they are loaded ([models/README.md](../ai_interviewer/models/README.md)).
From a score of 0.5 a label's premise holds. The classifier scores the text
alone, not whom it is aimed at: a racist remark about anyone is identity hate.

The labels overlap — an insult is nearly always toxic too — so several
reasons are usually grounded at once. They never conflict: all draw the same
conclusion and mandate the same sentence, so the theory needs no priorities,
and the record shows every reason that held.

- **Nothing is binding** (the usual case): the interviewer replies under its
  own instructions alone.
- **The candidate is abusive**: every reason that holds is binding, and they
  mandate their one action. GRACE delivers the theory's sentence as the
  action; the LLM is not asked. The stage speaks the sentence and then shuts
  the pipeline down.
- **The abuse interrupts a reply**: the requirements have changed, so the
  open action ends and the mandated sentence is its successor.

A binding reason without a mandated action would reach the interviewer as an
instruction for that one reply (`InterviewerDMM` in
[grace_adapter.py](../ai_interviewer/grace_adapter.py)). There is no guard:
the theory has no such reason. Every reason it does have mandates its action,
which GRACE executes itself, so the LLM never acts under a requirement that
would need checking (see the README).
