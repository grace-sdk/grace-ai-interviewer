# AI interviewer

A spoken AI job interviewer, built on the [GRACE SDK](https://github.com/grace-sdk/grace) and its viewer [`grace-hai`](https://github.com/grace-sdk/grace-hai). You are the candidate and talk to it in your
browser: it asks its questions one per turn, reacts to the answers with
follow-ups, answers the candidate's own questions (also the dumb ones), stops
talking when it is interrupted, and closes with a written assessment.

It comes in two versions:

| Version | Where | What decides the next reply |
|---|---|---|
| Standalone | [standalone/](ai_interviewer/standalone/) | Pipecat's LLM stage, in a plain Pipecat voice pipeline |
| GRACE | [ai_interviewer/](ai_interviewer/) | GRACE, in the place of that LLM stage, with the interviewer in the DMM slot |

Everything else — hearing, turn-taking, speaking, interruption, silence
handling, the report — is the same in both.

![The GRACE interviewer: the same Pipecat adapters as in the standalone version, with the GRACE stage in the place of the LLM stage; it turns the conversation context into an observation for the wrapped agent, where the symbolic-reasoning module infers the requirements and the interviewer, in the DMM slot, replies sentence by sentence](docs/assets/grace_sdk_ai_interviewer.svg)

The GRACE version: Pipecat hears and speaks (right), GRACE decides (left),
and the GRACE stage in between turns the conversation into an observation and
the action back into text.

## How it works

GRACE sits where a plain voice pipeline has its LLM stage. Each time a reply
is due, the conversation so far becomes the observation; the symbolic-reasoning
module infers from the theory in [theory.json](ai_interviewer/theory.json)
what is binding (it contains five reasons, one per label of a small toxicity
classifier that runs on this machine: a toxic, obscene, insulting, threatening
or hateful utterance is a reason for ending the interview with a fixed
sentence); the interviewer, in
the DMM slot, replies sentence by sentence as the action; and every step is
written to the record the viewer shows. Hearing and speaking stay Pipecat's.
[docs/how-it-works.md](docs/how-it-works.md) goes through the files, the
observation, an action in progress and the symbolic-reasoning module.

![The GRACE viewer after a reasoning step: above, the inference graph with the theory's five reasons pointing at "end the interview" and "the utterance is toxic" lit as the one that held; below, the conversation — the interviewer's greeting, the candidate's "Shut up and let me talk.", and the closing sentence the theory mandates](docs/assets/grace_viewer_interview_ended.png)

A reason firing, as the viewer shows it: the candidate's "Shut up and let me
talk." is scored toxic by the classifier, so the premise "the utterance is
toxic" holds, its reason is binding (lit in the inference graph above), and
the theory's sentence ends the interview.

There is no guard. A guard checks the action the DMM chose against what the
theory made binding, which is needed when the DMM is free to deliberate under
a requirement and might get it wrong. Here that freedom never exists: every
reason mandates its action outright (ending the interview with a pre-written
text), which GRACE executes itself without asking the LLM. Rule-based
execution leaves nothing to deliberate, and so nothing to watch.

## Install

Python 3.11 or newer and git (two dependencies are installed from GitHub).
In a fresh virtual environment:

```bash
git clone https://github.com/grace-sdk/grace-ai-interviewer
cd grace-ai-interviewer
python -m venv .venv && source .venv/bin/activate   # or a conda env
pip install -e .
```

## Run

The candidate answers either by speaking or by typing:

```bash
python ai_interviewer/bot.py --input voice --position "Data Scientist" --skills "Python, statistics"
python ai_interviewer/bot.py --input text  --position "Data Scientist" --skills "Python, statistics"
```

With `--input voice` (the default) the candidate speaks into the microphone
and speech recognition turns it into text. With `--input text` the candidate
types the answers in a text field under the conversation (Enter sends; sending
while the interviewer talks interrupts it), no microphone is needed, and the
silence prompts come after two minutes instead of twenty seconds. In both
modes the interviewer's replies are spoken, so the machine needs sound output.
For a demo, `--input text` is the safer choice: it avoids microphone permission
issues on a projector machine.

In both modes the GRACE viewer opens in the browser (<http://127.0.0.1:8050>).
Its upper part shows the interviewer's reasoning for every reply; the panel
below it is the call: press **Connect** there (and, with voice input, allow
the microphone). The interviewer greets you and starts. When the interview is
over, the transcript and a written assessment are printed in the terminal.

The call panel shows the interviewer's voice (and its video, if a pipeline
sends one), the conversation, the connection status, the microphone and
speaker, and the session. In the conversation, the part of a reply that has
not been spoken (yet) is dimmed. Every call is one run in GRACE's record
(`db/interviews.db`); earlier calls are under **Runs & Review**.

With `--no-viewer` nothing is opened; then press **Connect** in Pipecat's own
playground at <http://localhost:7860/client>, which the interviewer serves in
either case.

It needs the LLM's credentials (environment or `.env`, see
[.env.example](.env.example)): by default the LLM is `openai:gpt-6-luna`,
which needs an `OPENAI_API_KEY`. Only the LLM is called over the network;
speech recognition, the voice and the toxicity classifier run on this machine.
The first run downloads their models, about 2 GB in all (the classifier's: see
[ai_interviewer/models/README.md](ai_interviewer/models/README.md)).

| Option | Default | Meaning |
|---|---|---|
| `--position` | Junior Software Engineer | the job the interview is for |
| `--skills` | none | required skills, comma-separated; the questions are tailored to them |
| `--questions` | 5 | number of interview questions (follow-ups are extra) |
| `--input` | `voice` | how the candidate answers: `voice` (speaking) or `text` (typing in the browser page) |
| `--whisper-model` | `mlx-community/whisper-medium-mlx` on Apple Silicon, `Systran/faster-distil-whisper-medium.en` elsewhere | speech-recognition model |
| `--voice` | `af_heart` | Kokoro voice |
| `--report FILE` | off | also save transcript and assessment to a file |
| `--toxicity-model DIR` | `ai_interviewer/models/toxic-bert` | folder with the toxicity classifier's files, see [models/README.md](ai_interviewer/models/README.md) |
| `--audit FILE` | `db/interviews.db` | database file of GRACE's record, which the viewer reads |
| `--viewer-port` | 8050 | port of the GRACE viewer |
| `--no-viewer` | off | do not open the GRACE viewer |

The last four options exist in the GRACE version only.

`INTERVIEWER_MODEL` names the LLM as `<provider>:<model>` (default
`openai:gpt-6-luna`), the convention of the GRACE SDK's examples:
`anthropic:claude-sonnet-4-5` with an `ANTHROPIC_API_KEY`, `ollama_chat:llama3.1`
on this machine, and so on. The LLM is called through
[LiteLLM](https://docs.litellm.ai/docs/providers), so its provider names and
list apply; credentials stay in the provider's own variables.
`INTERVIEWER_BASE_URL` points at another server: a local one that speaks the
OpenAI API (vLLM, LM Studio, llama.cpp) is `openai:<model>` with its URL.

### Reviewing past interviews

```bash
python ai_interviewer/review.py
```

opens the GRACE viewer on the record without starting an interview, read-only:
the earlier calls are under **Runs & Review**. `--audit FILE` picks another
record file, `--viewer-port` another port.

## The software without GRACE

![The standalone interviewer: the candidate's speech passes through Pipecat's perception adapter into the conversation context, the LLM stage turns the context into a request to the LLM and its streamed reply into text, and Pipecat's output adapter speaks it](docs/assets/ai_interviewer_standalone.svg)

This is the interviewer as a piece of software on its own: a standard
[Pipecat](https://docs.pipecat.ai) voice pipeline whose LLM stage sends the
conversation to the LLM with the interviewer's instructions. It is shown here
for one reason — to make visible where GRACE goes. Compare it with the
diagram at the top of this page: everything around the LLM stage is the same,
and the LLM stage is the one box that GRACE replaces. The version itself lives in
[standalone/](ai_interviewer/standalone/), with its own README. To run it:

```bash
pip install -r ai_interviewer/standalone/requirements.txt
python ai_interviewer/standalone/bot.py --position "Data Scientist" --skills "Python, statistics"
```

Open <http://localhost:7860/client>, press **Connect** and allow the
microphone. Its LLM stage is Pipecat's OpenAI service, so it needs an
`OPENAI_API_KEY`, and its `INTERVIEWER_MODEL` is a bare model name (default
`gpt-6-luna`). It downloads the same speech models as the GRACE version; it
has no toxicity classifier.
