# Standalone AI interviewer

A spoken AI job interviewer built as a standard [Pipecat](https://docs.pipecat.ai)
voice pipeline. You are the candidate and talk to it in your browser. It is
self-contained: it does not use the GRACE SDK or the hand-built interviewer in
the parent folder.

## Run

```bash
pip install -r ai_interviewer/standalone/requirements.txt
python ai_interviewer/standalone/bot.py --position "Data Scientist" --skills "Python, statistics"
```

Open <http://localhost:7860/client>, press **Connect** and allow the
microphone. The interviewer greets you and starts. When the interview is over,
the transcript and a written assessment are printed in the terminal.

Needs an `OPENAI_API_KEY` (environment or `.env`). Speech recognition and the
voice run locally; only the LLM is called over the network. Speech recognition
uses the fastest hardware the machine has: on a Mac with Apple Silicon the
Apple GPU (MLX Whisper `medium`); elsewhere an NVIDIA GPU or, without one, the
CPU (faster-whisper with the English-only `distil-medium.en`). The first run
downloads the speech models (Whisper, about 1.5 GB on Apple Silicon and 0.8 GB
elsewhere, and Kokoro, about 340 MB).

| Option | Default | Meaning |
|---|---|---|
| `--position` | Junior Software Engineer | the job the interview is for |
| `--skills` | none | required skills, comma-separated; the questions are tailored to them |
| `--questions` | 5 | number of interview questions (follow-ups are extra) |
| `--input` | `voice` | how the candidate answers: `voice` (speaking) or `text` (typing in the browser page; no speech recognition runs, the silence prompts come after two minutes) |
| `--whisper-model` | `mlx-community/whisper-medium-mlx` on Apple Silicon, `Systran/faster-distil-whisper-medium.en` elsewhere | speech-recognition model |
| `--voice` | `af_heart` | Kokoro voice |
| `--report FILE` | off | also save transcript and assessment to a file |

`INTERVIEWER_MODEL` (default `gpt-6-luna`) and `INTERVIEWER_BASE_URL` select
another model or any OpenAI-compatible server.

## How it works

![The standalone interviewer: the candidate's speech passes through Pipecat's perception adapter into the conversation context, the LLM stage turns the context into a request to the LLM and its streamed reply into text, and Pipecat's output adapter speaks it](../../docs/assets/ai_interviewer_standalone.svg)

```
browser microphone -> Whisper -> conversation context -> LLM -> Kokoro -> browser speaker
```

| File | Role |
|---|---|
| [bot.py](bot.py) | The pipeline and its events: start of the interview, the `end_interview` function, a silent candidate, the final report. |
| [interview.py](interview.py) | What makes it an interviewer: the instructions, the transcript, the assessment request. No audio, no pipeline. |
| [test_interview.py](test_interview.py) | Tests for `interview.py`: `pytest ai_interviewer/standalone` |

Pipecat provides the conversation mechanics:

- **Turn-taking**: it detects when you start and stop speaking and decides
  when your turn is over.
- **Interruption**: when you speak while the interviewer talks, its voice
  stops and the reply in progress is dropped.
- **What was said**: the conversation keeps only the sentences that were
  actually spoken. A sentence cut off by an interruption is left out.
- **Silence**: after 20 seconds in which nobody speaks, the interviewer asks
  whether you need more time; after the third silence it closes the interview.
- **Ending**: the LLM calls the `end_interview` function, says goodbye, and
  the pipeline shuts down.

The browser page is Pipecat's ready-made client, served by this process. Audio
travels directly between the browser and the process (peer-to-peer WebRTC) —
no call service is involved.
