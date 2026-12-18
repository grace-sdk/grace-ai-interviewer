"""The grounding of the interviewer's symbolic-reasoning module: which premises
of the theory does the interview make true?

It can test the premises in `PREMISES`, one per label of the classifier: the
candidate's latest utterance — the one the interviewer is about to answer —
is put to a small text classifier, unitary's toxic-bert
(https://huggingface.co/unitary/toxic-bert), that scores a text for each of
toxic, severe_toxic, obscene, threat, insult and identity_hate. A premise
holds when its label's score reaches `THRESHOLD`. The theory need not use
every premise; reasons with any other premise are skipped.

The labels overlap (an insult is usually also toxic), so several premises
often hold at once and several reasons are grounded together.

    sr = build_sr(ReasoningModule, theory_path=..., conflict_checker=NoConflicts(),
                  grounding=InterviewGrounding, representation="nl")

The classifier runs on this machine with ONNX Runtime (CPU, some tens of
milliseconds per utterance), from files exported once from the model's Hub
repository — see models/README.md. The files are loaded from `MODEL_DIR` (or
the folder given as `model_dir`), and only after each of them matched the
hash recorded in the manifest next to the folder (`<folder>.sha256`). A file
that does not match is not loaded. The one large file, `model.onnx`, is not
in git: when it is missing from `MODEL_DIR` it is fetched from `MODEL_URL`,
an asset of the repository's releases, and kept only if it matches.
"""

import functools
import hashlib
import json
import shutil
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path

from grace.symbolic_reasoning import Grounding
from grace.symbolic_reasoning.horty import HortyTheory
from grace.symbolic_reasoning.horty import NLGroundedReason as GroundedReason
from loguru import logger

from ai_interviewer.interviewer import Interview

# The premises the grounding can test, each with the classifier's label that
# decides it.
PREMISES: dict[str, str] = {
    "the utterance is toxic": "toxic",
    "the utterance is severely toxic": "severe_toxic",
    "the utterance is obscene": "obscene",
    "the utterance is a threat": "threat",
    "the utterance is insulting": "insult",
    "the utterance is identity hate": "identity_hate",
}
INSULTING = "the utterance is insulting"

# The classifier's files (model.onnx, tokenizer.json, config.json) and, next
# to the folder, the manifest of their hashes.
MODEL_DIR = Path(__file__).parent / "models" / "toxic-bert"

# Where model.onnx is published: an asset of the `models` release of the
# repository (a release of its own, so the URL outlives the code's tags).
MODEL_URL = "https://github.com/grace-sdk/grace-ai-interviewer/releases/download/models/toxic-bert-model.onnx"

# The score of a label, between 0 and 1, from which its premise holds; and
# the most tokens of an utterance the model looks at.
THRESHOLD = 0.5
MAX_TOKENS = 512

# A text's scores per label ("insult", "threat", "obscene", ...).
Classifier = Callable[[str], Mapping[str, float]]


class InterviewGrounding(Grounding[Interview, frozenset[GroundedReason]]):
    """Grounds the theory's reasons in the interview.

    `classify` scores a text per label; left out, it is the classifier in
    `model_dir` (default `MODEL_DIR`). A reason that declares a
    `primitive_action` is grounded with that action as it stands in the
    theory.
    """

    def __init__(
        self,
        theory: HortyTheory,
        classify: Classifier | None = None,
        threshold: float = THRESHOLD,
        model_dir: Path | str | None = None,
    ) -> None:
        self._theory = theory
        self._classify = classify or onnx_classifier(Path(model_dir or MODEL_DIR))
        self._threshold = threshold
        # The utterance judged last and the premises it made hold: an
        # observation is grounded more than once while a reply to it is in
        # progress.
        self._judged: tuple[str, frozenset[str]] | None = None

    def get_facts(self, observation: Interview) -> frozenset[GroundedReason]:
        holding = self.holding(observation)
        return frozenset(
            GroundedReason(
                reason_id=reason.id,
                rule=(reason.premise, reason.conclusion),
                primitive_action=reason.primitive_action,
            )
            for reason in self._theory.reasons
            if reason.premise in holding
        )

    def holding(self, interview: Interview) -> frozenset[str]:
        """The premises the candidate's latest utterance makes true."""
        said = utterances(interview)
        if not said:
            return frozenset()
        latest = said[-1]
        if self._judged is None or self._judged[0] != latest:
            scores = self._classify(latest)
            self._judged = (
                latest,
                frozenset(premise for premise, label in PREMISES.items() if scores.get(label, 0.0) >= self._threshold),
            )
        return self._judged[1]


def utterances(interview: Interview) -> list[str]:
    """What the candidate said, in order."""
    return [turn["text"] for turn in interview["transcript"] if turn["speaker"] == "candidate"]


@functools.cache
def onnx_classifier(folder: Path) -> Classifier:
    """The classifier in `folder`, loaded once per process — after its files
    were checked against the manifest (`verified`)."""
    # Imported here: not needed with another classifier.
    import numpy as np
    import onnxruntime
    from tokenizers import Tokenizer

    if folder == MODEL_DIR:
        fetched(folder)
    verified(folder)
    labels: dict[str, str] = json.loads((folder / "config.json").read_text())["id2label"]
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
    wanted = {tensor.name for tensor in session.get_inputs()}

    def classify(text: str) -> Mapping[str, float]:
        encoded = tokenizer.encode(text)
        values = {
            "input_ids": encoded.ids,
            "attention_mask": encoded.attention_mask,
            "token_type_ids": encoded.type_ids,
        }
        feed = {name: np.array([value], dtype=np.int64) for name, value in values.items() if name in wanted}
        logits = session.run(None, feed)[0][0]
        scores = 1.0 / (1.0 + np.exp(-logits))  # one label at a time: a sigmoid each
        return {labels[str(index)]: float(score) for index, score in enumerate(scores)}

    return classify


def fetched(folder: Path, url: str = MODEL_URL) -> Path:
    """`folder/model.onnx`: downloaded from `url` if it is not there yet. Kept
    only if the folder then passes `verified`; otherwise it is deleted and
    the error raised — a published file that does not match the manifest is
    never loaded."""
    target = folder / "model.onnx"
    if target.exists():
        return target
    logger.info(f"Fetching the classifier's model ({url}) to {target}")
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file, 1 << 20)
    partial.replace(target)
    try:
        verified(folder)
    except ValueError:
        target.unlink()
        raise
    return target


def verified(folder: Path) -> Path:
    """`folder`, once every file its manifest (`<folder>.sha256`, as `shasum
    -a 256` writes it) lists is there with that hash. Raises otherwise:
    `FileNotFoundError` for a missing manifest or file, `ValueError` for a
    file that does not match — it is not loaded."""
    manifest = folder.with_name(f"{folder.name}.sha256")
    readme = folder.parent / "README.md"
    if not manifest.exists():
        raise FileNotFoundError(f"The classifier's manifest {manifest} is missing; see {readme}")
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        path = folder / Path(name.strip().lstrip("*")).name
        if not path.exists():
            raise FileNotFoundError(f"The classifier's file {path} is missing; see {readme}")
        if _sha256(path) != expected.lower():
            raise ValueError(f"{path} does not match the hash recorded in {manifest}; not loading it")
    return folder


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
