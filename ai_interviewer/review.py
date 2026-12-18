"""Review past interviews: the GRACE viewer on the record, without running
an interview.

Every call of `bot.py` is one run in GRACE's record (`db/interviews.db`, or
the file given to the bot as `--audit`). This opens that file in the viewer,
read-only, with the earlier calls under "Runs & Review" — each decision next
to the interview it was made on.

    python ai_interviewer/review.py
    python ai_interviewer/review.py --audit other.db --viewer-port 8051

The viewer runs in this process; Ctrl+C ends it.
"""

import argparse
from pathlib import Path

from grace_hai.viewer import main as viewer

# The bot's default record (`RECORD` in bot.py) — spelled out here so that
# reviewing does not import the voice pipeline.
RECORD = Path(__file__).parent / "db" / "interviews.db"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review past interviews in the GRACE viewer.")
    parser.add_argument("--audit", default=str(RECORD), help="database file of GRACE's record")
    parser.add_argument("--viewer-port", type=int, default=8050, help="port of the GRACE viewer")
    args = parser.parse_args()
    viewer([args.audit, "--port", str(args.viewer_port), "--observe-only"])
