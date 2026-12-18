"""When do two reasons of the interviewer's theory conflict?"""

from grace.symbolic_reasoning.horty import ConflictChecker
from grace.symbolic_reasoning.horty.logic.builder.base import Reason


class NoConflicts(ConflictChecker):
    """Never: every reason of the theory draws the same conclusion and
    mandates the same closing sentence, so however many hold at once they
    agree. (Two reasons that mandated different actions would conflict by
    the reasoning engine's own rule; the theory has none.)"""

    def conflicted(self, a: Reason, b: Reason) -> bool:
        return False
