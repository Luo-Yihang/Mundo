"""When the refinement stops: a review accepts the scene, nothing it lists can be acted on, or a budget is used."""


def actionable_issues(review):
    """The issues of a review that another editing session could correct."""
    return [i for i in review["issues"] if i["severity"] in ("blocking", "minor")]


def stopping_reason(
    review, *, edited, calls, max_actions, elapsed, max_seconds, stagnant, patience, sessions, max_sessions
):
    """Why the refinement ends after this review, or None when another editing session follows.

    edited: whether the time budget left room for an editing session before the review; stagnant: editing sessions in
    a row that left the objects as they were."""
    if review.get("review_unavailable"):
        return "agent_unavailable"
    if not edited:
        return "time_budget"
    if review["status"] == "accepted":
        return "accepted"
    if not actionable_issues(review):
        return "insufficient_evidence"
    if calls >= max_actions:
        return "action_budget"
    if elapsed >= max_seconds:
        return "time_budget"
    if stagnant >= patience:
        return "no_geometry_progress"
    if sessions >= max_sessions:
        return "session_budget"
    return None
