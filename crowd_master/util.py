"""Small formatting helpers shared by the HUD, the reports and the console.
"""


def fmt_metric(value) -> str:
    """A report figure, or "off" for one whose component did not run (None)."""
    return "off" if value is None else f"{value:.2f}"
