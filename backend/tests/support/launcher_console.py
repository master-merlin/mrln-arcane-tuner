"""What the restart launcher's heartbeat looks like on the console.

Shared by the subprocess tests (``test_restart_launcher.py``) and the virtual
clock tests (``test_restart_launcher_heartbeat.py``), so both count the same
lines.
"""

from __future__ import annotations

#: The text every heartbeat line carries.
STILL_STARTING = "still starting"


def beats(text: str) -> list[str]:
    """The heartbeat lines in *text*, in order."""
    return [ln for ln in text.splitlines() if STILL_STARTING in ln]
