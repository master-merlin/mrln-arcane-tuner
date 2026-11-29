"""The RADC controller: an opt-in closed loop that moves the training band table from
held-out per-band validation trends.

``observer`` sums training loss per noise band on the device; ``estimate``, ``constraints`` and
``controller`` are pure (no torch) and work on the validation band grid, so no module knows a
family's clock; ``log`` is the one reader and writer of the decision log.
"""
