"""Hypothesis profiles: how many generated examples each property test runs.

Pick one with HYPOTHESIS_PROFILE, for example `HYPOTHESIS_PROFILE=quick uv run pytest`.
The default is Hypothesis' own (100 examples), which is what CI should run.
"""

import os

from hypothesis import settings

settings.register_profile("quick", max_examples=10)
settings.register_profile("thorough", max_examples=1000, deadline=None)

settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
