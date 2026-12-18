"""Hypothesis profiles: how many generated examples each property test runs.

Pick one with HYPOTHESIS_PROFILE, for example `HYPOTHESIS_PROFILE=quick uv run pytest`.
The default is Hypothesis' own (100 examples), which is what CI should run.
"""

import os

import warnings

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.errors import NonInteractiveExampleWarning

# Draw text once before any test runs. The first draw builds Hypothesis' table of
# Unicode characters, which on a fresh CI runner under coverage takes over a second;
# counted as input generation, it fails the too_slow health check of whichever test
# draws text first.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", NonInteractiveExampleWarning)
    st.text().example()

settings.register_profile("quick", max_examples=10)
settings.register_profile("thorough", max_examples=1000, deadline=None)

settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
