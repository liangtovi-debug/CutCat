"""Project readers accept feature schemas beyond the default writer version."""
from lumen.model import (AUDIO_OVERLAP_VERSION, EMBEDDED_BEAT_VERSION, SOLO_VERSION,
                         SOUNDTRACK_BEAT_VERSION, SPLIT_SCREEN_VERSION, VERSION)

# Enumerate supported wire formats explicitly. The reader must reject the
# next version before inspecting any damaged or missing feature fields.
FUTURE_PROJECT_VERSION = 1 + max(
    VERSION, SOUNDTRACK_BEAT_VERSION, EMBEDDED_BEAT_VERSION, SOLO_VERSION,
    SPLIT_SCREEN_VERSION, AUDIO_OVERLAP_VERSION,
)
