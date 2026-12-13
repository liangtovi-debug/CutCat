# Frozen historical full-renderer oracle dependencies

The original model and caption files remain byte-for-byte copies from accepted
CutCat commit `2c70ebb1e31733ee4d95fe20a43152ae0d38f5df` (schema41). This range
round additionally retains that same hash-pinned full `render.py`,
`color_media.py`, `media.py`, `clip_composite.py` and `overlay_render.py` before introducing
optional range clocks in production. They are test-only; the application never
imports them.

The standalone reference also carries `audio_timing.py`, `clip_motion.py`,
`clip_motion_render.py` and `color_output.py`. Their bytes were recovered
from this repository's verified `tests/frozen_range_preview/accepted-lumen-python.zip`.
Each file matches the existing SHA-256 pin for the accepted schema41 commit
above. These copies are private test fixtures under the original project terms.

The standalone worker also loads the accepted archive's `timeline_markers.py`
and `video_transition.py` before the historical model. Both were imported
transitively outside the original schema41 manifest. Their additional SHA-256
pins come from the checked-in range manifest for commit
`f91f80ac101ea8fed59fa44497a019faa375f50f`. An explicit historical checkout
continues to supply its own model dependencies.

The final-frame oracle prefers a full frozen checkout. A standalone extraction
loads these modules only in its separate oracle subprocess, loading the frozen
composite class before the frozen model to preserve strict type identity. The
benchmark verifies all historical hashes and unchanged visual dependencies.
Expected pixels are never redefined from the candidate range implementation.

Transport accepts only schema43 scenes with an empty `av_links` list, removes
exactly that metadata field and sets version41. Nonempty links reject. The new
range oracle uses its separate accepted schema43 archive without this transport.
