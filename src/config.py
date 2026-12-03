"""Tunable weights in one place.

PLACEHOLDERS: these are first guesses, not tuned values. They should be set
from human picks (people choosing which of two chains feels better) once
there are enough of them to fit against.
"""

# Vibe similarity between two films =
#     PLOT_WEIGHT x centred plot similarity + GENRE_WEIGHT x genre overlap
# Genre overlap is Jaccard on Wikidata genres (P136): shared / combined, 0 to 1.
PLOT_WEIGHT = 0.8  # placeholder
GENRE_WEIGHT = 0.2  # placeholder

# Chain search: cost added per fallback (people-only) link. Each middle film
# costs at most 1.8 (1 - closeness, closeness >= -0.8), so 3 of them at most
# 5.4: a penalty of 10 means fewer fallbacks always win, as a strict rule.
# Lower it below ~1 to let a much better vibe outweigh one fallback.
FALLBACK_PENALTY = 10.0
