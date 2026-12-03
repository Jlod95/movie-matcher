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
