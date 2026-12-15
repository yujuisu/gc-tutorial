"""One palette for every beat, so a colour always means the same thing."""

from manim import (BLUE, BLUE_B, BLUE_E, GREY_B, GREY_D, ORANGE, RED, RED_B, TEAL,
                   WHITE, YELLOW, config)

BG = "#111318"
config.background_color = BG

# what a vector is
U_COLOR = BLUE              # the observer / forward-pointing vector u
MIRROR_COLOR = ORANGE       # u's mirror image, and everything orthogonal to u
LIGHT_COLOR = YELLOW        # light: null directions, the cone itself
CIRCLE_COLOR = RED          # unit circle / ellipse in the orthogonal plane

# where a vector is
INSIDE_FILL = BLUE_E        # inside the cone: timelike, forward / backward in time
OUTSIDE_FILL = "#5a3a1a"    # outside the cone: spacelike, sideways

# parts of a vector (beat 8 and beat 9 swap)
TIME_COLOR = TEAL
SPACE_COLOR = RED_B

AXIS_COLOR = GREY_B
DIM = GREY_D
TEXT = WHITE
ACCENT = BLUE_B

TEX_TO_COLOR = {
    "u": U_COLOR,
    "w": MIRROR_COLOR,
}
