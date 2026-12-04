"""Place word clouds with Matplotlib glyph geometry."""

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D


def draw_word_cloud(ax, counts, color, random_state, width=650, height=265):
    """Draw frequency-scaled words in nonoverlapping boxes and return their bounds."""
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal")
    ax.set_axis_off()
    words = counts.most_common(200)
    if not words:
        return {}
    rng = np.random.default_rng(random_state)
    placed = {}
    maximum = words[0][1]
    for word, frequency in words:
        size = 16 + 68 * (frequency / maximum) ** 0.48
        for factor in (1.0, 0.85, 0.7):
            glyphs = TextPath((0, 0), word, size=size * factor)
            shape = glyphs.get_extents()
            w, h = shape.width + 6, shape.height + 6
            if not (0 < w < width and 0 < h < height):
                continue
            positions = rng.uniform([0, 0], [width - w, height - h], size=(120, 2))
            positions = np.vstack(([(width - w) / 2, (height - h) / 2], positions))
            centrality = ((positions + [w / 2, h / 2]) / [width, height] - 0.5) ** 2
            for x, y in positions[np.argsort(centrality.sum(axis=1))]:
                if any(
                    x < right and x + w > left and y < top and y + h > bottom
                    for left, bottom, right, top in placed.values()
                ):
                    continue
                glyphs = (
                    Affine2D()
                    .translate(x + 3 - shape.xmin, y + 3 - shape.ymin)
                    .transform_path(glyphs)
                )
                ax.add_patch(PathPatch(glyphs, facecolor=color, edgecolor="none"))
                placed[word] = (x, y, x + w, y + h)
                break
            if word in placed:
                break
    return placed
