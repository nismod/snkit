"""Draw a small network for the gallery: edges as arrows or lines, nodes as dots, with their ids."""

import matplotlib.pyplot as plt

EDGE_COLOURS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3", "#8c8c8c"]


def draw(network, ax, title, colour_by=None, label_edges=True):
    """Draw the nodes and edges of a network on an axis.

    Each edge has its own colour, or the colour of its value in the column
    ``colour_by``. A directed network is drawn with arrows.
    """
    edges, nodes = network.edges, network.nodes
    keys = edges[colour_by].astype(str).tolist() if colour_by else edges.id.tolist()
    colours = {key: EDGE_COLOURS[at % len(EDGE_COLOURS)] for at, key in enumerate(dict.fromkeys(keys))}
    for key, edge, line in zip(keys, edges.id, edges.geometry):
        x, y = line.xy
        ax.plot(x, y, color=colours[key], linewidth=2.5, solid_capstyle="round", zorder=1)
        ax.plot(x[1:-1], y[1:-1], "o", color=colours[key], markersize=4, zorder=2)
        if network.directed and len(x) > 1:
            ax.annotate(
                "",
                xy=(x[-1], y[-1]),
                xytext=(x[-2], y[-2]),
                arrowprops={"arrowstyle": "-|>", "color": colours[key], "lw": 2.5},
                zorder=1,
            )
        if label_edges:
            middle = line.interpolate(0.5, normalized=True)
            ax.annotate(
                str(edge),
                (middle.x, middle.y),
                color=colours[key],
                fontsize=9,
                textcoords="offset points",
                xytext=(4, 5),
            )
    ax.plot(nodes.geometry.x, nodes.geometry.y, "o", color="white", markeredgecolor="black", markersize=9, zorder=3)
    for node, point in zip(nodes.id, nodes.geometry):
        ax.annotate(str(node), (point.x, point.y), ha="center", va="center", fontsize=6.5, zorder=4)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.margins(0.15)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def side_by_side(count, height=3.2):
    """A figure with ``count`` axes in a row."""
    figure, axes = plt.subplots(1, count, figsize=(4.2 * count, height), constrained_layout=True)
    return figure, axes
