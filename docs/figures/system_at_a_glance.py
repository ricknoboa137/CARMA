"""Draw "CARMA: the system at a glance" (docs/figures/system_at_a_glance.{svg,png}).

The figure is generated, not hand-edited, so it can be kept in step with
HOW_TO_USE.md section 1: change the boxes and links here and rerun

    python docs/figures/system_at_a_glance.py

Solid links are verified working; dashed are optional or stand-in; red is not built yet.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

# Fill, edge per path family.
VISION = ("#dbe9f8", "#3b6fb0")
VOICE = ("#dcefd8", "#4a8c3f")
VLA = ("#fde7cf", "#d07a1c")
SIM = ("#e6e6e6", "#555555")
RESEARCH = ("#e8def6", "#6a4a9c")
TODO = ("#fbdcdc", "#c0392b")
BROKER = ("#ffffff", "#222222")


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    colours: tuple[str, str],
    *,
    dashed: bool = False,
    size: float = 8.5,
    bold_first: bool = True,
) -> None:
    """Draw a rounded box with its first line bold; coordinates in figure units."""
    fill, edge = colours
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            fc=fill,
            ec=edge,
            lw=1.4,
            ls="--" if dashed else "-",
        )
    )
    lines = text.split("\n")
    head, rest = lines[0], "\n".join(lines[1:])
    cy = y + h / 2
    if rest:
        ax.text(
            x + w / 2,
            cy + 0.13,
            head,
            ha="center",
            va="bottom",
            fontsize=size,
            weight="bold" if bold_first else "normal",
        )
        ax.text(x + w / 2, cy + 0.08, rest, ha="center", va="top", fontsize=size - 1.3)
    else:
        ax.text(
            x + w / 2,
            cy,
            head,
            ha="center",
            va="center",
            fontsize=size,
            weight="bold" if bold_first else "normal",
        )


def link(
    ax: plt.Axes,
    a: tuple[float, float],
    b: tuple[float, float],
    label: str = "",
    *,
    style: str = "solid",
    colour: str = "#3b6fb0",
    both: bool = False,
    rad: float = 0.0,
    lpos: tuple[float, float] = (0.0, 0.1),
) -> None:
    """Draw an arrow from a to b with an optional label offset from its midpoint."""
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="<|-|>" if both else "-|>",
            mutation_scale=10,
            lw=1.2,
            color=colour,
            ls="--" if style == "dashed" else "-",
            connectionstyle=f"arc3,rad={rad}",
        )
    )
    if label:
        mx, my = (a[0] + b[0]) / 2 + lpos[0], (a[1] + b[1]) / 2 + lpos[1]
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=6.8, family="monospace")


def main(*, title: bool = True, stem: str = "system_at_a_glance") -> None:
    """Render the figure to SVG and PNG next to this script; title=False for papers."""
    plt.rcParams["svg.hashsalt"] = "carma"
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    if title:
        ax.text(0.2, 8.65, "CARMA: the system at a glance", fontsize=20, weight="bold")
    ax.text(
        0.2,
        8.3,
        "Solid = verified working today, dashed = optional or stand-in, " "red = not built yet.",
        fontsize=10,
    )

    # Broker spine.
    box(ax, 7.0, 3.55, 0.75, 4.35, "", BROKER)
    ax.text(
        7.375,
        5.72,
        "MQTT broker\n(Mosquitto, port 1883)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=9.5,
        weight="bold",
    )

    # Vision path.
    box(ax, 0.2, 7.05, 1.9, 0.75, "Webcam / 3D USB\nstereo camera", VISION)
    box(ax, 2.6, 7.05, 2.1, 0.75, "webcam_mqtt.py\n(scripts/)", VISION)
    link(ax, (2.1, 7.42), (2.6, 7.42))
    link(ax, (4.7, 7.6), (7.0, 7.6), "carma/source/frame")
    link(ax, (4.7, 7.2), (7.0, 7.2), "MqttVidFeed", style="dashed")
    box(ax, 8.3, 7.05, 2.3, 0.75, "Vision container\n(carma_vision)", VISION)
    link(ax, (7.75, 7.42), (8.3, 7.42), both=True)
    box(ax, 13.3, 7.15, 2.5, 0.65, "Browser viewer\n(port 8088)", VISION)
    link(ax, (10.6, 7.6), (13.3, 7.6), "carma/camera/frame")
    box(ax, 13.3, 6.15, 2.5, 0.75, "Meta Quest 2 headset\n(CarmaQuest app)", VISION)
    link(ax, (7.75, 6.55), (13.3, 6.55), "mono / stereo, base64 JPEG", lpos=(1.2, 0.03))
    ax.text(14.55, 5.95, "one camera = one reader", ha="center", fontsize=6.5)

    # Voice path.
    box(ax, 0.2, 5.65, 1.9, 0.6, "PC microphone", VOICE)
    box(ax, 0.2, 4.55, 1.9, 0.75, "Quest microphone\n(hold B)", VOICE)
    box(ax, 3.4, 4.95, 2.4, 0.8, "Voice container\n(carma_voice, offline STT)", VOICE)
    link(ax, (2.1, 5.95), (3.4, 5.5), "carma/operator/audio", colour="#4a8c3f", lpos=(0.3, 0.25))
    link(ax, (2.1, 4.95), (3.4, 5.2), colour="#4a8c3f")
    link(ax, (5.8, 5.35), (7.0, 5.35), "utterance", colour="#4a8c3f")

    # Headset controls: still not consumed.
    box(ax, 13.3, 4.85, 2.5, 0.75, "Robot-side consumer\nof headset controls", TODO, dashed=True)
    link(
        ax, (7.75, 5.2), (13.3, 5.2), "test1: buttons + head pose", style="dashed", colour="#c0392b"
    )

    # VLA path.
    box(ax, 8.3, 3.6, 2.4, 1.0, "VLA policy server\n(carma_vla /\npolicy_server.py, HTTP)", VLA)
    link(ax, (7.75, 4.1), (8.3, 4.1), both=True, colour="#d07a1c")
    box(ax, 11.2, 3.6, 2.3, 1.0, "Navigation SmolVLA\nwheeled base, reads\noperator advice", VLA)
    box(ax, 13.7, 3.6, 2.1, 1.0, "Arm policy\nSmolVLA or X-VLA\n(SO-101)", VLA)
    link(ax, (10.7, 4.1), (11.2, 4.1), colour="#d07a1c")

    # Simulation panel.
    ax.add_patch(
        FancyBboxPatch(
            (0.15, 0.15), 6.6, 3.15, boxstyle="round,pad=0.02", fc="#f2f2f2", ec="#999999", lw=1
        )
    )
    ax.text(
        3.45,
        2.95,
        "Gazebo Harmonic row-crop world (sim container)",
        ha="center",
        fontsize=10,
        weight="bold",
    )
    box(ax, 0.35, 1.35, 2.0, 1.25, "UGV\nstereo cameras, depth,\ntrue pose, collisions", SIM)
    box(ax, 2.55, 1.35, 2.0, 1.25, "SO-101 arm\nhinged gripper,\nwrist stereo camera", SIM)
    box(ax, 4.75, 1.35, 1.85, 1.25, "carma_bridge\nlockstep TCP link,\nsafety gate", SIM)
    ax.text(
        3.45,
        0.85,
        "carma run drives the world in lockstep (sim.kind: gazebo);",
        ha="center",
        fontsize=7,
        family="monospace",
    )
    ax.text(
        3.45,
        0.6,
        "ROS 2 cameras (/carma/stereo/*, depth) also feed carma_vla;",
        ha="center",
        fontsize=7,
        family="monospace",
    )
    ax.text(
        3.45,
        0.35,
        "the safety gate is the only publisher of /carma/cmd_vel",
        ha="center",
        fontsize=7,
        family="monospace",
    )

    # Research library panel.
    ax.add_patch(
        FancyBboxPatch(
            (7.0, 0.15), 8.85, 3.15, boxstyle="round,pad=0.02", fc="#f3eefb", ec="#6a4a9c", lw=1
        )
    )
    box(
        ax,
        7.2,
        1.05,
        2.3,
        1.9,
        "carma run\nthree-way arbiter\nACT / RETRIEVE / ASK\n" "cost in seconds",
        RESEARCH,
    )
    box(ax, 9.9, 2.1, 2.5, 0.85, "Operator-correction\nmemory (spatial, hygiene)", RESEARCH)
    box(ax, 9.9, 0.95, 2.5, 0.85, "Hidden hazards\nscored on the true pose", RESEARCH)
    box(ax, 12.8, 2.1, 2.85, 0.85, "Synthetic simulator\nfast unit-level episodes", RESEARCH)
    box(ax, 12.8, 0.95, 2.85, 0.85, "runs/<run_id>/\nmanifest, decisions, metrics", RESEARCH)
    link(ax, (9.5, 2.5), (9.9, 2.5), colour="#6a4a9c", both=True)
    link(ax, (9.5, 1.4), (9.9, 1.4), colour="#6a4a9c")
    link(ax, (12.4, 1.4), (12.8, 1.4), colour="#6a4a9c")
    link(ax, (7.2, 1.6), (6.6, 1.6), colour="#6a4a9c", both=True)
    link(
        ax,
        (8.35, 2.95),
        (9.2, 3.6),
        "remote backbone",
        colour="#d07a1c",
        both=True,
        lpos=(0.95, -0.2),
    )

    fig.savefig(OUT / f"{stem}.svg", metadata={"Date": None}, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
    main(title=False, stem="system_at_a_glance_paper")
