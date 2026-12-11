
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

TITLE = "Next Steps"
SUBTITLE = "What we plan to finish before the final presentation"
STEPS = [
    "Finish Data\nPreparation",
    "Improve\nPredictions",
    "Compare\nModels",
    "Retention\nStrategies",
    "Final Report\n& Slides",
]
BOTTOM_LABEL = "Expected outcome"
BOTTOM_TEXT = "A clearer churn model and practical customer retention insights"

# Neutral gray palette
BG = "#E8EAEC"
TITLE_COLOR = "#24292E"
MUTED = "#626A72"
BUBBLES = ["#70777F", "#565E67", "#3D464F", "#636C75", "#858D95"]
ARROW = "#656C74"

fig, ax = plt.subplots(figsize=(16, 9), dpi=160)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

# Title and short subtitle
ax.text(0.75, 8.08, TITLE, fontsize=33, weight="bold", color=TITLE_COLOR,
        ha="left", va="center")
ax.text(0.77, 7.47, SUBTITLE, fontsize=14, color=MUTED,
        ha="left", va="center")
ax.plot([0.76, 15.22], [7.02, 7.02], color="#CAD0D5", lw=1.5)

xs = [1.72, 4.85, 7.98, 11.11, 14.24]
y = 4.62
radius = 1.13

# Flow arrows, positioned behind the circles
for i in range(len(xs) - 1):
    start = (xs[i] + radius + 0.13, y)
    end = (xs[i + 1] - radius - 0.13, y)
    arr = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=20,
                          lw=2.0, color=ARROW, zorder=2)
    ax.add_patch(arr)

# Five bubble milestones
for i, (x, text, color) in enumerate(zip(xs, STEPS, BUBBLES), start=1):
    # Subtle drop shadow (not a big glossy effect)
    ax.add_patch(Circle((x + 0.06, y - 0.08), radius + 0.05,
                        facecolor="#C5C9CD", edgecolor="none", alpha=0.65, zorder=2))
    ax.add_patch(Circle((x, y), radius, facecolor=color,
                        edgecolor="#F6F7F8", linewidth=2.2, zorder=3))
    ax.text(x, y + 0.53, f"{i:02d}", color="#E2E5E7", fontsize=13,
            weight="bold", ha="center", va="center", zorder=4)
    ax.text(x, y - 0.08, text, color="white", fontsize=14.5,
            weight="medium", ha="center", va="center", linespacing=1.25, zorder=4)

# Bottom takeaway panel
ax.add_patch(FancyBboxPatch((1.20, 1.30), 13.60, 1.10,
                            boxstyle="round,pad=0.2,rounding_size=0.28",
                            facecolor="#D6D9DC", edgecolor="none"))
ax.text(1.65, 1.91, BOTTOM_LABEL.upper(), fontsize=10.5,
        weight="bold", color="#4B535B", va="center")
ax.text(1.65, 1.57, BOTTOM_TEXT, fontsize=15, color="#30373D", va="center")
ax.text(14.9, 0.43, "COMP 641  |  Planned work", fontsize=9,
        color="#778089", ha="right")

out = Path(__file__).with_name("comp641_next_steps_bubbles.png")
fig.savefig(out, dpi=160, facecolor=BG, bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
print(f"Saved presentation graphic to: {out}")
