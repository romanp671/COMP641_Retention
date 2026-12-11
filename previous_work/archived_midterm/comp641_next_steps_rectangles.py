import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

TITLE = "Next Steps"
SUBTITLE = "Remaining work for the rest of the semester"
FOOTER_TITLE = "Expected Outcome:"
FOOTER_TEXT = "A stronger churn model and clearer retention insights."

STEPS = [
    "Finish\nData Prep",
    "Improve\nPredictions",
    "Compare\nModels",
    "Retention\nStrategies",
    "Final\nReport"
]

bg = "#f3f3f3"
panel = "#e8e8e8"
box_fill = ["#b0b4ba", "#8f959d", "#707780", "#8c9299", "#b0b4ba"]
text_dark = "#222222"
text_mid = "#4a4f55"
white = "#ffffff"
arrow_color = "#5d6167"

fig, ax = plt.subplots(figsize=(14, 7.875), dpi=160)
fig.patch.set_facecolor(bg)
ax.set_facecolor(bg)
ax.set_xlim(0, 14)
ax.set_ylim(0, 8)
ax.axis("off")

# Title
ax.text(0.8, 7.25, TITLE, fontsize=28, fontweight="bold", color=text_dark, ha="left", va="center")
ax.text(0.82, 6.78, SUBTITLE, fontsize=16, color=text_mid, ha="left", va="center")

# Rectangles positions
xs = [1.1, 3.8, 6.5, 9.2, 11.9]
y = 3.55
w = 2.05
h = 1.55

for i, (x, label) in enumerate(zip(xs, STEPS)):
    rect = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor=box_fill[i], edgecolor="none"
    )
    ax.add_patch(rect)
    ax.text(x, y, label, ha="center", va="center", fontsize=16, fontweight="bold", color=white)
    if i < len(xs)-1:
        ax.text((x + xs[i+1]) / 2, y, "›", fontsize=36, fontweight="bold", color=arrow_color, ha="center", va="center")

# Footer panel
footer = FancyBboxPatch(
    (1.2, 1.0), 11.1, 0.95,
    boxstyle="round,pad=0.02,rounding_size=0.18",
    facecolor=panel, edgecolor="none"
)
ax.add_patch(footer)
ax.text(2.0, 1.47, FOOTER_TITLE, fontsize=16, fontweight="bold", color=text_dark, ha="left", va="center")
ax.text(2.0, 1.18, FOOTER_TEXT, fontsize=14, color=text_mid, ha="left", va="center")

out = "comp641_next_steps_rectangles.png"
plt.tight_layout(pad=0.3)
plt.savefig(out, facecolor=fig.get_facecolor(), bbox_inches="tight")
plt.close(fig)
print(out)
