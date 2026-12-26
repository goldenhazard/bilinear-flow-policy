"""An evaluation to look at: a video of its first episodes, and a map of the goals that were solved."""
import numpy as np

DISTANCES = ("near", "middle", "far")
NAMES = {"in_dist": "seen goals", "ood": "unseen goals"}
COLORS = {"in_dist": "#3a8c4f", "ood": "#c8502d"}


def goal_distances(episodes, demo_goals):
    """From the goal of each episode to the nearest goal of a demonstration."""
    goals = np.stack([episode["obs"]["goal"][0] for episode in episodes])
    return np.array([np.linalg.norm(demo_goals - goal, axis=1).min() for goal in goals])


def by_distance(success, distances):
    """The success rate of the nearest, the middle and the farthest third of the goals, with the range of distances."""
    groups = np.array_split(np.argsort(distances, kind="stable"), len(DISTANCES))
    return {name: {"distance": [float(distances[i].min()), float(distances[i].max())],
                   "success_rate": float(np.mean(np.asarray(success)[i]))} for name, i in zip(DISTANCES, groups)}


def save_video(file, episodes, size=176, every=4, milliseconds=100, hold=20):
    """A GIF with one row for each split. The border of an episode turns green if it ends with success, and red if not.

    episodes: {split: list of episodes}. Those with a `video` are shown. every: use only every n-th step.
    hold: how many frames the end is shown.
    """
    from matplotlib.font_manager import findfont
    from PIL import Image, ImageDraw, ImageFont

    font, head, gap = ImageFont.truetype(findfont("DejaVu Sans"), 14), 24, 6
    rows = {split: [e for e in x if "video" in e] for split, x in episodes.items()}
    width = gap + max(map(len, rows.values())) * (size + gap)
    steps = range(0, max(len(e["video"]) for row in rows.values() for e in row) + every - 1, every)
    frames = []
    for step in steps:
        page = Image.new("RGB", (width, len(rows) * (head + size + gap)), "white")
        draw = ImageDraw.Draw(page)
        for i, (split, row) in enumerate(rows.items()):
            top = i * (head + size + gap) + head
            draw.text((gap, top - head + 4), NAMES.get(split, split), font=font, fill=COLORS.get(split, "black"))
            for j, episode in enumerate(row):
                left, last = gap + j * (size + gap), len(episode["video"]) - 1
                page.paste(Image.fromarray(episode["video"][min(step, last)]).resize((size, size)), (left, top))
                if step >= last:
                    color = "#1a9850" if episode["success"][-1] else "#d73027"
                    draw.rectangle((left, top, left + size - 1, top + size - 1), outline=color, width=5)
        frames.append(page.quantize(128, dither=0))
    frames[0].save(file, save_all=True, append_images=frames[1:], loop=0,
                   duration=[milliseconds] * (len(frames) - 1) + [milliseconds * hold])


def save_map(file, episodes, demo_goals, title=""):
    """A figure with the goals that were solved (left) and the success rates (right).

    demo_goals: the goals of the demonstrations (n, D). The map shows the two numbers of a goal that vary most.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    def on_map(goals):
        goals = np.asarray(goals)
        return goals if goals.shape[1] > 1 else np.pad(goals, ((0, 0), (0, 1)))  # a second axis without meaning

    places, goals = on_map(demo_goals), {s: on_map([e["obs"]["goal"][0] for e in x]) for s, x in episodes.items()}
    solved = {split: np.array([bool(e["success"][-1]) for e in x]) for split, x in episodes.items()}
    a, b = np.sort(np.argsort(-np.ptp(np.concatenate([places, *goals.values()]), axis=0), kind="stable")[:2])

    figure = Figure(figsize=(9, 3.8), constrained_layout=True)
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    left.scatter(places[:, a], places[:, b], s=70, color="#e3e3e3", linewidths=0, label="demonstrations")
    bars = {}
    for split, x in goals.items():
        name, color = NAMES.get(split, split), COLORS.get(split, "black")
        for which, label, face in (solved[split], "solved", color), (~solved[split], "failed", "none"):
            left.scatter(x[which, a], x[which, b], s=26, facecolors=face, edgecolors=color, linewidths=1.3,
                         label=f"{name}, {label}")
        bars[name] = solved[split].mean(), color, 1
        if split == "ood" and len(x) >= len(DISTANCES):
            thirds = by_distance(solved[split], goal_distances(episodes[split], demo_goals))
            bars.update({third: (x["success_rate"], color, 0.5) for third, x in thirds.items()})
    left.set(xlabel=f"goal[{a}]", ylabel=f"goal[{b}]", title=title)
    left.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    for place, (rate, color, alpha) in enumerate(bars.values()):
        right.bar(place, 100 * rate, width=0.6, color=color, alpha=alpha, linewidth=0)
        right.text(place, 100 * rate + 1.5, f"{100 * rate:.0f}%", ha="center", fontsize=9)
    right.set(ylim=(0, 110), yticks=[], title="success")
    right.set_xticks(range(len(bars)))
    right.set_xticklabels([name.replace(" ", "\n") for name in bars], fontsize=8)
    for axes in (left, right):
        axes.spines["top"].set_visible(False)
        axes.spines["right"].set_visible(False)
    right.spines["left"].set_visible(False)
    figure.savefig(file, dpi=150)
