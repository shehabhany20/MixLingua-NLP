from corpus import *
import matplotlib.pyplot as plt
from collections import Counter


def explore():
    splits, reserve = load()
    audit = json.loads((RUN / "audit.json").read_text())
    print("LID (source groups, retained, tokens, blank tokens)", audit["lid"])
    for name in ["train", "test"]:
        print(
            "ArSarcasm",
            name,
            "(raw, retained, empty, exact duplicate rows by tweet)",
            audit[name],
        )
    for name, pair in splits.items():
        print(name, *(len(x) for x in pair))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for t, labels in enumerate([TAGS, POL]):
        rows = splits["train"][t]
        counts = Counter(y for r in rows for y in ([r["y"]] if t else r["y"]))
        ax = axes[0, t]
        ax.bar_label(
            ax.bar(
                labels,
                [counts[i] for i in range(3)],
                color=["#084968", "#167c77", "#b85528"],
            )
        )
        ax.set_ylim(0, max(counts.values()) * 1.2)
        ax.set_title(["Training tokens", "Training sentiments"][t])
        axes[1, t].hist([len(r["w"]) for r in rows], bins=22, color="#167c77")
        axes[1, t].set(
            xlabel="Tokens per message",
            ylabel="Messages",
            title=["Arabizi", "ArSarcasm"][t],
        )
    fig.savefig(RUN / "eda.png", dpi=150)
    plt.close()
    path = ROOT / "annotation.csv"
    if not path.exists():
        samples = [
            [i, j, w, "", "", ""]
            for i, r in enumerate(reserve)
            for j, w in enumerate(r["w"])
        ]
        pd.DataFrame(
            samples,
            columns=["message", "index", "token", "tag", "normalized", "sentiment"],
        ).to_csv(path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    explore()
