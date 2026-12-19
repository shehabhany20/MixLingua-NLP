"""Select using validation only. Score identical token positions across systems."""

import numpy as np
from train import *
from collections import Counter
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


def choose(prefix):
    runs = [
        json.loads((RUN / (prefix + s + ".json")).read_text()) for s in ("", "_slow")
    ]
    return min(runs, key=lambda x: x["best"])["name"]


def regions(r):
    prev = None
    boundary = False
    for word, y in zip(r["w"], r["y"]):
        where = "non-switch"
        if y != 2:
            if prev != None and prev != y:
                where = "between" if boundary else "within"
            prev = y
            boundary = False
        elif re.search("[.?!؟]", word):
            boundary = True
        yield where


@torch.no_grad()
def score(model, rows, t, name):
    out = []
    for j in range(0, len(rows), 24):
        batch = rows[j : j + 24]
        for i, (r, z) in enumerate(zip(batch, model(batch, t)), j):
            text = " ".join(r["w"])
            if t:
                out.append(
                    [
                        name,
                        i,
                        text,
                        "",
                        POL[r["y"]],
                        POL[z.argmax().item()],
                        r["dialect"],
                        "",
                    ]
                )
            else:
                for w, y, p, s, where in zip(
                    r["w"],
                    r["y"],
                    z.argmax(-1).tolist()[: len(r["hidden"][1])],
                    r["script"],
                    regions(r),
                ):
                    out.append([name, i, text, w, TAGS[y], TAGS[p], s, where])
    df = pd.DataFrame(
        out,
        columns=[
            "model",
            "id",
            "text",
            "token",
            "gold",
            "prediction",
            "group",
            "position",
        ],
    )
    labels = POL if t else TAGS
    a, b = df.gold, df.prediction
    report = classification_report(
        a, b, labels=labels, zero_division=0, output_dict=True
    )
    report["confusion_matrix"] = confusion_matrix(a, b, labels=labels).tolist()
    (RUN / (name + str(t) + "_scores.json")).write_text(json.dumps(report))
    return df, report["macro avg"]["f1-score"]


def main():
    splits, _ = load()
    features(splits)
    base = last_layer()
    best = {k: choose(k) for k in ["lid", "sent", "bert_lid", "bert_sent", "joint"]}
    (RUN / "selection.json").write_text(json.dumps(best))
    names = list(best.values()) + [
        k + s for k in ["lid", "sent"] for s in ["_raw", "_nochar", "_both_off"]
    ]
    metrics = []
    groups = []
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for ax, (label, n) in zip(axes.flat, best.items()):
        h = json.loads((RUN / (n + ".json")).read_text())
        a, b = np.array(h["history"])[:, :2].T
        ax.plot(range(1, len(a) + 1), a, "o-", label="Training", color="#116489")
        ax.plot(range(1, len(a) + 1), b, "o-", label="Validation", color="#d05a30")
        ax.set(
            title=label.replace("_", " ").upper(),
            xlabel="Epoch",
            ylabel="Cross-entropy",
        )
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.savefig(RUN / "loss.png", dpi=150)
    plt.close()
    for t, task in enumerate(["lid", "sent"]):
        frames = []
        for n in names:
            if task not in n and "joint" not in n:
                continue
            h = json.loads((RUN / (n + ".json")).read_text())
            frame, f = score(restore(n, base), splits["test"][t], t, n)
            frames.append(frame)
            metrics.append(
                [
                    task,
                    n,
                    len(frame),
                    f,
                    (frame.gold == frame.prediction).mean(),
                    h["seconds"],
                    h["params"],
                    h["epoch"],
                    h["lr"],
                ]
            )
            for col in (["group", "position"] if not t else ["group"]):
                for k, g in frame.groupby(col):
                    groups.append(
                        [
                            task,
                            n,
                            col,
                            k,
                            len(g),
                            int((g.gold != g.prediction).sum()),
                            (g.gold != g.prediction).mean(),
                        ]
                    )
        assert all(d.gold.equals(frames[0].gold) for d in frames)
        pd.concat(frames).to_csv(RUN / (task + "_predictions.csv"), index=False)
    pd.DataFrame(
        groups, columns=["task", "model", "axis", "group", "n", "errors", "rate"]
    ).to_csv(RUN / "errors.csv", index=False)
    m = pd.DataFrame(
        metrics,
        columns=[
            "task",
            "model",
            "n",
            "macro_f1",
            "accuracy",
            "seconds",
            "params",
            "epoch",
            "lr",
        ],
    )
    m.to_csv(RUN / "metrics.csv", index=False)
    print(m.to_string(index=False))


if __name__ == "__main__":
    import numpy as np

    main()
