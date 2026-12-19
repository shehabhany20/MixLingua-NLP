"""Run only after consensus annotation. Never train on this sample."""

from train import *
from cache import prepare, encode


def check(path="completed.csv"):
    df = pd.read_csv(path, keep_default_na=False, dtype=str, encoding="utf-8-sig")
    src = pd.read_csv(
        ROOT / "annotation.csv", keep_default_na=False, dtype=str, encoding="utf-8-sig"
    )
    assert df.iloc[:, :3].equals(
        src.iloc[:, :3]
    ), "Restore original order and token spelling."
    assert (
        df.tag.isin(TAGS).all() and df.normalized.str.strip().ne("").all()
    ), "Check tags and normalized forms."
    rows = []
    for i, g in df.groupby("message", sort=False):
        labels = set(g.sentiment) - {""}
        assert len(labels) == 1 and labels <= set(POL), f"Check sentiment in {i}"
        rows.append(
            dict(
                w=g.token.tolist(),
                y=[TAGS.index(a) for a in g.tag],
                sent=POL.index(next(iter(labels))),
            )
        )
    tok, prefix = prepare()
    base = last_layer()
    for r, h in zip(rows, encode(tok, prefix, rows)):
        r["hidden"] = h
    names = json.loads((RUN / "selection.json").read_text())
    print("Exact normalization accuracy", (df.token.map(norm) == df.normalized).mean())
    result = []
    with torch.no_grad():
        for k, l, s in [
            ("scratch", "lid", "sent"),
            ("separate", "bert_lid", "bert_sent"),
            ("joint", "joint", "joint"),
        ]:
            gold = []
            pred = []
            for r, z in zip(rows, restore(names[l], base)(rows, 0)):
                n = len(r["hidden"][1])
                gold.extend(r["y"][:n])
                pred.extend(z.argmax(-1).tolist()[:n])
            p = restore(names[s], base)(rows, 1).argmax(-1).tolist()
            macro = lambda a, b: f1_score(
                a, b, labels=[0, 1, 2], average="macro", zero_division=0
            )
            result.append(
                [
                    k,
                    len(gold),
                    macro(gold, pred),
                    len(rows),
                    macro([r["sent"] for r in rows], p),
                ]
            )
    table = pd.DataFrame(
        result, columns=["model", "tokens", "lid_macro", "messages", "sent_macro"]
    )
    table.to_csv(RUN / "team_scores.csv", index=False)
    print(table)


if __name__ == "__main__":
    check()
