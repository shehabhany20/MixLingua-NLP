from predict import Analyzer
from models import Attention
from corpus import *
import torch


def main():
    assert (
        norm("7aga") == "حاجة" and norm("3ayez") == "عايز" and norm("ريفيو") == "review"
    )
    a = Attention().eval()
    x = torch.randn(2, 5, 64)
    y = x.clone()
    y[:, -1] += 7
    mask = torch.ones(2, 5, dtype=torch.bool)
    torch.testing.assert_close(a(x, x, mask, True)[:, :4], a(y, y, mask, True)[:, :4])
    mask[:, -1] = False
    torch.testing.assert_close(a(x, x, mask), a(x, y, mask))
    splits, _ = load()
    parts = [
        {tuple(map(norm, r["w"])) for task in pair for r in task}
        for pair in splits.values()
    ]
    assert sum(map(len, parts)) == len(set.union(*parts))
    engine = Analyzer()
    for name in ["scratch", "separate", "joint"]:
        result = engine.predict("el movie كانت gamda gedan", name)
        assert (
            len(result["tokens"]) == 5
            and abs(sum(result["scores"].values()) - 1) < 1e-5
        )
        print(name, result["sentiment"], [w["language"] for w in result["tokens"]])
    for text in ["", "   ", "test " * 130]:
        try:
            engine.predict(text)
        except ValueError:
            continue
        raise AssertionError("Expected invalid text to be rejected")
    print("All checks passed.")


if __name__ == "__main__":
    main()
