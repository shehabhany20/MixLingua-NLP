"""No training data needed for inference. Reuse one Analyzer per application."""

from train import *
from cache import prepare, encode


class Analyzer:
    def __init__(self):
        self.names = json.loads((RUN / "selection.json").read_text())
        self.loaded = {}
        self.base = None

    @torch.inference_mode()
    def predict(self, text, model="joint"):
        if model not in ["scratch", "separate", "joint"]:
            raise ValueError("Use scratch, separate or joint")
        w = tokens(re.sub(r"@\w+|https?://\S+", " ", text.strip()))
        if not w:
            raise ValueError("Enter text containing words.")
        if len(w) > 128:
            raise ValueError(
                "Split the input into shorter messages (128 words maximum)."
            )
        row = {"w": w}
        if model != "scratch":
            if self.base is None:
                self.base = last_layer()
                self.tok, self.prefix = prepare()
            if (
                len(
                    self.tok([norm(x) for x in w], is_split_into_words=True)[
                        "input_ids"
                    ]
                )
                > 128
            ):
                raise ValueError(
                    "Split the message into shorter parts (128 WordPieces including special tokens)."
                )
            row["hidden"] = encode(self.tok, self.prefix, [row])[0]
            if len(row["hidden"][1]) != len(w):
                raise ValueError("Remove unsupported characters.")
        results = []
        for t, task in enumerate(["lid", "sent"]):
            key = {"scratch": task, "separate": "bert_" + task, "joint": "joint"}[model]
            if key not in self.loaded:
                self.loaded[key] = restore(self.names[key], self.base)
            results.append(self.loaded[key]([row], t)[0].softmax(-1))
        tags, sent = results
        return dict(
            model=model,
            normalized=" ".join(map(norm, w)),
            tokens=[
                dict(word=x, normalized=norm(x), language=TAGS[y])
                for x, y in zip(w, tags.argmax(-1).tolist())
            ],
            sentiment=POL[sent.argmax().item()],
            scores=dict(zip(POL, sent.tolist())),
        )
