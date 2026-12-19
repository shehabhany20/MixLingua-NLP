"""Cache the frozen prefix for CPU training. Test rows are encoded without labels."""

from corpus import *
import torch, time
from transformers import BertTokenizerFast, BertModel

torch.set_num_threads(4)


def prepare():
    tok = BertTokenizerFast.from_pretrained(BASE)
    net = BertModel.from_pretrained(
        BASE, add_pooling_layer=False, attn_implementation="eager"
    ).eval()
    net.encoder.layer = net.encoder.layer[:-1]
    return tok, net.to("cuda" if torch.cuda.is_available() else "cpu")


def encode(tok, net, rows):
    batch = tok(
        [[norm(w) for w in r["w"]] for r in rows],
        is_split_into_words=True,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    with torch.no_grad():
        h = net(**batch.to(next(net.parameters()).device)).last_hidden_state.cpu()
    out = []
    for i in range(len(rows)):
        ids = batch.word_ids(i)
        first = [k for k, j in enumerate(ids) if j is not None and ids[k - 1] != j]
        out.append((h[i, : int(batch.attention_mask[i].sum())].clone(), first))
    return out


if __name__ == "__main__":
    splits, _ = load()
    tok, net = prepare()
    start = time.time()
    for name, pair in splits.items():
        for t, rows in enumerate(pair):
            ret = [None] * len(rows)
            order = sorted(range(len(rows)), key=lambda i: len(rows[i]["w"]))
            for i in range(0, len(rows), 24):
                idx = order[i : i + 24]
                for j, z in zip(idx, encode(tok, net, [rows[j] for j in idx])):
                    ret[j] = z
                if i % 240 == 0:
                    print(name, t, i, round(time.time() - start, 1), flush=True)
            torch.save(ret, RUN / f"{name}{t}.cache")
