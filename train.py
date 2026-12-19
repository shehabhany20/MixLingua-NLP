from models import *
import time, copy
from torch.nn.functional import cross_entropy
from sklearn.metrics import f1_score


def batches(rows, shuffle=False):
    rows = rows.copy()
    if shuffle:
        random.shuffle(rows)
    groups = []
    for j in range(0, len(rows), 192):
        chunk = sorted(rows[j : j + 192], key=lambda x: len(x["w"]))
        groups.extend(chunk[i : i + 24] for i in range(0, len(chunk), 24))
    return groups


def step(model, b, t):
    z = model(b, t)
    if not t:
        y = [i for r, p in zip(b, z) for i in r["y"][: len(p)]]
        z = torch.cat(z)
    else:
        y = [r["y"] for r in b]
    target = torch.tensor(y, device=DEVICE)
    return cross_entropy(z, target), len(y)


@torch.no_grad()
def evaluate(model, rows, t):
    model.eval()
    total = count = 0
    for b in batches(rows):
        loss, n = step(model, b, t)
        total += loss.item() * n
        count += n
    return total / count


def fit(name, ts, splits, base, lr, normalize=True, chars=True):
    random.seed(42)
    torch.manual_seed(42)
    if base is None:
        words = sorted(
            {
                norm(w) if normalize else w
                for r in splits["train"][ts[0]]
                for w in r["w"]
            }
        )
        vocab, alphabet = (
            {w: i + 2 for i, w in enumerate(v)}
            for v in (words, sorted(set("".join(words))))
        )
        model = Scratch(vocab, alphabet, normalize, chars)
    else:
        model = Tuned(copy.deepcopy(base))
    model.to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    start = time.time()
    best = float("inf")
    history = []
    for epoch in range(6):
        model.train()
        queue = [(t, b) for t in ts for b in batches(splits["train"][t], True)]
        random.shuffle(queue)
        sums = {t: [0, 0] for t in ts}
        for t, b in queue:
            opt.zero_grad(set_to_none=True)
            loss, n = step(model, b, t)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sums[t][0] += loss.item() * n
            sums[t][1] += n
        val = [evaluate(model, splits["val"][t], t) for t in ts]
        score = sum(val) / len(ts)
        history.append([sum(a / b for a, b in sums.values()) / len(ts), score, *val])
        print(name, epoch + 1, history[-1], flush=True)
        if score < best:
            best = score
            at = epoch + 1
            torch.save(
                (
                    getattr(model, "cfg", None),
                    {
                        k: v.detach().cpu()
                        for k, v in model.named_parameters()
                        if v.requires_grad
                    },
                ),
                RUN / (name + ".pt"),
            )
        elif epoch + 1 - at >= 2:
            break
    info = dict(
        name=name,
        lr=lr,
        best=best,
        epoch=at,
        history=history,
        seconds=time.time() - start,
        params=sum(p.numel() for p in params),
        device=DEVICE,
    )
    (RUN / (name + ".json")).write_text(json.dumps(info))
    return info


def restore(name, base=None):
    cfg, state = torch.load(RUN / (name + ".pt"), map_location="cpu", weights_only=True)
    m = Scratch(*cfg) if cfg else Tuned(copy.deepcopy(base))
    assert set(state) == {k for k, v in m.named_parameters() if v.requires_grad}
    m.load_state_dict(state, strict=False)
    return m.to(DEVICE).eval()


def features(splits):
    for k, pair in splits.items():
        for t, rows in enumerate(pair):
            h = torch.load(RUN / f"{k}{t}.cache", weights_only=True, map_location="cpu")
            assert len(h) == len(rows)
            for r, x in zip(rows, h):
                r["hidden"] = x


if __name__ == "__main__":
    splits, _ = load()
    for t, label in enumerate(["lid", "sent"]):
        for suffix, n, c in [
            ("", True, True),
            ("_raw", False, True),
            ("_nochar", True, False),
            ("_both_off", False, False),
        ]:
            fit(label + suffix, [t], splits, None, 0.002, n, c)
        fit(label + "_slow", [t], splits, None, 0.001)
    features(splits)
    base = last_layer()
    for name, ts in [("bert_lid", [0]), ("bert_sent", [1]), ("joint", [0, 1])]:
        for suffix, lr in [("", 0.001), ("_slow", 0.0005)]:
            fit(name + suffix, ts, splits, base, lr)
