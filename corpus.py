"""Corpus adapters. The first label of a word always stays aligned after normalization."""

import os, hashlib, re, random, csv, json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUN = ROOT / os.getenv("RUN", "runs")
RUN.mkdir(exist_ok=True, parents=True)
BASE = os.getenv("MBERT", "google-bert/bert-base-multilingual-cased")
TAGS = ["AR", "EN", "OTHER"]
POL = ["negative", "neutral", "positive"]
SOURCES = {
    "words_annotated.csv": (
        "HaifaCLG/Arabizi/main/",
        "6c9bf96f4397c03331c9da77cb443b8fb504fc06591d17d1bc36846e425e7a6f",
    ),
    "ArSarcasm_train.csv": (
        "iabufarha/ArSarcasm/master/dataset/",
        "6705a3d11572a6f20d41e32a38abee1462c38aa93eec7d9996db8545a3da5364",
    ),
    "ArSarcasm_test.csv": (
        "iabufarha/ArSarcasm/master/dataset/",
        "1a0e0df65d6dde96f7e01ad81c512bf8397cc9b66a7b3ff2fa0318b793883a34",
    ),
}


def download():
    DATA.mkdir(exist_ok=True)
    import requests

    for name, (path, digest) in SOURCES.items():
        p = DATA / name
        if not p.exists():
            r = requests.get(
                "https://raw.githubusercontent.com/" + path + name, timeout=90
            )
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != digest:
                raise ValueError("Source changed: " + name)
            p.write_bytes(r.content)
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest


LEX = dict(
    pair.split(":")
    for pair in """ana:أنا enta:أنت enty:أنتي enti:أنتي e7na:إحنا ehna:إحنا howa:هو heya:هي el:ال al:ال w:و ya:يا 3ayez:عايز 3ayz:عايز 3ayza:عايزة 7aga:حاجة haga:حاجة 7agat:حاجات 5alas:خلاص khalas:خلاص 7elwa:حلوة 7elw:حلو helw:حلو helwa:حلوة 7lw:حلو 7lwa:حلوة awy:أوي awi:أوي 2awy:أوي gedan:جدا geddan:جدا gamda:جامدة gamed:جامد gamid:جامد wa7esh:وحش we7esh:وحش we7sh:وحش mesh:مش msh:مش mosh:مش keda:كده kda:كده da:ده dah:ده di:دي de:دي eh:إيه eih:إيه leh:ليه fein:فين fen:فين ezay:إزاي bas:بس bs:بس fe:في fi:في fel:في mn:من men:من 3ala:على 3la:على 3shan:عشان 3ashan:عشان 3andy:عندي 3ndi:عندي ma3:مع mafish:مفيش mafeesh:مفيش akeed:أكيد bgd:بجد begad:بجد wallahy:والله wallahi:والله ba7eb:بحب ba7ebak:بحبك a7la:أحلى a7san:أحسن shoft:شوفت kan:كان kanet:كانت kont:كنت lesa:لسه lsa:لسه delwa2ty:دلوقتي embare7:امبارح النهارده:النهاردة اوى:أوي مشش:مش حلوه:حلوة جامده:جامدة كده:كده اوكي:okay أوكي:okay لايك:like شير:share كومنت:comment ابديت:update أبديت:update اونلاين:online أونلاين:online ريفيو:review ابلكيشن:app ميتينج:meeting""".split()
)


def norm(w):
    x = re.sub("[ـً-ْ]", "", w)
    x = re.sub(r"([^\W\d_])\1{2,}", r"\1", x)
    return LEX.get(x.lower(), x)


def tokens(s):
    return re.findall(
        r"https?://\S+|@\w+|[a-zA-Z0-9]+(?:'[a-zA-Z]+)?|[ء-يً-ْ]+|[^\s]", s
    )


def load():
    download()
    rng = random.Random(42)
    stats = {}
    frame = pd.read_csv(DATA / "words_annotated.csv", keep_default_na=False)
    lid = []
    seen = set()
    for _, g in frame.groupby("sen_id", sort=False):
        w = g.token.tolist()
        key = tuple(map(norm, w))
        if not all(z.strip() for z in w) or not set(g.categ) <= set(range(6)):
            continue
        if key in seen:
            continue
        seen.add(key)
        lid.append(
            dict(
                w=w,
                y=[[0, 1, 2, 0, 2, 2][c] for c in g.categ],
                script=[
                    ["Franco", "English", "Other", "Arabic", "Other", "Other"][c]
                    for c in g.categ
                ],
                task=0,
            )
        )
    stats["lid"] = [
        frame.sen_id.nunique(),
        len(lid),
        len(frame),
        int((frame.token.str.strip() == "").sum()),
    ]
    rng.shuffle(lid)
    sent = {}
    for part in ("test", "train"):
        df = pd.read_csv(DATA / f"ArSarcasm_{part}.csv", keep_default_na=False)
        out = []
        for r in df.itertuples():
            w = tokens(re.sub(r"@\w+|https?://\S+", " ", r.tweet.strip('" ')))
            key = tuple(map(norm, w))
            if not w or r.sentiment not in POL or key in seen:
                continue
            seen.add(key)
            out.append(dict(w=w, y=POL.index(r.sentiment), task=1, dialect=r.dialect))
        stats[part] = [
            len(df),
            len(out),
            int((df.tweet.str.strip() == "").sum()),
            int(df.tweet.duplicated().sum()),
        ]
        rng.shuffle(out)
        sent[part] = out
    full = os.getenv("FULL") == "1"
    # Reserve examples for blind annotation before splitting.
    reserve = [r for r in lid if 0 in r["y"] and 1 in r["y"]][:30]
    lid = [r for r in lid if r not in reserve]
    a, b = (lid, sent["train"]) if full else (lid[:1500], sent["train"][:1800])
    s, v = train_test_split(
        b, test_size=0.15, random_state=42, stratify=[r["y"] for r in b]
    )
    n = int(len(a) * 0.15)
    splits = {
        "train": [a[2 * n :], s],
        "val": [a[n : 2 * n], v],
        "test": [a[:n], sent["test"] if full else sent["test"][:300]],
    }
    (RUN / "audit.json").write_text(json.dumps(stats))
    return splits, reserve


if __name__ == "__main__":
    splits, reserve = load()
    print((RUN / "audit.json").read_text())
    for k, v in splits.items():
        print(k, *map(len, v))
