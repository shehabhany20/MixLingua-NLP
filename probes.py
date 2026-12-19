"""Small authored contrast sets, separate from real held-out messages."""

from predict import Analyzer
from sklearn.metrics import f1_score
import pandas as pd

examples = [
    ("positive", "الفيلم جميل جدا", "el movie جميل جدا", "el movie gamed gedan"),
    ("negative", "الفيلم وحش جدا", "el movie وحش جدا", "el movie we7esh gedan"),
    (
        "neutral",
        "الاجتماع الساعة خمسة",
        "ال meeting الساعة خمسة",
        "el meeting el sa3a 5",
    ),
    ("positive", "أنا بحب الأغنية دي", "أنا بحب ال song دي", "ana ba7eb el song di"),
    ("negative", "الخدمة سيئة جدا", "ال service سيئة جدا", "el service saye2a gedan"),
    (
        "neutral",
        "التحديث نزل النهاردة",
        "ال update نزل النهاردة",
        "el update nezel elnaharda",
    ),
    ("positive", "التطبيق ممتاز", "ال app ممتاز", "el app momtaz"),
    (
        "negative",
        "أنا مش مبسوط من الطلب",
        "أنا مش مبسوط من ال order",
        "ana mesh mabsot men el order",
    ),
    ("neutral", "الفيلم ساعتين", "ال movie ساعتين", "el movie sa3teen"),
    ("positive", "القهوة حلوة أوي", "ال coffee حلوة أوي", "el coffee 7elwa awy"),
    ("negative", "الصوت مزعج جدا", "ال sound مزعج جدا", "el sound moz3eg gedan"),
    ("neutral", "الكتاب على المكتب", "ال book على المكتب", "el book 3ala el maktab"),
]


def probe(engine):
    out = []
    for j, (label, *variants) in enumerate(examples):
        for style, text in zip(["Arabic", "Mixed", "Romanized"], variants):
            for m in ("scratch", "separate", "joint"):
                y = engine.predict(text, m)
                out.append(
                    [
                        j,
                        style,
                        text,
                        m,
                        label,
                        y["sentiment"],
                        y["normalized"],
                        " ".join(x["language"] for x in y["tokens"]),
                    ]
                )
    df = pd.DataFrame(
        out,
        columns=[
            "pair",
            "style",
            "input",
            "model",
            "intended",
            "prediction",
            "normalized",
            "tags",
        ],
    )
    print(
        pd.crosstab(
            df.model,
            df["style"],
            values=(df.intended == df.prediction).astype(int),
            aggfunc="sum",
        )
    )
    return df


if __name__ == "__main__":
    from corpus import RUN

    probe(Analyzer()).to_csv(RUN / "probes.csv", index=False)
