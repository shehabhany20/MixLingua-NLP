"""Interactive inference using the fitted MixLingua networks."""

import json
from html import escape
from threading import RLock

import pandas as pd
import streamlit as st

st.set_page_config(page_title="MixLingua · Language lab", page_icon="💬", layout="wide")
st.markdown(
    """<style>
.block-container{max-width:1120px;padding:3.5rem 1.4rem 3rem}
[data-testid="stVerticalBlockBorderWrapper"]{background:white}
.eyebrow{font-size:.78rem;color:#06746e;font-weight:750;letter-spacing:.14em}
h1{letter-spacing:-.045em}
.token{display:inline-block;border-radius:8px;padding:.38rem .7rem;margin:3px 4px 3px 0;font-size:1.1rem;font-weight:600}
.token small{font:600 .68rem system-ui;margin-left:7px;vertical-align:middle}
.AR{color:#00594e;background:#d7f4ea}.EN{color:#254c9e;background:#e3ecff}.OTHER{color:#734400;background:#ffefce}
.normal{font-size:1.4rem;line-height:1.6;overflow-wrap:anywhere}
.bar{background:#edf1f6;border-radius:7px;height:8px;overflow:hidden;margin:5px 0 15px}
.score{display:flex;justify-content:space-between;font-size:.88rem}
</style>""",
    unsafe_allow_html=True,
)
MODELS = {
    "Separate mBERT": "separate",
    "Joint mBERT": "joint",
    "Scratch Transformer": "scratch",
}
ALL = "Compare all three"
EXAMPLES = [
    "el movie كانت gamda gedan",
    "أنا مش مبسوط من ال order",
    "ال meeting الساعة خمسة",
]
COLORS = {"positive": "#08756f", "negative": "#bf4e46", "neutral": "#527096"}


@st.cache_resource(show_spinner=False)
def resources():
    from predict import Analyzer

    return Analyzer(), RLock()


def fill(value):
    st.session_state.message = value
    st.session_state.pop("last", None)


def show_scores(name, result):
    st.markdown("**" + name + "**")
    label = result["sentiment"]
    st.markdown(
        f'<h3 style="color:{COLORS[label]};padding:0 0 12px">{label.title()}</h3>',
        unsafe_allow_html=True,
    )
    for key in ("positive", "neutral", "negative"):
        val = result["scores"][key]
        st.markdown(
            f'<div class="score"><span>{key.title()}</span><b>{val:.1%}</b></div><div class="bar"><div style="height:100%;background:{COLORS[key]};width:{val*100}%"></div></div>',
            unsafe_allow_html=True,
        )


st.markdown(
    '<div class="eyebrow">NLP &nbsp; / &nbsp; LANGUAGE LAB</div>',
    unsafe_allow_html=True,
)
st.title("MixLingua")
st.write(
    "Identify Arabic, English and Franco words, normalize spelling and compare sentiment predictions."
)
if "message" not in st.session_state:
    fill(EXAMPLES[0])
with st.container(border=True):
    a, b = st.columns([3, 2])
    text = a.text_area(
        "Your message  ·  اكتب جملة", key="message", height=100, max_chars=1200
    )
    choice = b.selectbox("Model", [ALL, *MODELS])
    go = b.button("Analyze message", type="primary", width="stretch")
    ex = st.columns(3)
    for col, title, sample in zip(
        ex, ["Movie review", "Delivery feedback", "Meeting time"], EXAMPLES
    ):
        col.button(title, on_click=fill, args=(sample,), width="stretch")
st.caption(
    "First use of mBERT downloads its base weights (~682 MiB). Scratch Transformer runs without this download."
)
if go:
    st.session_state.pop("last", None)
    if not text.strip():
        st.warning("Enter a message first. اكتب جملة الأول.")
    else:
        results = {}
        with st.spinner("Loading model weights and analyzing your message…"):
            engine, lock = resources()
            for name in ([*MODELS] if choice == ALL else [choice]):
                try:
                    with lock:
                        results[name] = engine.predict(text, MODELS[name])
                except ValueError as error:
                    st.warning(f"{name} · {error}")
                except (OSError, RuntimeError, ImportError, AttributeError) as error:
                    st.error(
                        f"{name} could not load. Check the internet connection and model files, or use Scratch Transformer."
                    )
                    with st.expander("Diagnostic details · " + name):
                        st.text(str(error)[:450])
        if results:
            st.session_state.last = (text, choice, results)
last = st.session_state.get("last")
if last and last[:2] == (text, choice):
    results = last[2]
    first = next(iter(results.values()))
    st.subheader("Normalized message")
    st.markdown(
        '<div class="normal" dir="auto">' + escape(first["normalized"]) + "</div>",
        unsafe_allow_html=True,
    )
    st.subheader("Sentiment")
    for col, (name, r) in zip(st.columns(len(results)), results.items()):
        with col, st.container(border=True):
            show_scores(name, r)
    st.caption(
        "Model scores can be wrong, especially on short mixed messages. Neutral predictions are common."
    )
    st.subheader("Word-level language")
    st.caption(
        "AR  Arabic or Franco      •      EN  English      •      OTHER  Names, punctuation or other languages"
    )
    rows = pd.DataFrame(
        [{"Word": x["word"], "Normalized": x["normalized"]} for x in first["tokens"]]
    )
    for name, r in results.items():
        st.markdown("**" + name + "**")
        tags = r["tokens"]
        rows[name] = [x["language"] for x in tags]
        st.markdown(
            "".join(
                f'<span class="token {x["language"]}"><bdi>{escape(x["word"])}</bdi><small>{x["language"]}</small></span>'
                for x in tags
            ),
            unsafe_allow_html=True,
        )
    with st.expander("View aligned words and predictions"):
        st.dataframe(rows, hide_index=True, width="stretch")
    st.download_button(
        "Download results · JSON",
        json.dumps(dict(input=text, results=results), ensure_ascii=False, indent=2),
        "MixLingua_predictions.json",
        "application/json",
    )
elif last:
    st.info("The input changed. Analyze again to refresh the predictions.")
with st.expander("How it works"):
    st.write(
        "The scratch Transformer uses word and character features. Separate mBERT uses two independently adapted encoders. Joint mBERT shares one adapted encoder across the two tasks. A spelling dictionary normalizes the message for all three."
    )
    st.write(
        "URLs and mentions are skipped. Use short messages under 128 words and 128 WordPieces including special tokens. Uploaded weights are never requested."
    )
