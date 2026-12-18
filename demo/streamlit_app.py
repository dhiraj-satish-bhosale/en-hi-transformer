import sys
from pathlib import Path

import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import DEFAULT_MODEL, generate, open_model

st.set_page_config(page_title="English to Hindi on a 4 GB GPU", page_icon="🌐")
st.title("English to Hindi on a 4 GB GPU")
st.markdown(
    "A **19.7M-parameter** encoder-decoder Transformer trained from scratch on a laptop "
    "RTX 2050 with 4 GB VRAM, on 1,384,868 cleaned IIT Bombay English-Hindi pairs. "
    "Test **BLEU 11.95**, **chrF 37.44** on all 2,507 official test pairs (greedy decoding). "
    "Expect honest errors: names, dates and quantities deserve a human check. "
    "[Code, weights, training logs and evaluation](https://github.com/dhiraj-satish-bhosale/en-hi-transformer)"
)


@st.cache_resource
def load():
    return open_model(DEFAULT_MODEL, torch.device("cpu"))


model, toks = load()
examples = [
    "India is a beautiful country.",
    "The children are playing in the park.",
    "The government has announced a new policy.",
    "He did not attend the meeting.",
    "The price of petrol has increased.",
    "The meeting will be held on Monday.",
]
choice = st.selectbox("Try an example, or write your own below", [""] + examples)
text = st.text_area("English", value=choice, placeholder="Type an English sentence...")
beam = st.slider("Beam size", 1, 8, 4)
if st.button("Translate", type="primary") and text.strip():
    src = toks[0].encode(" ".join(text.split())).ids
    try:
        out = generate(model, [src], toks, torch.device("cpu"), beam)[0]
        st.markdown("**Hindi**")
        st.success(out)
    except ValueError as exc:
        st.error(str(exc))
