"""Pretrained biomedical sentence embeddings for every supplied row (label-free, cached).

HINT-style protocol encoding: eligibility criteria are split into individual criteria (bullets),
each embedded with a pretrained biomedical encoder, then mean-pooled separately over inclusion and
exclusion criteria. Disease and drug lists are embedded as short texts.
Output: cache/emb_<tag>.npz with arrays aligned to common.load()["all"].ID.
Usage: python -m models.embed [hf_model_name] [tag]
"""

import re
import sys

import numpy as np
import torch
from common import HERE, load
from transformers import AutoModel, AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else "NeuML/pubmedbert-base-embeddings"
TAG = sys.argv[2] if len(sys.argv) > 2 else "pubmedbert"
CACHE = HERE / "cache"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
HEADER = re.compile(r"^(inclusion|exclusion) criteria:?$", re.I)


def split_criteria(text):
    """Return (inclusion bullets, exclusion bullets); bullets are blank-line separated blocks."""
    text = text if isinstance(text, str) else ""
    parts = re.split(r"exclusion criteria:?", text, maxsplit=1, flags=re.I)
    out = []
    for part in (parts[0], parts[1] if len(parts) > 1 else ""):
        bullets = [
            " ".join(b.split()).lstrip("-*•0123456789.) ").strip()
            for b in re.split(r"\n\s*\n", part)
        ]
        out.append([b for b in bullets if len(b) > 3 and not HEADER.match(b)])
    return out


def clean_list(s):
    s = s if isinstance(s, str) else ""
    return re.sub(r"[\[\]'\"]", "", s).replace(";", ",").strip()


@torch.no_grad()
def encode(texts, tok, model, max_len, batch=128):
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    for i in range(0, len(texts), batch):
        idx = order[i : i + batch]
        enc = tok(
            [texts[j] for j in idx],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(DEVICE)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()  # mean pooling
        if (i // batch) % 200 == 0:
            print(f"  {i:,}/{len(texts):,}", flush=True)
    return out


def main():
    CACHE.mkdir(exist_ok=True)
    rows = load()["all"]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(DEVICE).eval()

    split = [split_criteria(t) for t in rows.criteria]
    sentences = sorted({s for inc, exc in split for s in inc + exc})
    print(f"{len(rows):,} rows, {len(sentences):,} unique criteria on {DEVICE}", flush=True)
    sent_vec = encode(sentences, tok, model, max_len=96)
    index = {s: i for i, s in enumerate(sentences)}

    dim = sent_vec.shape[1]

    def pool(bullets):
        return (
            sent_vec[[index[b] for b in bullets]].mean(0)
            if bullets
            else np.zeros(dim, np.float32)
        )

    short = {}
    for col, name in [("diseases_cleaned", "disease"), ("drugs", "drug")]:
        texts = [clean_list(s) or "none" for s in rows[col]]
        uniq = sorted(set(texts))
        vec = encode(uniq, tok, model, max_len=64)
        pos = {t: i for i, t in enumerate(uniq)}
        short[name] = vec[[pos[t] for t in texts]]

    np.savez_compressed(
        CACHE / f"emb_{TAG}.npz",
        ID=rows.ID.to_numpy(),
        inclusion=np.stack([pool(inc) for inc, _ in split]),
        exclusion=np.stack([pool(exc) for _, exc in split]),
        n_inclusion=np.array([len(inc) for inc, _ in split]),
        n_exclusion=np.array([len(exc) for _, exc in split]),
        **short,
    )
    print("saved", CACHE / f"emb_{TAG}.npz")


if __name__ == "__main__":
    main()
