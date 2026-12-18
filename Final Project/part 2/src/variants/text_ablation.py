"""Separate text length and biomedical content for file 01 using matched seeds."""

import numpy as np
import pandas as pd
from common import EVAL_SPLITS, HERE, WINDOWS, load, phase_logloss, split
from evaluation.validation import components
from variants.early_blends import BASELINE_MIDTERM_WEIGHT
from models.features import embeddings, recency, tabular
from models.m01_classical import catboost
from scipy.special import expit, logit

DEST = HERE / "generated/final"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    data = load()
    results = {}
    for name in EVAL_SPLITS:
        train, ev = split(name, data)
        rows = ev.drop(columns="label")
        saved = components(name, rows, "saved")
        train_x, eval_x = tabular(train, rows, data["all"], use_text=False)
        assert train_x.shape[1] == 39
        counts = [embeddings(df.ID)[1] for df in [train, rows]]
        pred = {}
        for key in ("rates", "rates_counts"):

            def add_counts(x, count, key=key):
                if key == "rates":
                    return x
                return pd.concat([x.iloc[:, :-3], pd.DataFrame(count), x.iloc[:, -3:]], axis=1)

            tr, te = add_counts(train_x, counts[0]), add_counts(eval_x, counts[1])
            probs = [
                catboost(tr, train.label.to_numpy(), recency(train), te, seed=s)
                for s in range(3)
            ]
            if key == "rates":
                np.testing.assert_allclose(probs[0], saved.know_cb, rtol=0, atol=1e-10)
            pred[key] = np.mean(probs, axis=0)
        pred["rates_counts_pcs"] = saved.knowtext_cb.to_numpy()
        w = BASELINE_MIDTERM_WEIGHT
        mid = logit(saved.mid_file13.clip(1e-5, 1 - 1e-5).to_numpy())
        scores = {}
        for key, prob in pred.items():
            scores[key] = phase_logloss(ev, prob)
            blend = expit(w * mid + (1 - w) * logit(np.clip(prob, 1e-5, 1 - 1e-5)))
            scores["blend_" + key] = phase_logloss(ev, blend)
        results[name] = scores
        print(name, scores, flush=True)
    table = pd.DataFrame(results)
    table["forward"] = table[list(WINDOWS)].mean(axis=1)
    table.to_csv(DEST / "text_ablation.csv", float_format="%.10f")
    print(table.round(7).to_string())


if __name__ == "__main__":
    main()
