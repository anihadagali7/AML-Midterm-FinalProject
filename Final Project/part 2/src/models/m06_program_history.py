"""Add cross-fitted drug-program histories to the protocol stack."""

import argparse
from collections import defaultdict
from functools import partial
from itertools import product

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from common import PHASES, run
from models.knowledge import entity_keys
from models.m05_protocol_stack import protocol_features
from sklearn.model_selection import GroupKFold


def program_keys(rows):
    """Match related programs at four levels, from a drug to a target and ICD category."""
    keys = []
    for row in entity_keys(rows):
        drugs = {
            drug
            for drug in row["drug"] | row["matched_drug"]
            if "placebo" not in drug and drug != "control"
        }
        keys.append(
            {
                "drug": drugs,
                "drug_disease": set(product(drugs, row["disease"])),
                "drug_icd": set(product(drugs, row["icd3"])),
                "target_icd": set(product(row["target"], row["icd3"])),
            }
        )
    return keys


def history_features(train, ev):
    """Return training rows first, followed by rows to score, with no self-labels."""
    tr_keys, ev_keys = program_keys(train), program_keys(ev)
    y = train.label.to_numpy()
    phase = {p: i for i, p in enumerate(PHASES)}
    phases = train.phase.map(phase).to_numpy()
    years = train.start_year.fillna(train.start_year.median()).to_numpy()
    recent = np.exp((years - years.max()) / 3)

    def encode(ref, query, query_keys):
        # Each treatment/indication pair has a count and success mass by phase.
        history = defaultdict(lambda: np.zeros((3, 3)))
        for i in ref:
            for family, terms in tr_keys[i].items():
                for term in terms:
                    history[family, term][phases[i]] += (1, recent[i], y[i] * recent[i])
        total = np.bincount(phases[ref], weights=recent[ref], minlength=3)
        successes = np.bincount(phases[ref], weights=y[ref] * recent[ref], minlength=3)
        prior = (successes + 0.5) / (total + 1)

        records = []
        for i, keys in zip(query, query_keys):
            own_phase = phase[i]
            record = {}
            for family, terms in keys.items():
                matches = [
                    history[family, term] for term in sorted(terms) if (family, term) in history
                ]
                counts = (
                    np.max([stats[:, 0] for stats in matches], axis=0)
                    if matches
                    else np.zeros(3)
                )
                # Use each program's own denominator when forming success rates.
                rates = [
                    (stats[:, 2] - prior * stats[:, 1]) / (stats[:, 1] + 2) for stats in matches
                ]
                effects = np.mean(rates, axis=0) if rates else np.zeros(3)
                record[f"{family}_coverage"] = len(matches) / max(1, len(terms))
                record[f"{family}_own_count"] = np.log1p(counts[own_phase])
                for j, ph in enumerate(PHASES):
                    record[f"{family}_{ph}_count"] = np.log1p(counts[j])
                    record[f"{family}_{ph}_effect"] = effects[j]
            records.append(record)
        return pd.DataFrame(records)

    # Holding out whole trials prevents the other phase of a mixed design
    # from exposing the same outcome to the encoder.
    oof = []
    for fit, held in GroupKFold(5).split(train, groups=train.trial_id):
        features = encode(fit, train.phase.iloc[held], [tr_keys[i] for i in held])
        oof.append(features.set_axis(held))

    # Evaluation rows can use every label in the fitting split.
    tests = encode(np.arange(len(train)), ev.phase, ev_keys)
    return pd.concat([pd.concat(oof).sort_index(), tests], ignore_index=True)


def fit_predict(train, ev, _all_rows, include_history=True):
    design, text, knowledge, weights = protocol_features(train, ev)
    parts = [text, knowledge]
    prefix = "program" if include_history else "program_control"
    if include_history:
        parts.append(history_features(train, ev))

    n_train = len(train)
    y = train.label.to_numpy()
    model_options = dict(
        iterations=650,
        depth=5,
        learning_rate=0.035,
        l2_leaf_reg=8,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )

    # Train the same two seeds with and without start year.
    out = {}
    for suffix, design_features in (("tree", design.drop(columns="year")), ("year", design)):
        features = pd.concat([design_features, *parts], axis=1)
        probabilities = []
        for seed in (71, 157):
            model = CatBoostClassifier(**model_options, random_seed=seed)
            model.fit(features.iloc[:n_train], y, sample_weight=weights)
            probabilities.append(model.predict_proba(features.iloc[n_train:])[:, 1])
        out[f"{prefix}_{suffix}"] = np.mean(probabilities, axis=0)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run matched models with program history omitted.",
    )
    if parser.parse_args().ablation:
        run("program_ablation", partial(fit_predict, include_history=False))
    else:
        run("program_history", fit_predict)
