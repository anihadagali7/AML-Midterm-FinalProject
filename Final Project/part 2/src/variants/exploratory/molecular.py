"""Assess the incremental value of molecular structure on supplied Part 2 rows."""

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from common import HERE, load, split
from models.features import embeddings, recency
from models.knowledge import entity_keys
from evaluation.score_v1 import CONTROLS, controls, run, save
from evaluation.validation import components
from evaluation.splits import ALL


OUT = HERE / "generated/molecular"
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


@lru_cache(None)
def compound(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumHeavyAtoms():
        return None
    props = [
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        rdMolDescriptors.CalcNumHBD(mol),
        rdMolDescriptors.CalcNumHBA(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol),
        rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        rdMolDescriptors.CalcFractionCSP3(mol),
        Chem.GetFormalCharge(mol),
        mol.GetNumHeavyAtoms(),
    ]
    return Chem.MolToSmiles(mol), FP.GetFingerprintAsNumPy(mol), np.asarray(props)


def structure(s):
    molecules = {}
    for token in s.split(";"):
        entry = compound(token.strip()) if token.strip() else None
        if entry is not None:
            molecules[entry[0]] = entry[1:]
    if not molecules:
        return None
    bits, props = zip(*(molecules[key] for key in sorted(molecules)))
    return (
        frozenset(molecules),
        np.mean(bits, axis=0, dtype=np.float32),
        np.r_[np.mean(props, axis=0), np.max(props, axis=0)],
    )


def blocks(x, fit, query):
    scale = StandardScaler().fit(x[fit])
    return tuple(csr_matrix(np.clip(scale.transform(x[i]), -4, 4)) for i in [fit, query])


def sparse_features(items, fit, query):
    vocabulary = DictVectorizer(sort=True)
    x = vocabulary.fit_transform([items[i] for i in fit])
    y = vocabulary.transform([items[i] for i in query])
    return normalize(x), normalize(y)


class CoveredTrials:
    """Design derived from input fields. No labels, split statistics or fitted transforms here."""

    def __init__(self, rows):
        assert "label" not in rows
        assert (
            rows.groupby("trial_id")[["drug_smiles", "phase_detail"]]
            .nunique(dropna=False)
            .max()
            .max()
            == 1
        )
        unique = rows.drop_duplicates("trial_id").dropna(subset=["drug_smiles"])
        features = unique.drug_smiles.map(structure)
        self.bad = int(features.isna().sum())
        unique = unique.loc[features.notna()]
        self.ids = pd.Index(unique.trial_id)
        self.names, vectors, props = zip(*features.dropna())
        self.fp = normalize(csr_matrix(np.asarray(vectors)))
        self.props = np.stack(props)
        self.text, counts = embeddings(unique.ID)
        self.basic = np.c_[counts, np.log1p([len(k) for k in self.names])]
        self.entities = []
        for entry in entity_keys(unique):
            self.entities.append(
                {
                    (family + ":" + value): 1.0
                    for family in (
                        "disease",
                        "icd3",
                        "drug",
                        "matched_drug",
                        "target",
                        "action",
                        "pathway",
                    )
                    for value in sorted(entry[family])
                }
            )
        self.design = [{x: 1.0} for x in unique.phase_detail]

    def fit(self, train, rows):
        assert "label" not in rows and train.groupby("trial_id").label.nunique().max() == 1
        assert set(train.trial_id).isdisjoint(rows.trial_id)
        tr = train.loc[train.trial_id.isin(self.ids)].drop_duplicates("trial_id")
        fit = self.ids.get_indexer(tr.trial_id)
        row_index = self.ids.get_indexer(rows.trial_id)
        covered = row_index >= 0
        query, inverse = np.unique(row_index[covered], return_inverse=True)
        assert np.all(fit >= 0) and np.intersect1d(fit, query).size == 0

        common = [
            sparse_features(self.design, fit, query),
            sparse_features(self.entities, fit, query),
        ]
        common.append(tuple(0.15 * m for m in blocks(self.basic, fit, query)))
        for text in self.text.values():
            common.append(tuple(0.65 * normalize(m) for m in blocks(text, fit, query)))
        chemistry = [
            (self.fp[fit], self.fp[query]),
            tuple(0.10 * m for m in blocks(self.props, fit, query)),
        ]
        out = pd.DataFrame({"ID": rows.ID, "covered": covered})
        seen = set().union(*(self.names[i] for i in fit))
        out["novel"] = [i >= 0 and self.names[i].isdisjoint(seen) for i in row_index]
        for family, parts in [("control", common), ("chemical", common + chemistry)]:
            x, z = [hstack(cols, format="csr") for cols in zip(*parts)]
            model = LogisticRegression(C=0.7, max_iter=350, tol=1e-6)
            model.fit(x, tr.label, sample_weight=recency(tr))
            assert max(model.n_iter_) < model.max_iter
            out[family] = np.nan
            out.loc[covered, family] = model.decision_function(z)[inverse]
        return out


def blends(pred, old):
    mask = pred.covered.to_numpy()
    new = {}
    for ref in ("18", "24"):
        for family in ("control", "chemical"):
            for amount in (5, 15):
                key = f"{ref}_{family}_{amount}"
                new[key] = np.where(
                    mask,
                    old[ref] + amount / 100 * (pred[family].to_numpy() - old[ref]),
                    old[ref],
                )
        new[f"{ref}_delta_15"] = (
            old[ref] + 0.15 * (pred.chemical - pred.control).fillna(0).to_numpy()
        )
    return new


def main(replay=False):
    OUT.mkdir(exist_ok=True, parents=True)
    data = load()
    bank = None if replay else CoveredTrials(data["all"])
    if bank is not None:
        print(
            f"{len(bank.ids)} covered trials, {bank.bad} with no usable structure", flush=True
        )
    coverage = []

    def predict(name, train, rows, frame, old):
        path = OUT / (name + ".csv")
        if not replay:
            pred = bank.fit(train, rows)
            pred.to_csv(path, index=False)
        pred = pd.read_csv(path, float_precision="round_trip")
        assert rows.ID.equals(pred.ID) and pred.ID.is_unique
        assert pred.covered.equals(pred.chemical.notna()) and pred.covered.equals(
            pred.control.notna()
        )
        out = blends(pred, old)
        for key, logits in out.items():
            assert np.isfinite(logits).all()
            assert pd.Series(logits).groupby(rows.trial_id).nunique().max() == 1
            missing = ~pred.covered.to_numpy()
            np.testing.assert_array_equal(logits[missing], old[key[:2]][missing])
        coverage.append(
            dict(
                split=name,
                rows=len(rows),
                covered=int(pred.covered.sum()),
                novel=int(pred.novel.sum()),
                trial_overlap=len(set(train.trial_id) & set(rows.trial_id)),
            )
        )
        print(name, coverage[-1], flush=True)
        return out

    result = run(predict)
    scores, checks, phases, draws = result
    baseline = (
        pd.read_csv(HERE / "results/validation/score_v1/scores.csv", dtype={"model": str})
        .set_index("model")
        .loc[list(CONTROLS)]
    )
    np.testing.assert_allclose(scores.loc[baseline.index].score, baseline.score, atol=1e-9)
    save(OUT, result)
    tr, ev = split("test", data)
    frame = components("test", ev, "full")
    old = controls(frame, ev)
    test = predict("test", tr, ev, frame, old)
    assert len(coverage) == len(ALL) + 1 and not any(x["trial_overlap"] for x in coverage)
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    summary = []
    for key, logits in test.items():
        compared = key.replace("chemical", "control") if "chemical" in key else key[:2]
        matched = draws[key] - draws[compared]
        lo, hi = np.quantile(matched, [0.025, 0.975])
        summary.append(
            dict(
                model=key,
                score=scores.loc[key, "score"],
                beats18=(draws[key] < 0).mean(),
                beats24=(draws[key] < draws["24"]).mean(),
                comparator=compared,
                difference=scores.loc[key, "score"] - scores.loc[compared, "score"],
                fraction_better=(matched < 0).mean(),
                lower=lo,
                upper=hi,
                mean_abs_test_change=np.abs(expit(logits) - expit(old[key[:2]])).mean(),
            )
        )
    paired = pd.DataFrame(summary).sort_values("score")
    paired.to_csv(OUT / "paired.csv", index=False, float_format="%.10f")
    print(paired.to_string(index=False))
    print(rdkit.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    with threadpool_limits(limits=2):
        main(parser.parse_args().replay)
