"""Experimental validation proxy. Uses course labels and approximates missing SMILES."""

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import chdir
from functools import cache
from pathlib import Path
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from scipy.special import logit

from hint_input_variants import DATA, HERE, PHASES, checkpoint, batch_predict, parse_icd
from hint_dropout import dropout_batch
from hint_prior_shift import intercept_for_mean, phase_priors


@cache
def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol is not None and mol.GetNumAtoms() else None

@cache
def drug_names(values):
    return tuple(dict.fromkeys(
        x.strip().lower() for x in ast.literal_eval(values)
        if x.strip() and not re.search(r"\bplacebo\b", x, re.I)
    ))


def prepare_data():
    test = pd.read_csv(DATA / "outcome_test.csv", keep_default_na=False).merge(
        pd.read_csv(DATA / "part1_only" / "hint_smiles.csv", keep_default_na=False), on="ID", validate="one_to_one",
    )
    mapping = defaultdict(Counter)
    for row in test.itertuples():
        names = drug_names(row.drugs)
        molecules = {canonical(s) for s in ast.literal_eval(row.smiless)} - {None}
        if len(names) == len(molecules) == 1:
            mapping[names[0]][next(iter(molecules))] += 1
    stable = {drug: next(iter(values)) for drug, values in mapping.items() if len(values) == 1}
    hist = pd.concat(
        [pd.read_csv(DATA / f"outcome_{split}.csv", keep_default_na=False) for split in ("train", "val")],
        ignore_index=True,
    )
    hist["start_year"] = pd.to_numeric(hist.start_year, errors="coerce")
    ext = hist.loc[hist.start_year.between(2008, 2013)].copy()
    # Full latest window, plus deterministic subsamples of the two earlier windows.
    pieces = [ext.loc[ext.start_year.ge(2012)]]
    for begin in (2008, 2010):
        early = ext.loc[ext.start_year.between(begin, begin + 1)]
        pieces.extend(q.sample(n=min(len(q), 200), random_state=531) for _, q in early.groupby("phase"))
    selected = pd.concat(pieces, ignore_index=True)
    selected["source"] = "historical"
    test["source"] = "test"
    both = pd.concat([selected, test], ignore_index=True)

    def molecule_choices(row):
        observed = [item.strip() for item in re.split(r"[;|]", row.drug_smiles)]
        observed = [m for s in observed if (m := canonical(s))]
        matched = [stable[n] for n in drug_names(row.drugs) if n in stable]
        return list(dict.fromkeys([*observed, *matched])) or ["?"]

    both["molecules"] = [molecule_choices(row) for row in both.itertuples()]
    return both


def add_embeddings(data, staff_cache, biobert, scratch):
    from HINT.protocol_encode import split_protocol
    from transformers import BertModel, BertTokenizerFast

    torch.set_num_threads(6)
    model = BertModel.from_pretrained(biobert, local_files_only=True).eval()
    tokenizer = BertTokenizerFast(vocab_file=str(biobert / "vocab.txt"), do_lower_case=True)
    with staff_cache.open("rb") as f:
        staff = pickle.load(f)
    required = {s for criteria in data.criteria for section in split_protocol(criteria) for s in section}
    missing = sorted(required.difference(staff))
    tokens = tokenizer(missing, truncation=True, max_length=512, return_attention_mask=False, return_token_type_ids=False)
    def embed(items):
        batch = tokenizer.pad(
            [{"input_ids": token_ids} for _, token_ids in items],
            padding=True, return_attention_mask=True, return_tensors="pt",
        )
        mask = batch["attention_mask"][:, :, None]
        hidden = model(**batch, token_type_ids=torch.ones_like(batch["input_ids"])).last_hidden_state
        return ((hidden * mask).sum(1) / mask.sum(1)).cpu().contiguous()

    checks = list(staff)[::len(staff) // 24][:24]
    check_tokens = tokenizer(checks, truncation=True, max_length=512)["input_ids"]
    with torch.inference_mode():
        regenerated = embed(list(zip(checks, check_tokens, strict=True)))
    max_error = (regenerated - torch.stack([staff[key] for key in checks])).abs().max().item()
    if max_error > 1e-4:
        raise RuntimeError(f"BioBERT sample does not reproduce the staff cache ({max_error:.8g})")
    print(f"Max BioBERT error on 24 staff embeddings: {max_error:.8g}", flush=True)

    work = sorted(zip(missing, tokens["input_ids"], strict=True), key=lambda item: (len(item[1]), item[0]))
    print("Historical BioBERT", len(staff), "staff embeddings,", len(work), "to reproduce", flush=True)
    start = time.monotonic()
    custom = {}
    with torch.inference_mode():
        i = 0
        while i < len(work):
            j = min(i + 128, len(work))
            while (j - i) * len(work[j - 1][1]) > 4096:
                j = i + (j - i) // 2
            vectors = embed(work[i:j])
            custom.update({sentence: v.clone() for (sentence, _), v in zip(work[i:j], vectors, strict=True)})
            i = j
            if i % 2048 < 128 or i == len(work):
                print("Embedded", i, "/", len(work), "in", round(time.monotonic() - start), "s", flush=True)
    with (scratch / "historical_embeddings.pkl").open("wb") as f:
        pickle.dump(custom, f)


def score(data, checkpoints, scratch):
    from HINT.dataloader import sentence2vec
    from HINT.protocol_encode import split_protocol

    with (scratch / "historical_embeddings.pkl").open("rb") as f:
        sentence2vec.update(pickle.load(f))
    torch.set_num_threads(2)
    scores = []
    with torch.inference_mode():
        for phase in PHASES:
            model = checkpoint(phase, checkpoints)
            part = data.loc[data.phase.eq(phase)].copy()
            full, no_molecule, drop = [], [], []
            for offset in range(0, len(part), 32):
                batch = []
                for row in part.iloc[offset:offset + 32].itertuples():
                    sections = split_protocol(row.criteria)
                    protocol = tuple(
                        torch.stack([sentence2vec[s] for s in section])
                        if section else torch.zeros(1, 768)
                        for section in (sections[0], sections[-1])
                    )
                    batch.append((row.molecules, parse_icd(row.icdcodes), protocol))
                original, dropped, _ = dropout_batch(model, *zip(*batch, strict=True))
                full.extend(original)
                drop.extend(dropped)
                no_molecule.extend(batch_predict(model, [(["?"], c, t) for _, c, t in batch]))
            part["proxy"] = full
            part["proxy_no_molecule"] = no_molecule
            part["proxy_dropout"] = drop
            part["has_smiles"] = part.molecules.map(lambda xs: xs[0] != "?")
            scores.append(part[[
                "ID", "phase", "start_year", "label", "source", "has_smiles", "proxy",
                "proxy_no_molecule", "proxy_dropout",
            ]])
            print("Scored", phase, len(part), flush=True)
    pd.concat(scores).to_csv(scratch / "historical_proxy.csv", index=False)


def summarize(scratch, output):
    scores = pd.read_csv(scratch / "historical_proxy.csv")
    test = scores.loc[scores.source.eq("test")].drop(columns="label").merge(
        pd.read_csv(HERE / "hint_part1_submission.csv"), on="ID", validate="one_to_one",
    )
    fidelity = []
    for phase, rows in test.groupby("phase"):
        for name in ("proxy", "proxy_no_molecule"):
            fidelity.append({
                "phase": phase, "variant": name, "correlation": rows[name].corr(rows.label),
                "mean_absolute_error": (rows[name] - rows.label).abs().mean(),
                "mean": rows[name].mean(), "with_smiles_proxy": int(rows.has_smiles.sum()),
            })
    pd.DataFrame(fidelity).to_csv(output / "test_proxy_fidelity.csv", index=False)

    history = pd.concat([
        pd.read_csv(DATA / f"outcome_{split}.csv", usecols=["start_year", "phase", "label"])
        for split in ("train", "val")
    ])
    historical_scores = scores.loc[scores.source.eq("historical")]
    comparisons = []
    for cutoff in (2007, 2009, 2011):
        prior = phase_priors(history, cutoff)["recency_tau3"]
        window = historical_scores.loc[historical_scores.start_year.between(cutoff + 1, cutoff + 2)]
        for phase, rows in window.groupby("phase"):
            z = logit(rows.proxy.to_numpy())
            z0 = logit(rows.proxy_no_molecule.to_numpy())
            dropped = logit(rows.proxy_dropout.to_numpy())
            baseline_mean = rows.proxy.mean()
            no_molecule_mean = rows.proxy_no_molecule.mean()
            target = (baseline_mean + prior.loc[phase]) / 2
            target_without_molecules = (no_molecule_mean + prior.loc[phase]) / 2
            candidates = {
                "native": z, "native_dropout": dropped,
                "dropout_same_mean": dropped + intercept_for_mean(dropped, baseline_mean),
                "half_prior": z + intercept_for_mean(z, target),
                "no_molecule_half_prior": z0 + intercept_for_mean(z0, target_without_molecules),
                "no_molecule_native": z0,
            }
            for scale in (0.75,1.25,1.5):
                scaled, scaled_no_molecule = scale * z, scale * z0
                candidates[f"scale_{scale}"] = scaled + intercept_for_mean(scaled, target)
                candidates[f"same_mean_scale_{scale}"] = scaled + intercept_for_mean(scaled, baseline_mean)
                candidates[f"no_molecule_same_mean_scale_{scale}"] = (
                    scaled_no_molecule + intercept_for_mean(scaled_no_molecule, no_molecule_mean)
                )

            def loss(logits):
                return np.mean(np.logaddexp(0, logits) - rows.label.to_numpy() * logits)

            baseline_loss = loss(z)
            calibrated_loss = loss(candidates["half_prior"])
            for name, logits in candidates.items():
                candidate_loss = loss(logits)
                comparisons.append({
                    "through": cutoff, "phase": phase, "n": len(rows), "rate": rows.label.mean(),
                    "raw": baseline_mean, "forecast": prior.loc[phase], "recipe": name,
                    "loss": candidate_loss, "delta": candidate_loss - baseline_loss,
                    "delta_vs_half_prior": candidate_loss - calibrated_loss,
                })
    pd.DataFrame(comparisons).to_csv(output / "proxy_window_results.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "score", "summarize"))
    parser.add_argument("--hint-source", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--biobert", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "generated" / "hint_proxy_results")
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    if args.stage == "summarize":
        args.output.mkdir(parents=True, exist_ok=True)
        summarize(scratch, args.output)
        return
    if args.hint_source is None or (args.stage == "encode" and args.biobert is None) or (
        args.stage == "score" and args.checkpoints is None
    ):
        parser.error("encode needs --hint-source and --biobert, score needs --hint-source and --checkpoints")
    hint = args.hint_source.resolve()
    sys.path.insert(0, str(hint))
    RDLogger.DisableLog("rdApp.*")
    data = prepare_data()
    if args.stage == "encode":
        add_embeddings(
            data.loc[data.source.eq("historical")], hint / "data/sentence2embedding.pkl",
            args.biobert.resolve(), scratch,
        )
    else:
        checkpoints = args.checkpoints.resolve()
        with chdir(hint):
            score(data, checkpoints, scratch)


if __name__ == "__main__":
    main()
