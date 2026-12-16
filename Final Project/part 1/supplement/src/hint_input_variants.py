"""Compare input repairs using the three frozen HINT checkpoints from Q2."""

import argparse
import ast
from collections import Counter
from contextlib import chdir
import pickle
from pathlib import Path
import re
import sys
import types

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger


HERE = Path(__file__).resolve().parents[2]
DATA = HERE.parent / "data"
PHASES = ("I", "II", "III")
HEADINGS = re.compile(r"^(?:key\s+|main\s+)?(inclusion|exclusion)(?:\s+criteria)?\s*[:\-]?\s*$")
VARIANTS = (
    "01_icd_literal",
    "02_smiles_literal",
    "03_both_parsers",
    "04_icd_ancestor",
    "05_protocol_headings",
    "06_all_input_repairs",
)


def checkpoint(phase, assets):
    from HINT.molecule_encode import MPNN

    class LegacyUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("molecule_encode", "MPNN"):
                return MPNN
            if (module, name) == ("torch.nn.backends.thnn", "_get_thnn_function_backend"):
                return lambda: None
            return super().find_class(module, name)

    legacy_pickle = types.SimpleNamespace(
        __name__="hint_legacy", Unpickler=LegacyUnpickler, load=pickle.load
    )
    model = torch.load(
        assets / f"phase_{phase}.ckpt", map_location="cpu", weights_only=False,
        pickle_module=legacy_pickle,
    )
    model.to("cpu").eval().requires_grad_(False)
    for module in model.modules():
        if hasattr(module, "device"):
            module.device = torch.device("cpu")
    model.adj = model.adj.cpu()
    model.disease_encoder.padding_matrix = model.disease_encoder.padding_matrix.cpu()
    model.disease_encoder.mask_matrix = model.disease_encoder.mask_matrix.cpu()
    return model


def parse_icd(text):
    groups = ast.literal_eval(text)
    return [ast.literal_eval(group) if isinstance(group, str) else group for group in groups] or [[]]


def known_codes(groups, vocab):
    return tuple(code for group in groups for code in group if code in vocab)


def add_ancestors(groups, vocab):
    def closest(code):
        while len(code) >= 3:
            if code in vocab:
                return code
            code = code[:-1].rstrip(".")
        return None

    # Count a recovered ancestor once, and give exact codes priority over fallback codes.
    exact = set(known_codes(groups, vocab))
    recovered = dict.fromkeys(
        parent for group in groups for code in group
        if code not in vocab and (parent := closest(code)) and parent not in exact
    )
    return [*groups, list(recovered)]


def parse_smiles(text, legacy, valid):
    symbols = ast.literal_eval(text)
    # Preserve SMILES accepted by RDKit. Recover from escaped serialization only
    # when the original parser produces an invalid SMILES and the literal is valid.
    if len(symbols) != len(legacy):
        return symbols or [""]
    return [
        new if old != new and valid(new) and not valid(old) else old
        for old, new in zip(legacy, symbols, strict=True)
    ]


def choose_sections(text):
    from HINT.protocol_encode import clean_protocol, split_protocol

    lines = clean_protocol(text)
    headings = [
        (index, match[1]) for index, line in enumerate(lines)
        if (match := HEADINGS.fullmatch(line))
    ]
    if [kind for _, kind in headings] == ["inclusion", "exclusion"]:
        inc, exc = (index for index, _ in headings)
        return lines[inc:exc], lines[exc:]
    return split_protocol(text)


def protocol_features(sections, cache):
    return tuple(
        torch.stack([cache[line] for line in part])
        for part in (sections[0], sections[-1])
    )


def batch_predict(model, batch):
    molecules, codes, criteria = zip(*batch, strict=True)
    return torch.sigmoid(model(molecules, codes, criteria).reshape(-1)).numpy()


@torch.inference_mode()
def evaluate(assets, rows, audit):
    from functools import cache

    from HINT.dataloader import icdcode_text_2_lst_of_lst, sentence2vec, smiles_txt_to_lst
    from HINT.protocol_encode import protocol2feature, split_protocol

    @cache
    def valid(smiles):
        return bool(smiles) and Chem.MolFromSmiles(smiles) is not None

    RDLogger.DisableLog("rdApp.*")
    baseline = pd.Series(index=rows.ID, dtype=float)
    predictions = {variant: baseline.copy() for variant in VARIANTS}
    for phase in PHASES:
        model = checkpoint(phase, assets)
        vocab = model.disease_encoder.code2index
        phase_rows = rows.loc[rows.phase == phase]
        for start in range(0, len(phase_rows), 32):
            original = []
            changes = {variant: [] for variant in VARIANTS}
            inputs = phase_rows.iloc[start:start + 32]
            for index, row in enumerate(inputs.itertuples()):
                old_smiles = smiles_txt_to_lst(row.smiless)
                old_icd = icdcode_text_2_lst_of_lst(row.icdcodes)
                old_sections = split_protocol(row.criteria)
                old_protocol = protocol2feature(row.criteria, sentence2vec)
                new_smiles = parse_smiles(row.smiless, old_smiles, valid)
                new_icd = parse_icd(row.icdcodes)
                ancestors = add_ancestors(new_icd, vocab)
                headed = choose_sections(row.criteria)
                use_headed = headed != old_sections and all(
                    sentence in sentence2vec for part in headed for sentence in part
                )
                new_protocol = protocol_features(headed, sentence2vec) if use_headed else old_protocol
                fix_smiles = old_smiles != new_smiles
                fix_icd = known_codes(old_icd, vocab) != known_codes(new_icd, vocab)
                fix_ancestor = known_codes(new_icd, vocab) != known_codes(ancestors, vocab)
                audit[phase, "icd_parse_differences"] += old_icd != new_icd
                audit[phase, "icd_known_changes"] += fix_icd
                audit[phase, "icd_no_known_codes_before"] += not known_codes(old_icd, vocab)
                audit[phase, "icd_no_known_codes_after_ancestor"] += not known_codes(ancestors, vocab)
                audit[phase, "icd_added_ancestors"] += fix_ancestor
                audit[phase, "smiles_parse_differences"] += ast.literal_eval(row.smiless) != old_smiles
                audit[phase, "smiles_recovered_rows"] += fix_smiles
                audit[phase, "protocol_changed"] += use_headed
                original.append((old_smiles, old_icd, old_protocol))
                variants = (
                    (fix_icd, old_smiles, new_icd, old_protocol),
                    (fix_smiles, new_smiles, old_icd, old_protocol),
                    (fix_icd or fix_smiles, new_smiles, new_icd, old_protocol),
                    (fix_icd or fix_ancestor, old_smiles, ancestors, old_protocol),
                    (use_headed, old_smiles, old_icd, new_protocol),
                    (fix_icd or fix_smiles or fix_ancestor or use_headed,
                     new_smiles, ancestors, new_protocol),
                )
                for name, (changed, *features) in zip(VARIANTS, variants, strict=True):
                    if changed:
                        changes[name].append((index, features))
            probabilities = batch_predict(model, original)
            baseline.loc[inputs.ID] = probabilities
            for name, changes_for_variant in changes.items():
                values = probabilities.copy()
                if changes_for_variant:
                    indices, features = zip(*changes_for_variant, strict=True)
                    values[list(indices)] = batch_predict(model, features)
                predictions[name].loc[inputs.ID] = values
        print(f"Phase {phase}: {len(phase_rows)} rows and all variants scored", flush=True)
    return baseline, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hint-source", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "generated" / "hint_input_trials")
    args = parser.parse_args()
    hint_source = args.hint_source.resolve()
    assets = args.checkpoints.resolve()
    output = args.output.resolve()
    sys.path.insert(0, str(hint_source))
    torch.set_num_threads(2)
    rows = pd.read_csv(DATA / "outcome_test.csv", keep_default_na=False).merge(
        pd.read_csv(DATA / "part1_only" / "hint_smiles.csv", keep_default_na=False),
        on="ID", validate="one_to_one",
    )
    saved = pd.read_csv(HERE / "hint_part1_submission.csv").set_index("ID").label
    template = pd.read_csv(DATA / "sample_submission.csv")
    assert set(rows.ID) == set(saved.index) == set(template.ID)
    assert rows.phase.value_counts().to_dict() == dict.fromkeys(PHASES, 500)
    audit = Counter()
    with chdir(hint_source):
        baseline, predictions = evaluate(assets, rows, audit)
    replay_error = (baseline - saved).abs().max()
    print(f"Max absolute replay error vs. submitted HINT: {replay_error:.8g}")
    if replay_error > 1e-5:
        raise RuntimeError("Baseline replay differs from the committed HINT submission")

    output.mkdir(parents=True, exist_ok=True)
    rows = rows.set_index("ID")
    summary = []
    exported = {"submitted_hint": saved}
    for name, variant in predictions.items():
        variant = variant.where((variant - baseline).abs() > 1e-5, saved)
        equivalent = next((other for other, score in exported.items() if variant.equals(score)), "")
        if not equivalent:
            submission = template.assign(label=variant.loc[template.ID].to_numpy())
            assert len(submission) == 1500 and submission.label.between(0, 1).all()
            submission.to_csv(output / f"{name}.csv", index=False)
            exported[name] = variant
        for phase in (*PHASES, "all"):
            ids = rows.index if phase == "all" else rows.index[rows.phase == phase]
            shift = (variant - saved).loc[ids]
            old, new = saved.loc[ids], variant.loc[ids]
            delta_if_failure = np.log1p(-old) - np.log1p(-new)
            delta_if_success = np.log(old) - np.log(new)
            summary.append({
                "variant": name,
                "phase": phase,
                "same_as": equivalent,
                "changed_rows": int(shift.ne(0).sum()),
                "mean_delta": shift.mean(),
                "mean_abs_delta": shift.abs().mean(),
                "max_abs_delta": shift.abs().max(),
                "best_possible_loss_delta": np.minimum(delta_if_failure, delta_if_success).mean(),
                "worst_possible_loss_delta": np.maximum(delta_if_failure, delta_if_success).mean(),
            })
    pd.DataFrame(summary).to_csv(output / "variant_summary.csv", index=False)
    pd.Series(audit).unstack().rename_axis("phase").to_csv(output / "input_audit.csv")
    print(pd.DataFrame(summary).query("phase == 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
