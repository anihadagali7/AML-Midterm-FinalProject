"""Measure uncertainty from the pretrained HINT graph head's own dropout."""

import argparse
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

from hint_input_variants import DATA, HERE, PHASES, checkpoint


@torch.inference_mode()
def dropout_batch(model, molecules, codes, protocols, draws=4096):
    from HINT.model import HINT_nograph

    nodes = HINT_nograph.forward(model, molecules, codes, protocols, if_gnn=True)
    graph = model.gnn
    # The second convolution is linear. Sum the selected activations' individual
    # contributions to the last node rather than rerunning all the input encoders.
    keep = 1 - graph.dropout
    edges = model.adj[-1].eq(1)
    dims = int(edges.sum()) * graph.gc1.weight.shape[-1]
    masks = torch.quasirandom.SobolEngine(dims, scramble=True, seed=61).draw(draws)
    masks = masks.lt(keep).to(graph.gc1.weight.dtype) / keep
    contributions = []
    for row in range(len(molecules)):
        x = torch.stack([node[row] for node in nodes])
        adj = model.adj * model.generate_attention_matrx(x)
        hidden = graph.gc1(x, adj).relu()
        weights = graph.gc2.weight[:, 0]
        contributions.append((adj[-1, edges, None] * hidden[edges] * weights).flatten())
    contributions = torch.stack(contributions)
    bias = graph.gc2.bias[0] if graph.gc2.bias is not None else 0
    original = torch.sigmoid(contributions.sum(dim=1) + bias)
    sampled = torch.sigmoid(contributions @ masks.T + bias)
    return original.numpy(), sampled.mean(dim=1).numpy(), sampled.std(dim=1).numpy()


def evaluate(assets, data):
    from HINT.dataloader import icdcode_text_2_lst_of_lst, sentence2vec, smiles_txt_to_lst
    from HINT.protocol_encode import protocol2feature

    rows = []
    for phase in PHASES:
        model = checkpoint(phase, assets)
        phase_rows = data.loc[data.phase.eq(phase)].copy()
        chunks = []
        for start in range(0, len(phase_rows), 32):
            batch = phase_rows.iloc[start:start+32]
            molecules = [smiles_txt_to_lst(x) for x in batch.smiless]
            codes = [icdcode_text_2_lst_of_lst(x) for x in batch.icdcodes]
            protocols = [protocol2feature(x, sentence2vec) for x in batch.criteria]
            chunks.append(np.column_stack(dropout_batch(model, molecules, codes, protocols)))
        phase_rows[["original", "dropout", "std"]] = np.vstack(chunks)
        rows.append(phase_rows[["ID", "phase", "original", "dropout", "std"]])
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hint-source", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "generated" / "hint_dropout_trials")
    args = parser.parse_args()
    hint = args.hint_source.resolve()
    assets = args.checkpoints.resolve()
    output = args.output.resolve()
    sys.path.insert(0, str(hint))
    torch.set_num_threads(2)
    RDLogger.DisableLog("rdApp.*")
    data = pd.read_csv(DATA / "outcome_test.csv", keep_default_na=False).merge(
        pd.read_csv(DATA / "part1_only" / "hint_smiles.csv", keep_default_na=False), on="ID", validate="one_to_one",
    )
    saved = pd.read_csv(HERE / "hint_part1_submission.csv").set_index("ID").label
    template = pd.read_csv(DATA / "sample_submission.csv")
    with chdir(hint):
        scores = evaluate(assets, data).set_index("ID").loc[template.ID]
    error = np.max(np.abs(scores.original - saved.loc[scores.index]))
    if error > 1e-5:
        raise RuntimeError(f"Replaying the published checkpoint differs by {error:.8g}")
    raw = template.assign(label=scores.dropout.to_numpy())
    assert len(raw) == 1500 and raw.label.between(0, 1).all()
    output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output / "01_native_dropout.csv", index=False)
    scores.to_csv(output / "dropout_audit.csv")
    scores["delta"] = scores.dropout - scores.original
    print(f"Maximum baseline replay error {error:.8g}")
    print(scores.groupby("phase")[["original", "dropout", "std", "delta"]].mean().to_string())


if __name__ == "__main__":
    main()
