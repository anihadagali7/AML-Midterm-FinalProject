# Part 1, Question 1: HINT architecture, inputs, and how it differs from our Midterm model

Sources: Fu et al., "HINT: Hierarchical interaction network for clinical-trial-outcome
predictions", *Patterns* 3(4), 2022 (Method section, Eqs. 5-15, Fig. 5), and the provided
[HINT notebook](../assignment/HINT_Final_Project.ipynb). Midterm details are from our Midterm Part 2 report.

## Input features

HINT represents one trial as a treatment set, a target disease set, and the trial's eligibility criteria. It predicts
ŷ = f_θ(M, D, C), the probability that the trial meets its primary endpoint (Eq. 4).

| Input | Raw form (column in our data) | Encoder | Embedding |
| --- | --- | --- | --- |
| Drug molecules M | SMILES strings (`smiless` in `hint_smiles.csv`) | Message-passing neural network (MPNN) over the molecular graph; the paper also allows a Morgan fingerprint. Embeddings are averaged across the trial's drugs (Eq. 5) | h_m |
| Diseases D | ICD-10 codes (`icdcodes`) | GRAM, a graph-attention embedding over the ICD code hierarchy, averaged across the trial's diseases (Eq. 6) | h_d |
| Eligibility criteria C | Free-text inclusion/exclusion criteria (`criteria`) | Split into individual criteria; each sentence is embedded with a clinical BERT (the paper uses ClinicalBERT; the notebook loads cached BioBERT embeddings), then aggregated (Eq. 7) | h_p |

HINT also uses outside knowledge that is not in our CSVs. An ADMET encoder is pretrained on public wet-lab data
for absorption, distribution, metabolism, excretion and toxicity, with five outputs h_A … h_T. A disease-risk
encoder (h_R) is pretrained on historical success rates of trials for the same disease. If a trial's molecule is
missing, an imputation module estimates h_m from h_d and h_p.

## Architecture

1. **Input nodes:** h_m, h_d and h_p from the encoders above.
2. **Knowledge nodes:** the five ADMET embeddings computed from h_m, plus disease risk h_R computed from h_d.
   These two encoders are pretrained before the outcome model is trained.
3. **Aggregation nodes:** each of these is a small neural network.
   - Pharmacokinetics h_PK combines the five ADMET nodes (Eq. 8).
   - Interaction h_I combines drug, disease and criteria: h_I = I(h_m, h_d, h_p) (Eq. 9).
   - Augmented interaction h_V combines h_R and h_I (Eq. 10).
   - Prediction node h_pred combines h_PK and h_V (Eq. 11).
4. **Dynamic attentive graph neural network (GNN):** the K = 13 node embeddings are stacked into H⁽⁰⁾ (Eq. 12)
   and refined over L layers of a graph convolutional network on the fixed trial-component graph A:
   H⁽ˡ⁾ = ReLU(B⁽ˡ⁾ + (V ⊙ A) H⁽ˡ⁻¹⁾ W⁽ˡ⁾) (Eq. 13). V is a learned attention matrix: each edge weight
   V_ij comes from a two-layer network applied to the two endpoint embeddings (Eq. 14). This lets the model
   decide which component interactions matter for each trial.
5. **Output:** ŷ = sigmoid(FC(h_pred⁽ᴸ⁾)). The model is trained end to end with binary cross-entropy (Eq. 15).

A **separate model is trained for each phase**. The paper uses a time split: training and validation trials
were completed before 2014, and test trials started after that. It reports test F1 of 0.665, 0.620 and 0.847 and
ROC-AUC of 0.576, 0.645 and 0.723 for Phases I, II and III.

## How HINT differs from our Midterm model

Our Midterm submission (Kaggle log loss 0.58465) is a classical-ML probability blend:
0.70 × P₁₀ + 0.30 × P_early. P₁₀ averages two stacks:
- an eight-model logistic stack with recency weighting, using a 3-year time constant;
- a stack with faster recency weighting (2-year time constant) plus neighborhood estimates.

The eight base models are:
- logistic regressions on TF-IDF features from eligibility text, disease text, drug names, ICD codes, drug
  annotations and trial metadata;
- naive Bayes on the eligibility text;
- k-nearest-neighbors on the eligibility text.

A logistic meta-learner combines them, trained on trial-grouped out-of-fold predictions. P_early mixes
logistic text models with depth-6 and depth-8 CatBoost models.

| Aspect | HINT | Our Midterm model |
| --- | --- | --- |
| Model family | Deep, end-to-end neural network with a GNN | Classical ML: linear models, naive Bayes, kNN, gradient-boosted trees; stacking and blending |
| Text representation | Pretrained clinical BERT sentence embeddings, aggregated per criterion | Sparse bag of words and bigrams (TF-IDF); no pretrained language model |
| Drugs | Molecular graphs (SMILES) through an MPNN, plus pretrained ADMET properties | Drug names and supplied annotations (targets, actions, pathways) as text; Morgan fingerprints were tried and dropped because they did not help reliably and test drug coverage is lower (39% vs 46%) |
| Diseases | ICD codes through GRAM, which uses the code hierarchy, plus a historical disease-risk encoder | Disease names and ICD codes as flat tokens |
| External knowledge | ADMET datasets and historical trial success rates (pretraining) | None; only the supplied CSVs |
| Feature interactions | Modeled explicitly: learned interaction nodes plus attention over a 13-node graph | Implicit: trees and the meta-learner combine per-source predictions; there are no learned cross-source interaction features |
| Phases | One model per phase | One shared model with phase indicators, so evidence is shared across phases (Phase I has few rows) |
| Distribution shift over time | Time-split evaluation, but no explicit adjustment | Exponential recency weighting and selection on chronological holdouts, because success rates rise over time and every test trial starts later |
| Missing data | Learned imputation of the molecule embedding | Missing fields become empty text; each source model degrades gracefully |
| Training objective and selection | Binary cross-entropy; the paper reports F1, ROC-AUC and PR-AUC | Selected directly on mean per-phase log loss, the Kaggle metric, so calibration is an explicit target |
| Inputs at inference | SMILES, ICD codes and criteria only | All supplied columns, including drug annotations and `start_year` |

**Summary.** HINT tries to model the *mechanism* of a trial. It learns dense, pretrained representations of each
trial component and their interactions, and it brings in domain knowledge such as pharmacokinetics and disease
risk. Our Midterm model learns *statistical associations* from sparse text and metadata. It adapts to the data
we actually have: one shared model across phases, recency weighting for the later test cohort, and selection
for calibrated log loss. Because HINT was trained to rank and classify (it reports F1 and AUC), not tuned for
calibration on this cohort, it may not beat our model on log loss even though its representations are much
richer. We test this in Question 2.
