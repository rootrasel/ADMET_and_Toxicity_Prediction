# ADMET & Toxicity Prediction: Deep Cheminformatics Benchmark

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-PyTorch--Geometric-3C2179.svg)](https://pyg.org/)
[![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-2E8540.svg)](https://www.rdkit.org/)
[![Therapeutics Data Commons](https://img.shields.io/badge/TDC-ADMET--Benchmark-FF6F00.svg)](https://tdcommons.ai/)
[![MoleculeNet](https://img.shields.io/badge/Benchmark-MoleculeNet-00A4EF.svg)](https://moleculenet.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end computational drug discovery and cheminformatics framework benchmarking **Classical Machine Learning**, **Graph Neural Networks (GNNs)**, and **SMILES Transformers** across standard ADMET (Absorption, Distribution, Metabolism, Excretion, and Toxicity), clinical safety, and target bioactivity datasets.

---

## Table of Contents

- [Overview](#overview)
- [Key Features & Scientific Rigor](#key-features--scientific-rigor)
- [Pipeline Architecture](#pipeline-architecture)
- [Repository Structure & Notebook Suite](#repository-structure--notebook-suite)
- [Benchmark Datasets & Tasks](#benchmark-datasets--tasks)
- [Model Families & Representations](#model-families--representations)
  - [1. Classical Machine Learning (2D Descriptors & Fingerprints)](#1-classical-machine-learning-2d-descriptors--fingerprints)
  - [2. Graph Neural Networks (Molecular Topology)](#2-graph-neural-networks-molecular-topology)
  - [3. SMILES Transformers (Sequence Self-Attention)](#3-smiles-transformers-sequence-self-attention)
- [Evaluation Protocols & Best Practices](#evaluation-protocols--best-practices)
  - [Bemis–Murcko Scaffold Splitting](#bemismurcko-scaffold-splitting)
  - [Masked Multi-Task Objectives](#masked-multi-task-objectives)
  - [Applicability Domain & Uncertainty Quantification](#applicability-domain--uncertainty-quantification)
  - [Validation-Calibrated Threshold Optimization](#validation-calibrated-threshold-optimization)
- [Installation & Environment Setup](#installation--environment-setup)
- [Quickstart: Running Inference](#quickstart-running-inference)
- [Scientific Notes & Research Cautions](#scientific-notes--research-cautions)
- [Citation & License](#citation--license)

---

## Overview

In silico prediction of molecular pharmacokinetic properties, target binding affinities, and toxicological liabilities is central to modern Computer-Aided Drug Design (CADD). High attrition rates during preclinical and clinical phases are frequently driven by poor ADMET profiles or unforeseen toxicities.

This repository provides reproducible, publication-grade implementations comparing three distinct molecular representation and modeling paradigms:

1. **Fingerprint & Descriptor-based Machine Learning**: Combining 2048-bit Morgan Fingerprints (ECFP4) and RDKit 2D physicochemical descriptors with tree ensembles (Random Forest, Extra Trees, HistGradientBoosting, XGBoost, LightGBM).
2. **Graph Neural Networks (GNNs)**: Molecular graph message-passing networks operating directly on molecular topology, including **GCN**, **GAT**, **GraphSAGE**, and **GIN** architectures with rich atom-level and edge-level chemico-physical encodings.
3. **SMILES Sequence Transformers**: Character-level self-attention Transformer encoders mapping raw SMILES syntax directly to molecular property and toxicity endpoints.

All workflows enforce rigorous **Bemis–Murcko scaffold splitting**, **applicability domain assessment**, **uncertainty quantification (UQ)**, and **missing-label masking** for sparse multi-task high-throughput screening data.

---

## Key Features & Scientific Rigor

- **Multi-Modal Molecular Featurization**: Parallel extraction of 1D textual sequences (canonical SMILES tokens), 2D topological molecular graphs (atom features, valence, formal charges, hybridization, aromaticity), and circular fingerprints (Morgan radius 2, 2048 bits).
- **Comprehensive GNN Comparison**: Side-by-side benchmarking of Kipf & Welling GCN, Veličković et al. GAT (multi-head attention), Hamilton et al. GraphSAGE (neighborhood aggregation), and Xu et al. GIN (maximal expressiveness under the 1-WL isomorphism test) on toxicological endpoints.
- **Sparse Multi-Task Handling**: Custom loss functions supporting partially observed assay matrices (e.g., Tox21, ToxCast, ClinTox) using dynamic binary masking without artificial zero-imputation.
- **Out-of-Distribution (OOD) & Scaffold Generalization**: Strict Bemis–Murcko scaffold partitioning guarantees that model performance reflects true lead-optimization generalization rather than trivial memorization of close chemical analogs.
- **Applicability Domain (AD) & Uncertainty Quantification**: Tanimoto similarity distance profiling against training manifolds, combined with ensemble variance to flag out-of-domain query molecules.
- **Calibrated Decision Thresholding**: Optimization of classification thresholds on validation splits using Youden's $J$-statistic and precision-recall trade-offs to address extreme class imbalance common in toxicity datasets.

---



## Repository Structure & Notebook Suite

| Notebook | Target / Benchmark | Domain | Task Type | Key Models Tested | Primary Metrics |
|:---|:---|:---|:---|:---|:---|
| [`BACE1_Bioactivity_Prediction_Classical_ML_GNN_Transformers.ipynb`](BACE1_Bioactivity_Prediction_Classical_ML_GNN_Transformers.ipynb) | **BACE-1** ($\beta$-Secretase 1) | Alzheimer's Target Bioactivity | Binary Classification | Random Forest, Extra Trees, HistGradientBoosting, Molecular GCN, SMILES Transformer | ROC-AUC, PR-AUC, Balanced Acc, MCC |
| [`BBBP_Blood_Brain_Barrier_Penetration_Prediction_Classical_ML_GNN_Transformers.ipynb`](BBBP_Blood_Brain_Barrier_Penetration_Prediction_Classical_ML_GNN_Transformers.ipynb) | **BBBP** (Blood-Brain Barrier) | CNS Pharmacokinetics / ADME | Binary Classification | Random Forest, Extra Trees, HistGradientBoosting, Molecular GCN, SMILES Transformer | ROC-AUC, PR-AUC, Sensitivity, Specificity |
| [`ChEMBL_Molecular_Bioactivity_Prediction_Classical_ML_GNN_Transformers.ipynb`](ChEMBL_Molecular_Bioactivity_Prediction_Classical_ML_GNN_Transformers.ipynb) | **ChEMBL Bioactivity** (e.g. EGFR / Kinases) | Target Binding Affinity | Binary Classification / Activity Threshold | Random Forest, Extra Trees, GCN, SMILES Transformer | ROC-AUC, PR-AUC, F1, Balanced Acc |
| [`ClinTox_Clinical_Toxicity_Prediction_Classical_ML_GNN_Transformers.ipynb`](ClinTox_Clinical_Toxicity_Prediction_Classical_ML_GNN_Transformers.ipynb) | **ClinTox** (FDA Approval & Trial Failures) | Clinical Safety / Attrition | Multi-Task Imbalanced Classification (2 endpoints) | Endpoint-specific Classifiers, Multi-task GCN, Multi-task Transformer | Masked ROC-AUC, PR-AUC, Confusion Matrix |
| [`MoleculeNet_Molecular_Property_Prediction_Classical_ML_GNN_Transformers.ipynb`](MoleculeNet_Molecular_Property_Prediction_Classical_ML_GNN_Transformers.ipynb) | **MoleculeNet Suite** (Modular Template) | General Molecular Properties | Single- & Multi-Task Benchmark | Random Forest, Extra Trees, Molecular GCN, SMILES Transformer | ROC-AUC, PR-AUC, Macro-Averaged AUC |
| [`Tox21_GNN_GCN_GAT_GraphSAGE_GIN.ipynb`](Tox21_GNN_GCN_GAT_GraphSAGE_GIN.ipynb) | **Tox21** (12 Nuclear Receptor & Stress Pathways) | Toxicological Screening | Multi-Task Sparse Classification (12 endpoints) | **GCN**, **GAT** (Multi-Head), **GraphSAGE**, **GIN** (PyTorch Geometric) | Per-assay ROC-AUC, Macro ROC-AUC, Learning Curves |
| [`Tox21_MultiTask_Toxicity_Prediction_Classical_ML_GNN_Transformers.ipynb`](Tox21_MultiTask_Toxicity_Prediction_Classical_ML_GNN_Transformers.ipynb) | **Tox21** (12 Bioassays) | Multi-Pathway Toxicity | Multi-Task Sparse Classification (12 endpoints) | Classical ML Ensembles, Multi-Task GCN, Multi-Task Transformer | Masked Multi-Task BCE, ROC-AUC, PR-AUC |
| [`ToxCast_MultiTask_Toxicity_Prediction_Classical_ML_GNN_Transformers.ipynb`](ToxCast_MultiTask_Toxicity_Prediction_Classical_ML_GNN_Transformers.ipynb) | **EPA ToxCast** (600+ In Vitro Assays) | High-Throughput Toxicology | Massive Multi-Task Sparse Classification | Per-assay ML, Multi-task GCN, Multi-task Transformer | Filtered Assay ROC-AUC, Macro-Averaged PR-AUC |
| [`admet_research2.ipynb`](admet_research2.ipynb) | **TDC ADMET Benchmark** (Caco-2 Wang Permeability) | Gut Absorption / Permeability | Continuous Regression | Ridge, SVR, Random Forest, Extra Trees, Gradient Boosting, XGBoost, MLP | MAE, RMSE, Spearman $r$, $R^2$, UQ Variance |

---

## Benchmark Datasets & Tasks

### 1. Absorption & Permeability
- **Caco-2 Permeability (`caco2_wang`)**: Measures apparent permeability coefficient ($P_{\text{app}}$ in $\text{cm/s}$) across human intestinal epithelial monolayers. Essential surrogate for oral drug bioavailability. Evaluated using Therapeutics Data Commons (TDC) benchmarks with scaffold splits.

### 2. Distribution & CNS Penetration
- **Blood-Brain Barrier Penetration (BBBP)**: Derived from Martins et al. (MoleculeNet). Distinguishes small molecules that cross the blood-brain barrier ($\text{BBBP} = 1$) from non-penetrating compounds ($\text{BBBP} = 0$). Essential for central nervous system (CNS) candidates and peripheral targets avoiding neurotoxicity.

### 3. Metabolism & Target Bioactivity
- **BACE-1 ($\beta$-Secretase 1)**: Macromolecular aspartic protease target involved in cleavage of amyloid precursor protein (APP) in Alzheimer's Disease pathology. Quantitative and qualitative binding affinity/inhibition benchmark.
- **ChEMBL Bioactivity Curation**: Standardized bioactivity pipelines converting half-maximal inhibitory concentrations ($\text{IC}_{50}$, $\text{EC}_{50}$, $K_i$) into $\text{pChEMBL} = -\log_{10}(\text{M})$ scales with explicit duplicate resolution and stereochemistry auditing.

### 4. Toxicity & Clinical Safety
- **ClinTox**: Dual clinical endpoints tracking compounds approved by the FDA versus compounds that failed clinical trials due to safety and toxicity liabilities. Features extreme class imbalance.
- **Tox21 (Toxicology in the 21st Century)**: 12 in vitro high-throughput assays evaluating two major toxicity pathways across ~8,000 environmental and medicinal compounds:
  - **Nuclear Receptor (NR) Signaling**: `NR-AR`, `NR-AR-LBD`, `NR-AhR`, `NR-Aromatase`, `NR-ER`, `NR-ER-LBD`, `NR-PPAR-gamma`.
  - **Stress Response (SR) Pathways**: `SR-ARE`, `SR-ATAD5`, `SR-HSE`, `SR-MMP`, `SR-p53`.
- **ToxCast**: EPA high-throughput screening consortium data spanning hundreds of enzymatic, cellular, and pathway-specific toxicology endpoints.

---

## Model Families & Representations

### 1. Classical Machine Learning (2D Descriptors & Fingerprints)

```
SMILES ──> RDKit ──> 2048-bit Morgan Fingerprints (r=2, ECFP4)
               │
               └───> Physicochemical Descriptors (MolWt, LogP, TPSA, HBD, HBA, RotBonds)
                           │
                           ▼
                    Feature Concatenation & Standardization
                           │
                           ▼
                    [ Random Forest / Extra Trees / HistGradientBoosting / XGBoost ]
```

- **Morgan Fingerprints (ECFP4)**: Captures circular atom neighborhoods up to radius 2 hashed into fixed 2048-bit bitvectors.
- **Physicochemical Descriptors**: RDKit 2D descriptor suite including Molecular Weight, Wildman-Crippen $\text{MolLogP}$, Topological Polar Surface Area ($\text{TPSA}$), Hydrogen Bond Donors ($\text{HBD}$), Hydrogen Bond Acceptors ($\text{HBA}$), Rotatable Bond Count, and Fraction $sp^3$ carbons ($\text{Fsp3}$).
- **Ensemble Estimators**: Tuned with balanced subsample weighting to handle severe positive-to-negative label skew.

### 2. Graph Neural Networks (Molecular Topology)

Molecules are formalized as undirected graphs $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, where atoms represent nodes $v_i \in \mathcal{V}$ and bonds represent edges $e_{ij} \in \mathcal{E}$.

- **Node Feature Vectors ($h_i^{(0)} \in \mathbb{R}^d$)**:
  - Atomic number (one-hot or continuous atomic properties)
  - Atom degree / coordination number
  - Formal charge
  - Hybridization state ($sp, sp^2, sp^3, sp^3d, sp^3d^2$)
  - Aromaticity flag
  - Implicit/explicit hydrogen count
  - Chirality tag (R/S, unspecified)
- **Architectures Tested**:
  - **GCN (Graph Convolutional Network)**:
    $$h_i^{(l+1)} = \sigma \left( \sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{1}{\sqrt{\tilde{d}_i \tilde{d}_j}} W^{(l)} h_j^{(l)} \right)$$
  - **GAT (Graph Attention Network)**: Computes parameterized self-attention coefficients $\alpha_{ij}$ across neighboring atoms to dynamically weight structurally salient bonds.
  - **GraphSAGE**: Local neighborhood sampling and aggregation supporting inductive generalization over unseen scaffolds.
  - **GIN (Graph Isomorphism Network)**: Injective multiset neighborhood aggregation achieving discriminative power equivalent to the Weisfeiler–Lehman (1-WL) graph isomorphism test:
    $$h_i^{(l+1)} = \text{MLP}^{(l)} \left( (1 + \epsilon^{(l)}) h_i^{(l)} + \sum_{j \in \mathcal{N}(i)} h_j^{(l)} \right)$$
- **Readout Pooling**: Global mean and global maximum pooling across all atom embeddings in the molecule, concatenated before dense classification/regression projection heads.

### 3. SMILES Transformers (Sequence Self-Attention)

```
SMILES: "C C ( = O ) O c 1 c c c c c 1 C ( = O ) O"
  │
  ├── Tokenization: Character-level vocabulary dictionary
  ├── Learned Token Embedding: (B, L, d_model)
  ├── Learned Positional Encoding: (1, L, d_model)
  │
  ├── Stacked Transformer Encoder Layers (Pre-LN Multi-Head Self-Attention + MLP)
  │
  ├── Masked Attention Pooling / CLS Readout
  │
  └── Multi-Task Projection Head: Sigmoid (Classification) / Linear (Regression)
```

- **Vocabulary**: Atomic symbols (`C`, `N`, `O`, `S`, `F`, `Cl`, `Br`, etc.), structural punctuation (`(`, `)`, `=`, `#`, `:`, `[`, `]`, `+`, `-`), ring closure digits (`1`, `2`, `3`), and special tokens (`<PAD>`, `<UNK>`, `<SOS>`, `<EOS>`).
- **Self-Attention Mechanics**: Unconstrained global receptive field capturing long-range stereochemical dependencies across macrocycles, conjugated systems, and distant functional groups.

---

## Evaluation Protocols & Best Practices

### Bemis–Murcko Scaffold Splitting

Standard random train/test splitting leads to severe data leakage in cheminformatics because molecules with identical core scaffolds appear in both train and test splits, artificially inflating generalization metrics.

```
Example:
      Scaffold (Core Ring System)             R-Group Functionalization
              [ Benzene ]        ──>     [ Aspirin, Benzoic Acid, Toluene ]
```

All notebooks implement **Bemis–Murcko scaffold partitioning**:
1. Deconstruct each molecule into its core ring systems and linkers using `rdkit.Chem.Scaffolds.MurckoScaffold`.
2. Group all compounds sharing the same core scaffold.
3. Allocate whole scaffold clusters into Train (70%), Validation (15%), and Test (15%) splits, ensuring zero scaffold overlap between splits.

### Masked Multi-Task Objectives

High-throughput screening datasets contain substantial missing data because not every molecule is screened across all targets. For an assay matrix $Y \in \{0, 1\}^{N \times T}$ with missing entries indicated by $M_{ij} \in \{0, 1\}$:

$$\mathcal{L}_{\text{masked}} = - \frac{1}{\sum_{i,j} M_{ij}} \sum_{i=1}^N \sum_{j=1}^T M_{ij} \left[ w_j y_{ij} \log \hat{y}_{ij} + (1 - y_{ij}) \log (1 - \hat{y}_{ij}) \right]$$

where $w_j = \frac{N_{j,\text{negative}}}{N_{j,\text{positive}}}$ is the endpoint-specific positive class balancing factor.

### Applicability Domain & Uncertainty Quantification

Machine learning models produce unreliable predictions when queried on novel chemical spaces distant from their training distribution.
- **Tanimoto Distance Manifold**:
  $$S_{\text{max}}(m) = \max_{t \in \mathcal{D}_{\text{train}}} \frac{|m \cap t|}{|m \cup t|}$$
  Molecules with $S_{\text{max}} < \tau_{\text{cutoff}}$ (e.g., $< 0.40$) are flagged as out-of-domain.
- **Ensemble Variance ($U(x)$)**: Measured across tree ensemble trees or multiple stochastic dropout passes:
  $$\sigma^2(x) = \frac{1}{K} \sum_{k=1}^K \left( \hat{y}_k(x) - \bar{y}(x) \right)^2$$

### Validation-Calibrated Threshold Optimization

Default classification thresholds of $\tau = 0.5$ fail under skewed toxicological data. Optimal decision thresholds $\tau^*$ are determined strictly on the validation set using:
- **Youden's $J$-Statistic**:
  $$J = \text{Sensitivity} + \text{Specificity} - 1$$
- **Precision-Recall $F_{\beta}$ Optimization**: Tuned to emphasize recall in safety-critical screening where false negatives are cost-prohibitive.

---

## Installation & Environment Setup

### 1. Prerequisites

We recommend using **Conda** or **Mamba** to ensure clean binary dependencies for RDKit and PyTorch Geometric.

```bash
# Clone the repository
git clone https://github.com/rootrasel/ADMET_and_Toxicity_Prediction.git
cd ADMET_and_Toxicity_Prediction

# Create and activate environment
conda create -n admet_env python=3.10 -y
conda activate admet_env
```

### 2. Core Dependencies

```bash
# Install PyTorch (adjust CUDA build to match your hardware)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install PyTorch Geometric and optional scatter/sparse extensions
pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html

# Install Cheminformatics & Scientific Stack
conda install -c conda-forge rdkit -y
pip install numpy pandas scipy scikit-learn matplotlib seaborn tqdm joblib

# Install Therapeutics Data Commons (TDC) and DeepChem
pip install PyTDC deepchem
pip install xgboost lightgbm
```

### 3. Google Colab Support

Each notebook includes standalone installation cells configured for instant execution in Google Colab (with GPU acceleration enabled under `Runtime` $\rightarrow$ `Change runtime type` $\rightarrow$ `T4 GPU`).

---

## Quickstart: Running Inference

The following snippet demonstrates how to featurize a candidate molecule, compute its Morgan fingerprint and RDKit descriptors, and evaluate its applicability domain:

```python
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdFingerprintGenerator

# Target molecule (e.g., Aspirin)
smiles = "CC(=O)Oc1ccccc1C(=O)O"
mol = Chem.MolFromSmiles(smiles)

if mol is not None:
    # 1. 2048-bit Morgan Fingerprint (ECFP4)
    mfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = mfp_gen.GetFingerprint(mol)
    fp_array = np.zeros((2048,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, fp_array)
    
    # 2. Key Physicochemical Descriptors
    physchem = {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Crippen.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "RotatableBonds": Lipinski.NumRotatableBonds(mol)
    }
    
    print(f"SMILES          : {smiles}")
    print(f"Active Bits     : {int(fp_array.sum())}/2048")
    print(f"Molecular Weight: {physchem['MolWt']:.2f} g/mol")
    print(f"Calculated LogP : {physchem['LogP']:.2f}")
    print(f"TPSA            : {physchem['TPSA']:.2f} Å²")
```

---

## Scientific Notes & Research Cautions

> [!IMPORTANT]
> **Data Splitting Discipline**: Never use uniform random splitting for molecular property benchmarks. Random splits place structurally identical analogs across train and test sets, causing optimistic performance estimates that collapse when tested against distinct chemical scaffolds in prospective wet-lab assays.

> [!WARNING]
> **Activity Cliffs**: Structurally similar molecules (high Tanimoto similarity) can exhibit drastically different biological activities due to steric hindrance, subtle hydrogen-bonding alterations, or chirality inversion. Fingerprint-based models frequently underperform near activity cliffs, where topological GNNs or 3D conformer encodings are required.

> [!NOTE]
> **Stereochemistry & InChI / SMILES Normalization**: Unspecified stereocenters (`@`/`@@`) or tautomeric forms can bias deep learning models. Standardize and canonicalize all structures via RDKit (`Chem.SanitizeMol` and tautomer canonicalizers) prior to featurization.

---

## Citation & License

### Author

**Md. Rasel Sarker**  
GitHub: [@rootrasel](https://github.com/rootrasel)  
Repository: [ADMET_and_Toxicity_Prediction](https://github.com/rootrasel/ADMET_and_Toxicity_Prediction)

### Citation

If you utilize this benchmarking framework, datasets, or notebook pipelines in your computational chemistry or machine learning research, please cite:

```bibtex
@misc{sarker2026admet,
  author       = {Md. Rasel Sarker},
  title        = {ADMET and Toxicity Prediction: Benchmarking Classical Machine Learning, Graph Neural Networks, and SMILES Transformers},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished = {\url{https://github.com/rootrasel/ADMET_and_Toxicity_Prediction}}
}
```

### License

This repository is licensed under the [MIT License](LICENSE). You are free to use, modify, and distribute this software with attribution.
