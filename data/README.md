# Data Directory

This directory contains datasets for IDP modeling.

## Structure

```
data/
├── raw/                  # Original datasets
│   ├── disprot/         # DisProt disorder annotations
│   ├── ped/             # Protein Ensemble Database files
│   └── ligands/         # Ligand libraries
├── processed/           # Preprocessed data
│   ├── features/        # Extracted features
│   └── ensembles/       # Aligned protein ensembles
└── results/             # Experiment results
    ├── checkpoints/     # Model checkpoints
    ├── logs/            # Training logs
    └── equations/       # SR-derived equations
```

## Datasets

### Alpha-Synuclein

#### DisProt DP00070
- **Description**: Disorder annotations for human alpha-synuclein
- **Length**: 140 residues
- **Disorder**: 100% (full length)
- **Source**: https://disprot.org/DP00070

#### PED00006
- **Description**: NMR-restrained ensemble (Dedmon 2005)
- **Models**: 576 conformational models
- **Resolution**: NMR
- **Source**: https://proteinensemble.org/PED00006

### Downloading Data

Use the provided script:

```bash
python scripts/download_data.py
```

Or manually download:
- DisProt: Access via DisProt API
- PED: Download from Protein Ensemble Database

## Preprocessing

After downloading, preprocess ensembles:

```bash
python scripts/preprocess_ensemble.py --input data/raw/ped/PED00006.pdb --output data/processed/ensembles/
```

This will:
1. Center and align structures
2. Calculate RMSD/RMSF
3. Extract features for SR
4. Create train/test splits
