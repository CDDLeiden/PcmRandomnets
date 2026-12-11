# Reproducing the results

Setup the conda environment and the datasets first, then run and analyze the experiments with the following commands:

python run_qsprpred_bth.py
python analyze_results.py

## Conda environment

The experiments use **QSPRpred 3.3.0** from PyPI (CDDLeiden/QSPRpred), which provides the Randomnets model, the `DataFrameDescriptorSet` used to join the fingerprints, physchem and protein descriptors, and the `HiddenSizesFullyConnected` network used for the DNN. The Randomnets model wraps the [RandomNets](https://github.com/EBjerrum/RandomNets) package; RandomNets is not on PyPI, so it is installed from GitHub at a fixed commit. `requirements-lock.txt` in the repository root is the frozen environment:
```
qsprpred==3.3.0
randomnets @ git+https://github.com/EBjerrum/RandomNets.git@68e13127fd2723c07016bfe3fe85049d27ebfafe
```

```bash
conda create -n PcmRandomnets python=3.11 -y
conda activate PcmRandomnets
pip install -r requirements-lock.txt
```

Or, build the environment from scratch (this resolves against current PyPI, so it approximates rather than exactly reproduces the version table below):

```bash
conda create -n PcmRandomnets python=3.11 -y
conda activate PcmRandomnets

# CUDA build first, so the [deep] extra does not pull a CPU-only wheel
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install "qsprpred[deep,extra,randomnets]==3.3.0"

# not on PyPI; the [randomnets] extra above installs its other dependencies
pip install git+https://github.com/EBjerrum/RandomNets.git
```

| | Version |
|---|---|
| Python | 3.11 |
| QSPRpred | 3.3.0 |
| RandomNets | `main` @ `68e13127fd2723c07016bfe3fe85049d27ebfafe` |
| torch | 2.6.0+cu124 |
| numpy | 2.4.6 |
| pandas | 3.0.3 |
| scikit-learn | 1.9.0 |
| scipy | 1.17.1 |
| rdkit | 2026.3.3 |
| pytorch-lightning | 2.6.5 |

## Input files for beyond_the_hype datasets

These files are not under source control. Place them under `input/` (in the
subdirectories shown below) before running the prepare scripts from `data/`.

### input/original_bth/

Input files for `prepare_data.py`. Outputs go to `data/original_bth/`.
All files come from the supplementary materials of Lenselink *et al.*, "Beyond the
Hype: Deep Neural Networks Outperform Established Methods Using a ChEMBL Bioactivity
Benchmark Set", *J. Cheminform.* **9**, 45 (2017),
[doi:10.1186/s13321-017-0232-0](https://doi.org/10.1186/s13321-017-0232-0).

| File | Description | Source |
|------|-------------|--------|
| `curated_set_with_publication_year.sd` | Curated bioactivity data with publication year | BtH supplementary materials |
| `compound_features_256.txt` | Morgan fingerprints, 256 bits | BtH supplementary materials |
| `compound_features_512.txt` | Morgan fingerprints, 512 bits | BtH supplementary materials |
| `compound_features_2048.txt` | Morgan fingerprints, 2048 bits | BtH supplementary materials |
| `compound_features_4096.txt` | Morgan fingerprints, 4096 bits | BtH supplementary materials |
| `compound_additional_physchem_features.txt` | Physchem descriptors per compound | BtH supplementary materials |
| `Protein_Descriptors_50_sections.txt` | Protein descriptors keyed by TGT\_CHEMBL\_ID | BtH supplementary materials |
| `fps_cols.txt` | Selected feature columns for model training. Unused: the prepare scripts generate `fps_cols_full.txt` and `fps_cols_original.txt` from the descriptor headers instead | BtH supplementary materials |
| `70Training.csv` | TC\_key list for the 70% training split | BtH supplementary materials |
| `30Val.csv` | TC\_key list for the 30% test split | BtH supplementary materials |

### input/chembl35/

Input files for `prepare_chembl35_data.py`. Outputs go to `data/chembl35/`.
All files are exported from the Pipeline Pilot server. They are attached to the
[v1.0.0 release](https://github.com/CDDLeiden/PcmRandomnets/releases/tag/v1.0.0) as
`PcmRandomnets_input_chembl35.tar.gz` (774 MB; 6.8 GB extracted). Extracting it in the
repository root places the files in `input/chembl35/`:

```bash
wget https://github.com/CDDLeiden/PcmRandomnets/releases/download/v1.0.0/PcmRandomnets_input_chembl35.tar.gz
tar -xzf PcmRandomnets_input_chembl35.tar.gz
```

These files are derived from ChEMBL release 35 and, like ChEMBL, are licensed under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The MIT license of this
repository covers the code only.

| File | Description |
|------|-------------|
| `training_set_with_desc.sd` | Training set SD file with descriptors (random split) |
| `test_set_with_desc.sd` | Test set SD file with descriptors (random split) |
| `2026_05_19_c35_for_descriptor_processing.sd` | Full ChEMBL35 export; used to look up DOC\_YEAR per Interaction\_ID |
| `prot_desc_50_sections.txt.gz` | Protein descriptors keyed by UniProt accession |
| `list_of_targets.txt` | TGT\_CHEMBL\_ID ↔ accession mapping for ChEMBL35 targets |

# Hardware specifications

Hardware used for the reported experiments:
  GPU: 1× NVIDIA H200 NVL (Hopper, sm_90, 141 GB)
  CPU: AMD EPYC 9554P (64 cores / 128 threads)
  NVIDIA driver: 610.43.02 (CUDA 13.3); requires driver supporting CUDA ≥ 12.4
Note: GPU training is non-deterministic; on Ampere+ GPUs (incl. H200) cuDNN uses
TF32 for fp32 convolutions by default, so RandomNets metrics may vary by ~1e-3
across runs/hardware. Set torch.backends.cudnn.allow_tf32 = False to disable.