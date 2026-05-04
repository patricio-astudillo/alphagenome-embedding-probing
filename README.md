# alphagenome-embedding-probing

Linear probing of AlphaGenome's shared embedding for tissue-specific regulatory state. This repository contains the analysis code accompanying the manuscript:

> **Linear probing of AlphaGenome embeddings recovers tissue-specific regulatory state without retraining.** P. Astudillo. (2026). DOI: [TBD].

## What this codebase does

[AlphaGenome](https://github.com/google-deepmind/alphagenome) (Avsec et al. 2025) is a sequence-to-function genomic foundation model with a shared 3,072-dimensional internal representation feeding 5,930 supervised output heads across DNase, ATAC, RNA-seq, ChIP-seq, splicing, and 3D contact tracks. This codebase characterizes whether that shared representation, on its own, carries transferable tissue identity that can be recovered without retraining and without using the trained heads.

The pipeline:

1. Fetches ENCODE narrowPeak BED files for nine cardiac and non-cardiac biosamples on chromosomes 22, 11, and 1.
2. Extracts AlphaGenome's per-bin shared embedding at 128 bp resolution by tiling 131,072 bp windows across each chromosome.
3. Labels bins by per-biosample peak overlap.
4. Trains L2-regularized linear probes under five-fold coordinate-blocked cross-validation, with shuffled-label controls.
5. Evaluates within-chromosome, cross-chromosome, per-tissue, and held-out-biosample generalization.
6. Compares the embedding probe against classifiers built directly on AlphaGenome's own DNase output heads.
7. Characterizes the dimensional structure of the encoding via top-K stability, ablation, and shuffled-control overlap.
8. Produces all main figures and supplementary tables from the saved per-chromosome result JSONs.

Three held-out biosamples whose ontology identifiers are absent from AlphaGenome's 305-track DNase output catalog are used to test generalization beyond the trained catalog: cardiac myoblast (CL:0010021, in vitro differentiated cells), substantia nigra (UBERON:0002038, primary brain tissue), and NCI-H510A (EFO:0006693, lung carcinoma cell line).

## Data

Result JSONs, peak BED files, per-bin labels, AlphaGenome DNase head predictions, and ontology track metadata are archived at Zenodo:

> **Data archive:** DOI: [10.5281/zenodo.20022208](https://doi.org/10.5281/zenodo.20022208) (~5 GB)

Raw AlphaGenome embedding parquets (~40 GB) are not archived because they are deterministic from the model and the genomic coordinates; regenerate them with `02_extract_embeddings.py` given access to AlphaGenome.

ENCODE narrowPeak BED files are public; accessions are listed in the manuscript Methods and in the YAML configs.

## Quickstart — reproduce figures and tables from archived data

```bash
# 1. Clone this repo
git clone https://github.com/patricio-astudillo/alphagenome-embedding-probing.git
cd alphagenome-embedding-probing

# 2. Set up the conda environment
conda env create -f environment.yml
conda activate ag_emb_cardiac

# 3. Download the data archive from Zenodo (~5 GB)

# 4. Update configs to point at your data location, or symlink to the
#    expected default path:
ln -s "$(pwd)/data/ag_emb_cardiac_zenodo" /mnt/local_data/data/ag_emb_cardiac

# 5. Generate figures (writes to figures/) and tables (writes to tables/)
python figure_1_triangulation.py
python figure_2_specificity_modality.py
python figure_3_heads_comparison.py
python figure_4_phase_e.py
python figure_5_distributed_encoding.py
python make_tables.py
```

## Reproduce from scratch — full pipeline

This requires ~25 hours of compute for the AlphaGenome `predict()` calls and ~10 hours for embedding extraction across the three chromosomes. AlphaGenome runs on CPU but benefits from GPU.

```bash
# 1. Fetch ENCODE peak BED files
python 01_fetch_encode_peaks.py --config configs/config_chr22.yaml
python 01_fetch_encode_peaks.py --config configs/config_chr11.yaml
python 01_fetch_encode_peaks.py --config configs/config_chr1.yaml

# 2. Extract AlphaGenome embeddings (long-running)
python 02_extract_embeddings.py --config configs/config_chr22.yaml
python 02_extract_embeddings.py --config configs/config_chr11.yaml
python 02_extract_embeddings.py --config configs/config_chr1.yaml

# 3. Label bins by peak overlap
python 03_label_bins.py --config configs/config_chr22.yaml
python 03_label_bins.py --config configs/config_chr11.yaml
python 03_label_bins.py --config configs/config_chr1.yaml

# 4. Train within-chromosome cardiac-vs-noncardiac probes
python 04_train_classifier.py --config configs/config_chr22.yaml
python 04_train_classifier.py --config configs/config_chr11.yaml
python 04_train_classifier.py --config configs/config_chr1.yaml

# 5. Cross-chromosome 3-way generalization matrix
python 05_cross_chromosome.py

# 6. Per-tissue specificity (5 non-cardiac tissues × 3 chromosomes)
python phase_b_q1_specificity.py

# 7. Distributed-encoding analyses (top-K stability, ablation, shuffled overlap)
python phase_b_q3_feature_importance.py

# 8. H3K27ac modality replication
python phase_b_q5_h3k27ac.py --config configs/config_chr22_h3k27ac.yaml
python phase_b_q5_h3k27ac.py --config configs/config_chr11_h3k27ac.yaml
python phase_b_q5_h3k27ac.py --config configs/config_chr1_h3k27ac.yaml

# 9. Embedding-vs-AlphaGenome-heads comparison (very long)
python phase_d_00_extract_track_metadata.py
python phase_d_01_extract_predict.py --config configs/config_chr22.yaml
python phase_d_01_extract_predict.py --config configs/config_chr11.yaml
python phase_d_01_extract_predict.py --config configs/config_chr1.yaml
python phase_d_02_compare_heads.py --config configs/config_chr22.yaml
python phase_d_02_compare_heads.py --config configs/config_chr11.yaml
python phase_d_02_compare_heads.py --config configs/config_chr1.yaml

# 10. Held-out biosample generalization
python phase_e/phase_e_00_find_holdout_biosample.py
python phase_e_01_fetch_holdout_peaks.py
python phase_e_02_label_holdout_bins.py --config configs/config_chr22.yaml
python phase_e_02_label_holdout_bins.py --config configs/config_chr11.yaml
python phase_e_02_label_holdout_bins.py --config configs/config_chr1.yaml
python phase_e_03_test_transfer_memsafe.py --config configs/config_chr22.yaml
python phase_e_03_test_transfer_memsafe.py --config configs/config_chr11.yaml
python phase_e_03_test_transfer_memsafe.py --config configs/config_chr1.yaml

# 11. Sanity check
python inspect_results.py

# 12. Generate figures and tables
python figure_1_triangulation.py
python figure_2_specificity_modality.py
python figure_3_heads_comparison.py
python figure_4_phase_e.py
python figure_5_distributed_encoding.py
python make_tables.py
```

## Repository layout

```
alphagenome-embedding-probing/
├── README.md                          this file
├── LICENSE                            MIT
├── environment.yml                    conda environment
├── .gitignore
│
├── configs/                           per-chromosome / per-modality YAML configs
├── lib/                               shared utilities (BED ops, classifier, I/O)
│
├── 01_fetch_encode_peaks.py           ENCODE BED download
├── 02_extract_embeddings.py           AlphaGenome shared-embedding extraction
├── 03_label_bins.py                   per-bin peak-overlap labels
├── 04_train_classifier.py             within-chromosome linear probe
├── 05_cross_chromosome.py             cross-chromosome generalization
│
├── phase_b_q1_specificity.py          per-tissue specificity (Figure 2A, Table S6)
├── phase_b_q3_feature_importance.py   distributed-encoding (Figure 5)
├── phase_b_q5_h3k27ac.py              H3K27ac modality replication (Figure 2B, Table S3)
│
├── phase_d_00_extract_track_metadata.py   AlphaGenome track catalog
├── phase_d_01_extract_predict.py          AlphaGenome DNase-head predictions
├── phase_d_02_compare_heads.py            embedding vs trained-head comparison (Figure 3, Table S4)
│
├── phase_e/
│   └── phase_e_00_find_holdout_biosample.py    out-of-catalog biosample selection
├── phase_e_01_fetch_holdout_peaks.py            held-out biosample BED download
├── phase_e_02_label_holdout_bins.py             per-bin held-out labels
├── phase_e_03_test_transfer_memsafe.py          held-out generalization tests (Figure 4, Table S5)
│
├── holdout_biosamples.yaml            held-out biosample manifest
├── holdout_manifest.py                manifest helper
│
├── figure_1_triangulation.py          Figure 1
├── figure_2_specificity_modality.py   Figure 2
├── figure_3_heads_comparison.py       Figure 3
├── figure_4_phase_e.py                Figure 4
├── figure_5_distributed_encoding.py   Figure 5
├── make_tables.py                     Tables S1–S6
└── inspect_results.py                 result-JSON schema diagnostic
```

The internal "phase B / phase D / phase E" prefixes are historical labels from the analysis development cycle and do not appear in the manuscript text. They map to manuscript sections as documented above.

## Software requirements

- Python ≥3.10
- AlphaGenome (Google DeepMind, [installation instructions](https://github.com/google-deepmind/alphagenome))
- scikit-learn, NumPy, pandas, pyarrow, matplotlib
- Approximate hardware: 64 GB RAM (chr1 embedding stack peaks ~48 GB), CPU sufficient (GPU optional, accelerates AlphaGenome forward passes)

Full pinned dependencies in `environment.yml`.

## Citation

If you use this code or the archived data, please cite both the manuscript and the data record:

```bibtex
@article{astudillo2026agprobing,
  author  = {Astudillo, Pat},
  title   = {Linear probing of AlphaGenome embeddings recovers tissue-specific regulatory state without retraining},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {[TBD]}
}

@dataset{astudillo2026agprobingdata,
  author    = {Astudillo, Pat},
  title     = {AlphaGenome embedding probing: data products for cardiac chromatin accessibility analysis},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.20022208}
}
```

## License

MIT — see [LICENSE](LICENSE).

The ENCODE peak data referenced in this repository is governed by the [ENCODE Data Use Policy](https://www.encodeproject.org/help/citing-encode/). AlphaGenome is governed by its own [license terms](https://github.com/google-deepmind/alphagenome).

## Contact

Patricio Astudillo · patricio.j.astudillo@gmail.com · https://orcid.org/0000-0002-5503-6217

Issues and pull requests welcome.