# Dataset access

Every input is prepared once, before any stage runs, by `tools/prepare_resources.py`. Stage
`01_prepare` only checks the prepared resources and preprocesses them (captions, decoder tokens,
benchmark splits, and for CC3M/SS1M the generated initial pool); it never downloads, moves or
extracts anything. A missing input stops with an error that points to this file; there is no
smaller-data fallback.

## What `tools/prepare_resources.py` does

```bash
python tools/prepare_resources.py --sources coco            # default: all steps for COCO
python tools/prepare_resources.py --sources coco,flickr30k,cc3m,ss1m --only data
```

`--sources` takes `coco`, `flickr30k`, `cc3m`, `ss1m` (comma separated); `--only` repeats and
selects steps, run in this order:

| Step | Action |
| --- | --- |
| `data` | Datasets of `sources/dataset-registry.json` into `data/raw/<key>/`. An asset with a public `url` or a public Google Drive file id is downloaded resumably (`tools/ranged_download.py`, archives kept in `data/raw/downloads/<key>/`), checked against the registered SHA-256 where the registry has one, and extracted (zip, split zip, tar, concatenated tar parts). An asset with neither is not fetched: the script prints `MANUAL: place <file> under data/raw/<key>/`. |
| `models` | Pinned model snapshots into `models/huggingface`, mirror first, files checked against the Hugging Face hashes (`tools/fetch_hf_snapshot.py`). The SD1.4 snapshot is fetched only when `cc3m` or `ss1m` is among the sources. |
| `spice` | Stanford CoreNLP 3.6.0 jars for SPICE into the `pycocoevalcap` installation (Aliyun Maven mirror, recorded SHA-256). |
| `index` | `data/raw/prepared-index.json` (schema `prepared-index-r18`) and one inventory `data/raw/inventory/<key>.jsonl` (member, SHA-256, size) per directory of `data/raw`. Rerun it after placing a manual asset. |
| `check` | Java 8, the index entries each source needs, the model snapshots and the SPICE jars; prints `MISSING:` lines and exits 1 on any problem. No download. |

Mainland mirrors are used first and no proxy is needed (proxy variables are cleared). Environment
variables named in the registry (`FLICKR30K_IMAGES_URL`, `CC3M_TRAIN_URL`, and similar) are not
read by the script.

`configs/datasets.toml` names the dataset keys each role reads. The catalog
(`caption_curation/data/catalog.py`) reads `data/raw/prepared-index.json`; without it, it falls
back to `data/raw/<key>` and hashes the files once.

## Datasets by source

Keys are directories of `data/raw/`. "Manual" means the script cannot fetch it.

| Key | Needed by | Origin | Fetched by the script | Remains manual |
| --- | --- | --- | --- | --- |
| `coco_karpathy` | all | Karpathy `caption_datasets.zip` (cs.stanford.edu), holds `dataset_coco.json` and `dataset_flickr30k.json` | yes (SHA-256 not published upstream) | nothing |
| `coco2014_images` | coco, cc3m, ss1m | `train2014.zip`, `val2014.zip` from images.cocodataset.org | yes | nothing |
| `synthimgcap_coco` | coco | SynthImgCap COCO release, eight `split_<0-7>_jpg.tar` (542,401 images), author-linked Google Drive | yes, if Drive quota and login allow | the archives, if Drive blocks the download |
| `sync_annotations` | coco, flickr30k | SynC release v1.0 (`annotations.z01` + `annotations.zip` + `SHA256SUMS.txt`), merged with `zip -s 0` | yes (published digests) | nothing |
| `pcmnet_assets` | all | PCM-Net `vocabulary.txt` (Drive) and the two `coco400_embeddings_ViT-{B32,L14}_with_ensemble.pickle` concept banks (pinned git blobs) | yes | nothing |
| `pcmnet_training_annotations` | coco | PCM-Net COCO token arrays `mscoco_caption_anno_train.pkl` (Drive file, large) | yes | nothing |
| `nocaps_val` | coco (descriptive test) | nocaps.org validation captions `nocaps_val_4500_captions.json` (official Google Drive link; the old S3 URL answers 403), then each of the 4,500 listed Open Images validation originals from S3, one request per file; each image is checked to decode to the annotated size; receipt `evidence/resources/nocaps_val/acquisition.json` | yes | nothing |
| `flickr30k_images` | flickr30k | Original Flickr30k images (`flickr30k-images.tar.gz`) | no | the archive from the provider (shannon.cs.illinois.edu/DenotationGraph), which requires an authorized URL; extract to `data/raw/flickr30k_images/flickr30k-images/` |
| `synthimgcap_flickr30k` | flickr30k | SynthImgCap Flickr30k release, `split_0_jpg.tar.aa/.ab/.ac` (144,541 images), concatenated then extracted | yes, if Drive allows | the parts, if Drive blocks the download |
| `synthimgcap_flickr30k_metadata` | flickr30k | `image_ids.txt` and `prompts.txt` from the authors' Flickr30k-SD/misc Drive folder | yes (registered digests) | nothing |
| `pcmnet_flickr30k_annotations` | flickr30k | PCM-Net Flickr30k `mscoco_caption_anno_train.pkl` (official Drive folder, in the `flickr_stable_diffusion_vit_B32` subfolder) | no | download the file and place it in `data/raw/pcmnet_flickr30k_annotations/` |
| `pcmnet_flickr30k_vocabulary` | flickr30k | PCM-Net Flickr30k `vocabulary.txt` (same Drive folder, `flickr_dataset` subfolder) | no | download the file and place it in `data/raw/pcmnet_flickr30k_vocabulary/` |
| `cc3m_captions` | cc3m | Conceptual Captions `Train_GCC-training.tsv` and the validation TSV (storage.googleapis.com) | yes | nothing |
| `ss1m_corpus` | ss1m | `sentences.pkl` of the unsupervised-captioning author release (Baidu share linked from the repository's issue 42) | no | download and place `sentences.pkl` in `data/raw/ss1m_corpus/` |

CC3M and SS1M have no released image pool. `data/raw/synthimgcap_cc3m` and
`data/raw/synthimgcap_ss1m` are written by stage `01_prepare` (SD1.4, 512 by 512, 20 DPMSolver
steps, at most three attempts per caption) after it samples the captions; they are not downloaded
and need no preparation step. Regeneration, its controls and the pool arms run in stage `04`.

## Notes per dataset

- **COCO.** The synthetic pool must hold all 542,401 released pairs, named as in the SynC metadata
  (`annotations/pcmnet/{meta_images,meta_gt_captions}.json` inside `sync_annotations`). Karpathy
  validation and test hold 5,000 and 5,000 images; the test split stays locked unless the runner is
  started with `--unlock-test` (stage 06, one arm at a time).
- **Flickr30k.** All 144,541 synthetic pairs are required. The conditioning captions are the rows
  of `image_ids.txt` and `prompts.txt` (CRLF separated, no final newline; strip line endings only,
  never truncate or normalize prompts). Observed SHA-256: `image_ids.txt` (1,300,867 bytes)
  `096c4cbcc63d874faa8eaf5661f71600217c3890dfcf8d3d46c1ed4295863a4b`, `prompts.txt` (9,596,948
  bytes) `3f65f38f81738802a2a20821bfb069075c05d7e688983a58e36b9f0518c22245`; these are observed
  identities, not author-published digests. Decoder token arrays cannot recover truncated text.
  Karpathy validation and test hold 1,014 and 1,000 images.
- **NoCaps.** 4,500 validation images with ten references each, labelled in-, near- or
  out-of-domain; a descriptive test-only benchmark of the COCO fits.
- **CC3M and SS1M.** Each uses exactly 200,000 valid caption rows sampled with seed 1234; the
  original SynC subset ids were not published, so these are new reproducible samples. The SS1M
  parser reads the protocol-0 `sentences.pkl` token lists as a stream without executing pickle
  constructors, removes only the leading `<S>` and trailing `</S>`, joins the rest with spaces and
  keeps original order, case, punctuation and duplicates. The local author file holds 2,322,635
  rows, seven more than the 2,322,628 in the literature; the cause is unestablished and all rows
  stay eligible. Observed SHA-256 of `sentences.pkl` (816,892,014 bytes):
  `ecb156c9097162db705296539e69d03459c7e910d6eac23e8d49fcf0959ca23c`, an import check, not an
  upstream checksum.

## Licences and rights

- COCO image rights remain with the original owners. Karpathy annotations are public.
- Flickr30k originals are restricted to noncommercial research and education; the provider's
  authorized release URL is required.
- SynthImgCap: no dataset-specific redistribution licence was located; Google Drive quota or login
  may block downloads. The underlying caption and image terms also apply.
- Conceptual Captions: the TSV holds metadata only; rights to and availability of the image URLs
  are separate (the images are not used).
- NoCaps captions are CC BY 2.0; the images come from Open Images (CC BY 2.0, rights with the
  original holders).
- The SynC and PCM-Net sources keep their original licences inside the pinned archives.
- Retain genuine source provenance when using an authorized alternative transport; never label a
  local file copy as an HTTP download from another provider.

Exact provider URLs, version pins and observed content identities are in
`sources/dataset-registry.json` and `sources/data-lock.json`.

## Other prerequisites of `--only check`

- Java 8 (`openjdk-8.0.472` in `environment/conda-explicit-linux64-py314.txt`) for the Stanford PTB tokenizer
  and SPICE; the PTB jar ships with `pycocoevalcap`.
- The spaCy pipeline `models/spacy/en_core_web_sm` is not fetched by any script
  (see `environment/README.md`).

## Original sources

- [SynthImgCap release and dataset links](https://jianjieluo.github.io/SynthImgCap/).
- [SynC paper](https://arxiv.org/abs/2507.18616) and
  [pinned source](https://github.com/boreng0817/SynC/tree/b42b95866bf62f13c41f6343780da600ef51f465).
- [Pinned PCM-Net source](https://github.com/jianjieluo/PCM-Net/tree/5e0c8dbeabba8a407d7a8046bc8774dea9b07432).
- [Karpathy caption annotations](https://cs.stanford.edu/people/karpathy/deepimagesent/).
- [COCO data provider](https://cocodataset.org/#download).
- [Flickr30k data provider](https://shannon.cs.illinois.edu/DenotationGraph/).
- [Conceptual Captions provider](https://ai.google.com/research/ConceptualCaptions/).
- [NoCaps download page](https://nocaps.org/download).
