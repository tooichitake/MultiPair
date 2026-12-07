# Environment

One conda environment runs everything: the research code, the vLLM engine of the Q-Judger audit and
Torch-TensorRT (the SD v1.4 UNet engine of `generation/tensorrt.py`). Linux x86-64, an NVIDIA GPU
with a driver for CUDA 13.2, Python 3.14.10, torch 2.14.0+cu132, vLLM 0.33.0, transformers 5.20.2.

| File | Content |
|---|---|
| `conda-explicit-linux64-py314.txt` | the conda packages (conda-forge): Python, compilers, CUDA headers, OpenJDK 8 |
| `requirements-linux-py314.txt` | the complete, resolved set of pip packages, including the test and lint tools |

## Install

Run from the repository root.

```bash
conda create --name multipair --override-channels --channel conda-forge --file environment/conda-explicit-linux64-py314.txt
```

```bash
conda activate multipair
```

```bash
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple -r environment/requirements-linux-py314.txt
```

```bash
python -m pip install --no-deps -e .
```

`--no-deps` is required: the requirements file is the complete set, and it deliberately differs from
one dependency pin. vLLM 0.33.0 asks for `torchaudio==2.11.0`, which has only a CUDA 13.0 build and
does not import next to a cu132 torch, so `2.11.1+cu132` is installed. `python -m pip check` reports
this one line and nothing else.

Activate the environment before running anything (or use `conda run -n multipair`): the activation
scripts of the compiler packages set `CC` and `CXX`, which Triton and `torch.compile` need.

## Other resources

- Datasets and pretrained models: `python tools/prepare_resources.py` (see `sources/DATASET_ACCESS.md`
  for what must be obtained from the providers). It also fetches the SPICE jars of `pycocoevalcap`
  (`--only spice`).
- spaCy English pipeline `en_core_web_sm` 3.8.0, used for the concept coverage of the data-side
  metrics. The code reads it from `models/spacy/en_core_web_sm`; unpack the pipeline folder of the
  [official release](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0)
  there. Without it those records are skipped with a warning.
- Report figures (and the report tests) use the TeX Gyre Termes fonts: the TeX Live package
  `tex-gyre` or the Debian/Ubuntu package `fonts-texgyre`. Set `CAPTION_CURATION_FONT_DIR` to the
  folder of the `.otf` files if they are not found.

## Notes

The versions are a reconstruction input, not a promise of identical floating-point results across
GPUs and drivers. The Q-Judger audit model needs an NVFP4-capable GPU (Blackwell). Library versions
are written into every receipt.
