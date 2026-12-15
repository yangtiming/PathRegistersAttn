# Registers Are More Valuable Than You Think: Out-of-Distribution Robustness in Pathology Foundation Models

Timing Yang<sup>1</sup>, Wenchao Han<sup>2</sup>, Reyhan Kevser Keser<sup>2</sup>, Xiaoxian Zhao<sup>3</sup>, Sen Xiong<sup>4</sup>,
Alan Yuille<sup>1</sup>, Aaron M. Gruver<sup>4</sup>, Eric D. Hsi<sup>2</sup>, Feng Wang<sup>1*</sup>, Jansen Seheult<sup>2*</sup>

<sup>1</sup>Johns Hopkins University &nbsp;
<sup>2</sup>Department of Laboratory Medicine and Pathology, Mayo Clinic, MN, USA &nbsp;
<sup>3</sup>Wake Forest University School of Medicine &nbsp;
<sup>4</sup>Eli Lilly and Company &nbsp;
<sup>*</sup>Co-corresponding authors

[![arXiv](https://img.shields.io/badge/arXiv-2612.19635-b31b1b.svg?logo=arxiv)](https://arxiv.org/pdf/2612.19635)

<p align="center"><img src="assets/teaser.png" width="95%"></p>

The registers of pathology foundation models are robust to scanner and stain shifts while retaining the tissue
information. Register attention learns to weight them into a tile embedding for the downstream task.

<p align="center"><img src="assets/tsne_registers.png" width="95%"></p>
<p align="center"><img src="assets/acquisition_bias.png" width="95%"></p>

## Usage

`fm.py` loads a foundation model and returns its registers; `register_attention.py` turns them into a tile
embedding. Supported models: `uni2h`, `virchow2`, `hoptimus0`, `hibou_l`, `genbio`.

```python
from register_attention import FMRegisterAttention

model = FMRegisterAttention("uni2h")   # frozen FM -> registers (B, R, D) -> register attention
z = model(x)                           # x: normalised tiles (B, 3, 224, 224) -> z: (B, D)
```

`RegisterAttention(dim)` can also be used on its own, on precomputed registers `(N, R, D)`. Place it in front of
the downstream head (e.g. ABMIL or a linear probe) and train both together.

Requirements: `torch`, `timm`, `transformers`, and access to the model weights on Hugging Face.

## Citation

```bibtex
@article{yang2026registers,
  title   = {Registers Are More Valuable Than You Think: Out-of-Distribution Robustness in Pathology Foundation Models},
  author  = {Yang, Timing and Han, Wenchao and Keser, Reyhan Kevser and Zhao, Xiaoxian and Xiong, Sen and Yuille, Alan and Gruver, Aaron M. and Hsi, Eric D. and Wang, Feng and Seheult, Jansen},
  journal = {arXiv preprint arXiv:2612.19635},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.19635}
}
```
