# FAMCT-Net: Frequency-Aware Multi-scale Convolution–Transformer Network for Single-Image Dehazing

Official test code and trained models for our ICPR 2026 paper.

**Paper:** *Frequency-Aware Multi-scale Convolution–Transformer Network for Single-Image Dehazing*, ICPR 2026, Lecture Notes in Computer Science. DOI: [10.1007/978-3-032-31920-3_19](https://doi.org/10.1007/978-3-032-31920-3_19)

FAMCT-Net is an encoder–decoder with hybrid convolution / window-attention blocks. At three scales a fixed CDF 9/7 wavelet filter splits the features into a low-frequency part, which carries the haze and continues down the encoder, and a high-frequency part, which carries scene detail and is passed to the decoder through the skip connections. 2.37 M parameters.

## Results (SateHaze1k, PSNR dB / SSIM)

| Subset | PSNR | SSIM |
|---|---|---|
| Thin | 25.87 | 0.981 |
| Moderate | 27.56 | 0.980 |
| Thick | 23.18 | 0.958 |

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.6 and PyTorch 1.x; newer versions should also work.

## Data

Download SateHaze1k (Huang et al., WACV 2020) and arrange each subset as:

```
<data_dir>/test/hazy/0.png ...
<data_dir>/test/gt/0.png   ...   (same file names as hazy)
```

## Testing

```bash
python test.py --data_dir <path to thin subset>  --weights checkpoints/famct_thin.pkl  --save_dir results/thin
python test.py --data_dir <path to mod subset>   --weights checkpoints/famct_mod.pkl   --save_dir results/mod
python test.py --data_dir <path to thick subset> --weights checkpoints/famct_thick.pkl --save_dir results/thick
```

`test.py` prints PSNR and SSIM for every image and the averages. Images of any size are reflect-padded to a multiple of 32 and cropped back (512×512 SateHaze1k images need no padding). PSNR is computed on the full-resolution output; SSIM on both images average-pooled by `round(min(H, W) / 256)`, as in the paper. Add `--cpu` to run without a GPU.

## Citation

```bibtex
@inproceedings{famctnet2026,
  title     = {Frequency-Aware Multi-scale Convolution--Transformer Network for Single-Image Dehazing},
  author    = {TODO: author list as in the paper},
  booktitle = {International Conference on Pattern Recognition (ICPR)},
  series    = {Lecture Notes in Computer Science},
  year      = {2026},
  doi       = {10.1007/978-3-032-31920-3_19}
}
```

## License

MIT (see `LICENSE`).
