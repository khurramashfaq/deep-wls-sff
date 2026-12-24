<h1 align="center">Learning Shape-from-Focus through Deep Weighted Least Squares</h1>

<p align="center">
  <strong><a href="https://khurramashfaq.github.io/">Khurram Ashfaq</a> and Muhammad Tariq Mahmood</strong><br>
  <strong>IEEE Transactions on Neural Networks and Learning Systems (TNNLS)</strong>
</p>

## Paper Link: [IEEE](https://ieeexplore.ieee.org/document/11860119)

---

![Method overview](Method_Figure.jpg)

---

## Requirements

- PyTorch
- torchvision
- PIL (Pillow)
- OpenEXR (including Imath)
- NumPy
- SciPy
- pandas
- matplotlib
- tqdm

---

## Data

### FlyingThings3D (FT)

Download from [here](https://drive.google.com/file/d/19n3QGhg-IViwt0aqQ4rR8J3sO60PoWgL/view), as provided in the [AiFDepthNet repository](https://github.com/albert100121/AiFDepthNet).

By default, `config.py` sets the dataset root to `data/FT`. Extract the dataset so that the scene folders are in the following locations.

- Training: `data/FT/train/focal_stack/`
- Validation or testing: `data/FT/val/focal_stack/`

---

## Training

Run `train_FT.py` and enter an experiment name when prompted.

---

## Testing

The pretrained checkpoint for **FT** is provided in `checkpoint/ckpt_FT.pth`.

Run `testckpt_FT.py` to evaluate the model on the validation set.
