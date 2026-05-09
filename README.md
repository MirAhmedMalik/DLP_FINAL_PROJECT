# ShapeReconstructor

![Model Architecture](readme_image.png)

ShapeReconstructor is an implementation inspired by the research paper:

**Learning to Infer Graphics Programs from Hand-Drawn Images**  
*Kevin Ellis, Daniel Ritchie, Armando Solar-Lezama, Joshua B. Tenenbaum*  
(2018, arXiv:1707.09627v5)

This project aims to reconstruct simple graphics programs from hand-drawn images by predicting drawing primitives and their parameters.

Given an input image containing geometric shapes, the model predicts a sequence of drawing commands such as:

```text
circle(x, y, r)
line(x1, y1, x2, y2)
rectangle(x1, y1, x2, y2)
```

The system learns to infer these commands autoregressively from rasterized sketches.

---

## Project Objective

The goal of this project is to replicate the core ideas presented in the paper:

- Convert hand-drawn images into a sequence of drawing commands
- Infer primitive shapes and their parameters
- Use autoregressive decoding to reconstruct structured drawing commands

---

## Supported Shapes

| Shape | Command Format |
|---|---|
| Circle | `circle(x, y, r)` |
| Line | `line(x1, y1, x2, y2)` |
| Rectangle | `rectangle(x1, y1, x2, y2)` |
| Stop Token | Terminates sequence generation |

---

## Installation

**Clone the repository:**
```bash
git clone https://github.com/MirAhmedMalik/DLP_FINAL_PROJECT.git
cd DLP_FINAL_PROJECT
```

**Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate        # On Linux/Mac
venv\Scripts\activate           # On Windows
```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

---

## Dataset Generation

Synthetic datasets can be generated using the provided script:

```bash
python create_dataset.py --size 100000
```

The script creates synthetic rasterized images paired with corresponding ground-truth drawing programs.

---

## Training

**Train from scratch:**
```bash
python train.py --epochs 5
```

**Resume training from a checkpoint:**
```bash
python train.py --epochs 5 --resume
```

---

## Model Architecture

The architecture follows the general structure proposed in the paper.

### 1. CNN Feature Extractor
**Module:** `CNNFeatureExtractor`

**Input:** `target [1, 1, 256, 256]` and `canvas [1, 1, 256, 256]` — concatenated to `[1, 2, 256, 256]`

**Layer 1:** Three parallel convolution branches (padding=`"same"`, spatial size preserved at 256×256 before pooling):
- Branch 1: 20 kernels (8×8) → `[1, 20, 256, 256]`
- Branch 2: 2 kernels (16×4) → `[1, 2, 256, 256]`
- Branch 3: 2 kernels (4×16) → `[1, 2, 256, 256]`
- Concatenated → `[1, 24, 256, 256]`
- MaxPool2d (kernel=8, stride=4) → `[1, 24, 64, 64]`

**Layer 2:**
- Conv2d: 10 kernels (8×8, no padding) → `[1, 10, 57, 57]`
- ReLU
- MaxPool2d (kernel=4, stride=4) → `[1, 10, 14, 14]`

**Output:** `[1, 10, 14, 14]`

---

### 2. Command Type Predictor
**Module:** `CommandTypePredictor`

**Input:** Feature map `[1, 10, 14, 14]` from CNN

- Flatten → `[1, 1960]` (since 10 × 14 × 14 = 1960)
- Linear: 1960 → 4 (raw logits for 4 shape classes)

**Output:** logits `[1, 4]`

---

### 3. Spatial Transformer Network
**Module:** `SpatialTransformerNetwork`

**Input:** Feature map `f [1, 10, 14, 14]` from CNN, plus `prev_onehots` (concatenated one-hot encodings of previous tokens) with dimension = `num_shapes (4) + prev_token_dim (MAX_PARAMS × GRID_SIZE)`

- Localization Network (Linear): input → 6 affine parameters (weights initialized to zero, bias initialized to `[1,0,0,0,1,0]` for identity transform)
- Grid Generation: reshape 6 parameters to affine matrix `[1, 2, 3]`, generate sampling grid matching feature size
- Grid Sampling: apply affine transform to `f` → `f_prime [1, 10, 14, 14]`

**Output:** Transformed feature map `f_prime [1, 10, 14, 14]`

---

### 4. Parameter Token Predictor
**Module:** `ParameterTokenPredictor`

**Input:**
- `f_prime [1, 10, 14, 14]` from STN → flattened to `[1, 1960]`
- `prev_onehots [1, 4 + (MAX_PARAMS × GRID_SIZE)]`
- Concatenated → `[1, 1964 + (MAX_PARAMS × GRID_SIZE)]`

**For line commands** (`hidden_size=32`):
- Linear → 32 → ReLU → Linear → `grid_size (16)`

**For other shapes** (`hidden_size=0`):
- Linear → `grid_size (16)`

**Output:** logits `[1, 16]` (raw scores for 16 coordinate positions)

---

## Autoregressive Decoding

The model predicts drawing commands sequentially:

1. Predict shape type (circle / line / rectangle / stop)
2. Predict shape parameters token-by-token using the STN-attended features
3. Render the predicted command onto the canvas
4. Repeat until the Stop token is predicted

**Teacher Forcing** is used during training: ground-truth previous tokens are fed at each decoding step to stabilize sequence learning and improve convergence.

---

## Experiments & Results

| Dataset Size | Training Loss | Validation Loss | Notes |
|---|---|---|---|
| 1,000 images | Decreasing ✓ | Decreasing ✓ | [console_log_1000.txt](./console_log_1000.txt) |
| 10,000 images | Decreasing ✓ | Decreasing ✓ | [console_log_10000.txt](./console_log_10000.txt) |

Due to compute constraints, training on the full 100,000-image dataset used in the original paper was not feasible. However, both experiments demonstrate consistent convergence, suggesting the implementation is functionally correct. Full-scale reproduction is expected to achieve comparable performance to the original paper.

---

## Repository

GitHub: [https://github.com/MirAhmedMalik/DLP_FINAL_PROJECT](https://github.com/MirAhmedMalik/DLP_FINAL_PROJECT)

---

## References

Ellis, K., Ritchie, D., Solar-Lezama, A., & Tenenbaum, J. B. (2018).  
*Learning to Infer Graphics Programs from Hand-Drawn Images.*  
arXiv:1707.09627v5
