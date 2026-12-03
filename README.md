# Pet Segmentation with U-Net (PyTorch)

A U-Net trained from scratch to segment cats and dogs from their background on the **Oxford-IIIT Pet** dataset. Given an RGB photo, the model outputs a binary mask of the pet (foreground vs. everything else).

<img width="1374" height="768" alt="detected" src="https://github.com/user-attachments/assets/dc65b50e-2355-480c-a935-d88762475898" />


## Results

Trained for 15 epochs; the checkpoint with the best validation Dice (epoch 13) is saved as `best_unet.pth`.

| Split | Loss | Dice | IoU |
|---|---|---|---|
| Validation (best, epoch 13) | 0.3391 | 0.8694 | 0.7829 |
| **Test (3,669 images)** | 0.3553 | **0.8654** | **0.7784** |

Dice and IoU are computed per image at a 0.5 threshold and averaged.

## Dataset

[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) loaded through `torchvision.datasets.OxfordIIITPet` with `target_types="segmentation"`.

| Split | Images |
|---|---|
| Train (80% of trainval) | 2,944 |
| Validation (20% of trainval) | 736 |
| Test | 3,669 |

The original trimap has three labels: `1` pet, `2` background, `3` border. This project converts it to a **binary mask** (`mask == 1` is foreground; background and border are both 0).

## Pipeline

1. **Preprocessing**: resize to 128x128 (bilinear for images, nearest-neighbor for masks so no new label values appear), then normalize with ImageNet mean/std.
2. **Augmentation** (train only): random horizontal flip applied identically to image and mask.
3. **Split**: 80/20 train/validation with `random_state=42`.
4. **Loader**: batch size 16.

## Model

A standard U-Net with BatchNorm, about **7.8M parameters** (31 MB checkpoint).

- **Encoder**: `DoubleConv` (3x3 conv, BN, ReLU, twice) followed by four `Down` blocks (max-pool then `DoubleConv`). Channels: 32, 64, 128, 256, 512.
- **Decoder**: four `Up` blocks (transposed conv, bilinear resize to match the skip, concatenate, `DoubleConv`). Channels: 256, 128, 64, 32.
- **Head**: 1x1 conv to a single logit channel.

## Training

| Setting | Value |
|---|---|
| Loss | BCE-with-logits + Dice loss |
| Optimizer | Adam, lr = 1e-3 |
| Epochs | 15 |
| Batch size | 16 |
| Input size | 128x128 |
| Model selection | Best validation Dice |

Training ran on a single GPU in Google Colab at roughly 32 s per epoch.

## Repository contents

```
.
├── Image_Segmentation.ipynb   # data, model, training, evaluation, inference
├── best_unet.pth              # trained weights (state_dict)
└── assets/                    # figures used in this README
```

## Getting started

### Requirements

```bash
pip install torch torchvision scikit-learn numpy matplotlib pillow tqdm
```

### Run the notebook

The notebook was written for Google Colab. It downloads the dataset through the Kaggle CLI (`tanlikesmath/the-oxfordiiit-pet-dataset`, needs a Kaggle token stored as a Colab secret) and also through torchvision. To run it elsewhere, remove the `google.colab` import and the Kaggle cell. The torchvision download is enough on its own.

### Inference with the trained weights

Define the `UNet` class (from the notebook), then:

```python
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

device = "cuda" if torch.cuda.is_available() else "cpu"

model = UNet().to(device)
model.load_state_dict(torch.load("best_unet.pth", map_location=device))
model.eval()

image = Image.open("my_pet.jpg").convert("RGB")
x = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])(image).unsqueeze(0).to(device)

with torch.no_grad():
    mask = (torch.sigmoid(model(x)) > 0.5).squeeze().cpu().numpy()  # 128x128 binary mask
```

The notebook's `predict_new_image(path)` also resizes the mask back to the original image size and plots the overlay.

![Prediction on a custom image](assets/custom_image_prediction.png)

## Limitations

- Masks are predicted at 128x128, so edges are coarse, and fine details such as fur, whiskers and tails can be missed or smoothed over (see the sample above).
- The task is binary pet/background. It does not distinguish breeds or species.
- The model was trained only on Oxford-IIIT Pet photos, so images that look very different (several animals, unusual scenes) may do worse.

## Possible improvements

- Train at higher resolution, or use a pretrained encoder (ResNet or EfficientNet backbone).
- Stronger augmentation (rotation, color jitter, random crops).
- Learning-rate scheduling and early stopping. Validation loss plateaued after about epoch 13.
- Multi-class segmentation using the full trimap.

## Acknowledgements

- Dataset: Parkhi, Vedaldi, Zisserman, Jawahar, *Cats and Dogs*, CVPR 2012 (Oxford-IIIT Pet).
- Architecture: Ronneberger, Fischer, Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, 2015.
