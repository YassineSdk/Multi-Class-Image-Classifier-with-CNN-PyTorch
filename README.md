# Intel Image Classification with a CNN (PyTorch)

A multi-class image classifier built from scratch in PyTorch. It recognizes six natural and urban scene categories from the Intel Image Classification dataset.

The full code and analysis are in the notebook `intel-image-classification-pytorch.ipynb`, which was run on Kaggle with a CUDA GPU.

## Dataset

[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (Kaggle). Images show natural scenes in six classes:

| Class      | Label | Description                    |
|------------|-------|--------------------------------|
| buildings  | 0     | Urban buildings and structures |
| forest     | 1     | Forests and tree-covered areas |
| glacier    | 2     | Snowy/glacial regions          |
| mountain   | 3     | Mountains and highlands        |
| sea        | 4     | Ocean and coastal areas        |
| street     | 5     | Streets and urban roads        |

The dataset is split into three folders:

| Folder     | Use                               | Images |
|------------|-----------------------------------|--------|
| `seg_train`| Training                          | ~14,000 (1) |
| `seg_test` | Evaluation after each epoch       | 3,000 (1)   |
| `seg_pred` | Unlabeled images, inference only  | 7,301  |

(1) The notebook does not print these sizes directly. They are inferred from the logged accuracy values and match the standard dataset split.

## Preprocessing

Applied to every image with `torchvision.transforms`:

1. Resize to 150 x 150
2. Convert to tensor
3. Normalize with mean `0.5` and std `0.5` on all three channels

No data augmentation is used. Data is loaded with `ImageFolder` and `DataLoader` (batch size 32, shuffled).

## Model architecture

A custom CNN (`CNN_Model`) with three convolutional blocks and a classifier head:

| Layer                                         | Output shape      |
|-----------------------------------------------|-------------------|
| Conv2d(3, 32, 3, pad 1) + ReLU + MaxPool(2)   | 32 x 75 x 75      |
| Conv2d(32, 64, 3, pad 1) + ReLU + MaxPool(2)  | 64 x 37 x 37      |
| Conv2d(64, 128, 3, pad 1) + ReLU + MaxPool(2) | 128 x 18 x 18     |
| Flatten                                       | 41,472            |
| Linear(41,472, 512) + ReLU                    | 512               |
| Dropout(0.5)                                  | 512               |
| Linear(512, 6)                                | 6 (class logits)  |

## Training setup

| Setting       | Value                            |
|---------------|----------------------------------|
| Loss          | `CrossEntropyLoss`               |
| Optimizer     | Adam, learning rate 0.001        |
| Batch size    | 32                               |
| Epochs        | 25                               |
| Device        | CUDA GPU (Kaggle)                |

Training and evaluation metrics (loss and accuracy) are recorded every epoch and plotted at the end.

## Results

| Metric                         | Value                        |
|--------------------------------|------------------------------|
| Final training accuracy        | 99.39% (epoch 24)            |
| Peak training accuracy         | 99.70% (epoch 16)            |
| Final test accuracy            | 80.23% (epoch 24)            |
| Best test accuracy             | 83.93% (epoch 2)             |

Selected epochs:

| Epoch | Train acc | Test acc | Train loss | Test loss |
|-------|-----------|----------|------------|-----------|
| 0     | 63.05%    | 72.60%   | 416.86     | 67.97     |
| 2     | 85.52%    | 83.93%   | 175.50     | 43.24     |
| 4     | 95.17%    | 83.90%   | 61.92      | 62.06     |
| 12    | 99.39%    | 81.13%   | 11.07      | 120.77    |
| 24    | 99.39%    | 80.23%   | 10.22      | 154.49    |

Loss values are summed over batches within each epoch, not averaged.

### Analysis

- **Fast early learning.** Test accuracy rises from 72.6% to about 84% within the first three epochs.
- **Overfitting.** Training accuracy keeps climbing to about 99%, while test accuracy peaks around epoch 2 to 4 and then drifts down to 80 to 82%. Test loss grows steadily, from 43 at epoch 2 to over 150 by the end.
- **Generalization gap.** The final gap of roughly 19 points between training and test accuracy shows the model memorizes the training set rather than generalizing.

## Inference on unlabeled images

The trained model predicts labels for the 7,301 images in `seg_pred`. The notebook prints the first 10 predictions, builds a DataFrame of image paths and predicted labels, and displays a 10 x 10 grid of images with their predicted class. Since these images have no ground-truth labels, no accuracy is computed on them.

## Saved model

The model is exported as TorchScript (`torch.jit.script`) and saved as `intel_model.pt` and `model_scripted.pt`. Load it with:

```python
import torch
model = torch.jit.load("model_scripted.pt")
model.eval()
```

## How to run

1. Open the notebook on Kaggle with the Intel Image Classification dataset attached and a GPU enabled. The data paths in the notebook point to `/kaggle/input/intel-image-classification/`.
2. To run locally, download the dataset and update `train_dir`, `test_dir`, and `pred_dir` to your local paths.
3. Install dependencies, for example with `uv`:

```
uv add torch torchvision numpy pandas scikit-learn matplotlib seaborn pillow tqdm
```

4. Run all cells in order.

## Limitations and possible improvements

These points follow from what the notebook shows:

- **Overfitting** is clear from the metrics. Data augmentation, weight decay, early stopping, or a pretrained backbone could help narrow the gap.
- **No separate validation set.** The `seg_test` data is evaluated every epoch, so the reported best test accuracy is optimistic if used to choose an epoch.
- **Dropout is not active during most of training.** `model.train()` is called once before the epoch loop, but `model.eval()` runs after the first epoch's training pass and the model is never switched back. From epoch 1 onward, training runs with dropout disabled, which likely contributes to the overfitting. Calling `model.train()` at the start of each epoch would fix this.
- **Inconsistent accuracy scales in stored metrics.** Training accuracy is stored as a percentage, while test accuracy is stored as a fraction, so the plots use different scales. The printed log uses percentages for both.
- **The confusion matrix and per-class metrics are imported but not computed.** Adding them would show which classes are confused (for example glacier vs. mountain).
