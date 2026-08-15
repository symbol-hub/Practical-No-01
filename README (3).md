# Brain Tumor Classification — CNN vs Transfer Learning

Practical No-01: Image Classification using CNN and Transfer Learning.

This project classifies brain MRI scans as **tumor** or **no tumor**, comparing a CNN trained from scratch against a pretrained ResNet50 fine-tuned on the same data (transfer learning).

## Reference paper

Krishnapriya, S., & Karuna, Y. (2023). *Pre-trained deep learning models for brain MRI image classification.* Frontiers in Human Neuroscience, 17:1150120.
https://doi.org/10.3389/fnhum.2023.1150120

The paper does the same kind of task — brain MRI, tumor vs non-tumor — using pretrained VGG-19, VGG-16, ResNet50 and InceptionV3. VGG-19 was their best model (99.48% accuracy), ResNet50 got 97.92%. This project reproduces the ResNet50 side of that with a smaller/simpler setup.

## Dataset

[Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) (Navoneel Chakrabarty, Kaggle) — the same dataset used in the paper.

- 253 images total — 155 tumor (`yes`), 98 non-tumor (`no`)
- Split 80/20 into training (203 images) and validation (50 images)

## How to run

1. Open `Practical_01_CNN_TransferLearning_BrainMRI.ipynb` in Google Colab.
2. Turn on GPU: **Runtime → Change runtime type → GPU**.
3. Run the cells top to bottom.
4. When asked, paste in a Kaggle API token (get one free at kaggle.com/settings → API → Create New API Token).

That's it — the notebook downloads the dataset, trains both models, and prints/plots all the results.

## Models

**CNN from scratch** — 3 convolution + max-pooling blocks, then a dense layer, no pretrained weights. Everything is learned from the 253 training images.

**ResNet50 (transfer learning)** — ResNet50 pretrained on ImageNet, convolution layers frozen, with a small new classifier head (GlobalAveragePooling → Dense(64) → Dropout → Dense(1)) trained on top.

Both models: image size 150×150, batch size 16, Adam optimizer, binary cross-entropy loss, 15 epochs.

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| CNN from scratch | 82.00% | 87.50% | 84.85% | 86.15% |
| ResNet50 (Transfer Learning) | 86.00% | 82.50% | 100.00% | 90.41% |

**ResNet50 came out ahead on accuracy and F1**, and caught every actual tumor case in the validation set (100% recall), though it was a bit more likely to call a healthy scan "tumor" (lower precision). The from-scratch CNN was more balanced between precision and recall but scored lower overall — expected, since it had to learn everything from just ~200 images instead of starting from features already learned on ImageNet.

## Comparison with the paper

| Model | Dataset | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|
| VGG-19 (paper, best model) | 305 images | 99.48% | 98.76% | 100% | 99.17% |
| ResNet50 (paper) | 305 images | 97.92% | 87.27% | 77.77% | 82.24% |
| ResNet50 (this project) | 253 images | 86.00% | 100.00% | 82.50% | 90.41% |

Our ResNet50 recall is actually higher than the paper's (100% vs 87.27%), but our overall accuracy is lower (86% vs 97.92%). Reasonable explanations:
- The paper trains on 305 images after augmenting the non-tumor class; we trained on the original 253 without that extra balancing.
- The paper trains for a fixed 25 epochs; we used 15.
- Different train/validation split — with only 50 validation images, a handful of mistakes swings the percentages a lot.
- The paper's ResNet50 also freezes the base entirely and doesn't report fine-tuning later layers, similar to this setup — so the gap is mostly about data size and epoch budget, not the architecture itself.

## What could be improved

- The dataset is tiny (253 images), so results shift noticeably depending on the random train/validation split — running multiple seeds would give a more reliable estimate.
- The classes are imbalanced (155 tumor vs 98 non-tumor); using `class_weight` during training could reduce the bias toward predicting "tumor."
- Only ResNet50 was tried for transfer learning — the paper's own best model was VGG-19, worth trying here too.
- Unfreezing and fine-tuning some of ResNet50's later layers (instead of leaving it fully frozen) would likely close more of the gap with the paper's numbers.

## Files

- `Practical_01_CNN_TransferLearning_BrainMRI.ipynb` — the full notebook (code, training, evaluation)
- `Practical_01_Report.docx` — written report matching the assignment template
- `README.md` — this file

## Author

[Your Name] — [Your Student ID]
GitHub: [Insert GitHub Link]
