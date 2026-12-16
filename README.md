# Rice Image Classification with a CNN (PyTorch)

Classifies 5 rice varieties (Arborio, Basmati, Ipsala, Jasmine, Karacadag) from images with convolutional neural networks built from scratch in PyTorch.

## Data

[Rice Image Dataset](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset) by Murat Koklu: 75,000 images, 15,000 per variety.

- Images resized to 128 px
- Random split with a fixed seed (42): 70% train (52,500), 15% validation (11,250), 15% test (11,250)

## Models

| | Model 1 | Model 2 |
|---|---|---|
| Layers | 1 conv + 2 fully connected | 2 conv + 3 fully connected |
| Parameters | 14.8M | 5.4M |
| Training | 5 epochs, Adam (lr 0.001), batch 32 | same |
| **Test accuracy** | 98.07% | **99.48%** |

Per-class precision and recall for Model 2 are 0.99 or higher for all five varieties. Ipsala is the easiest class (1.00 for both models). In Model 1, Arborio and Jasmine have the lowest precision (0.95 and 0.96).

## What I learned

- Results from a single run are not stable. Before fixing the seed, Model 1 scored 98.74% and Model 2 95.46%; with a fixed seed the order flipped. Model 2's validation accuracy also dropped to 91% in epoch 3 before recovering, so the score depends on which epoch training stops at.
- The deeper model has fewer parameters: its second conv and pooling layer shrink the input to the fully connected layers, which hold most of the weights.
- I fixed a bug where class names were listed in a different order than the labels ImageFolder assigns. Overall accuracy was not affected, but per-class results were shown under the wrong names.

## Next steps

- Repeat training with several seeds and report the mean and spread
- Add data augmentation and early stopping
- Compare against a pretrained model (for example ResNet-18) with transfer learning

## Citation

Koklu, M., Cinar, I., & Taspinar, Y. S. (2021). Classification of rice varieties with deep learning methods. *Computers and Electronics in Agriculture*, 187, 106285. https://doi.org/10.1016/j.compag.2021.106285
