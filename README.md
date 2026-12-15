# Rice Image Classification with a CNN (PyTorch)

Classifies 5 rice varieties (Arborio, Basmati, Ipsala, Jasmine, Karacadag) from images with convolutional neural networks built from scratch in PyTorch.

## Data

[Rice Image Dataset](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset) by Murat Koklu: 75,000 images, 15,000 per variety.

- Images resized to 128 px
- Random split: 70% train (52,500), 15% validation (11,250), 15% test (11,250)

## Models

| | Model 1 | Model 2 |
|---|---|---|
| Layers | 1 conv + 2 fully connected | 2 conv + 3 fully connected |
| Parameters | 14.8M | 5.4M |
| Training | 5 epochs, Adam (lr 0.001), batch 32 | same |
| **Test accuracy** | **98.74%** | 95.46% |

## What I learned

- The simpler model generalized better. Model 2's validation accuracy swung between 95% and 99% across epochs, a sign of unstable training, so more layers did not mean better results here.
- Model 1 has more parameters mainly because its first fully connected layer takes a large flattened input.

## Next steps

- Fix the random seed so the split and results are reproducible
- Add data augmentation and early stopping
- Compare against a pretrained model (for example ResNet-18) with transfer learning

## Citation

Koklu, M., Cinar, I., & Taspinar, Y. S. (2021). Classification of rice varieties with deep learning methods. *Computers and Electronics in Agriculture*, 187, 106285. https://doi.org/10.1016/j.compag.2021.106285
