# Brain MRI Tumor Classification

Deep learning models that classify brain MRI scans into 4 classes: **Glioma, Meningioma, Pituitary, No Tumor**.

**Live demo:** https://brain-mri-mazen.streamlit.app

> Educational project only. Not a medical diagnostic tool.

## Dataset

[Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset): 7,013 images after removing 187 duplicates, split 70/15/15 (seed 42). The split is saved in `data/splits.csv`.

## Preprocessing

Grayscale, Gaussian blur (3x3), CLAHE (clip 2.0, grid 8x8), resize to 224x224, 3-channel RGB. Each model applies its own input scaling. Training augmentation: horizontal flip and rotation (±15°).

## Results (test set)

| Model | Accuracy | F1 (macro) | Params (M) | Size (MB) | Train time (s) | Inference (ms) |
|---|---|---|---|---|---|---|
| VGG16 | 97.9% | 0.979 | 14.7 | 168.5 | 1339 | 28 |
| ResNet50 | 96.8% | 0.968 | 23.6 | 211.5 | 801 | 241 |
| InceptionV3 | 95.2% | 0.953 | 21.8 | 145.8 | 626 | 316 |
| MobileNetV2 | 93.4% | 0.935 | 2.3 | 23.2 | 268 | 170 |
| DenseNet121 | 91.9% | 0.919 | 7.0 | 38.4 | 581 | 486 |
| Custom CNN | 89.0% | 0.890 | 0.4 | 4.8 | 693 | 16 |
| MLP | 73.7% | 0.712 | 2.2 | 26.0 | 610 | 10 |

**Best model:** VGG16 has the highest accuracy. MobileNetV2 is a much smaller option if size matters.

![Metrics](screenshots/metrics.png)
![Trade-offs](screenshots/tradeoffs.png)

## Quantization (VGG16)

| Format | Size (MB) | Accuracy |
|---|---|---|
| Keras | 168.5 | 97.91% |
| TFLite float16 | 28.1 | 97.91% |
| TFLite dynamic int8 | 14.1 | 97.81% |

The int8 model is much smaller, but in our test it ran slower than the Keras model (448 ms vs 37 ms).

## Explainability (Grad-CAM, VGG16)

Correct predictions:
![Correct](screenshots/VGG16_gradcam_correct.png)

Incorrect predictions:
![Incorrect](screenshots/VGG16_gradcam_incorrect.png)

## Repository structure

- `common.py`: shared split, preprocessing and result saving
- `data/`: download script and the shared split
- `notebooks/`: data preprocessing, transfer learning models, comparison and quantization
- `member2_baselines.ipynb`: MLP and custom CNN
- `models/`: quantized VGG16
- `screenshots/`: metrics, confusion matrices, Grad-CAM
- `webapp/`: Streamlit demo

## Run the web demo

```bash
pip install -r webapp/requirements.txt
streamlit run webapp/streamlit_app.py
```

## Team contributions

- **Mazen Abdelrhman:** InceptionV3, DenseNet121, web demo deployment
- Other parts (baselines, VGG16, ResNet50, MobileNetV2, comparison, quantization) were built by the rest of the team
