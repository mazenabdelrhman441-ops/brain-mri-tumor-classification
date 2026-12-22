# brain-mri-tumor-classification
Brain MRI Tumor Classification


Repository Structure

• data/splits.csv: Unified train/validation/test split (70% / 15% / 15%) using relative paths.
• notebooks/: Data preprocessing and modeling notebooks.
• models/: Saved model weights and checkpoints.
• docs/: Project documentation and reports.

Dataset

Download the dataset from Kaggle using kagglehub:
python
import kagglehub
path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
Use code with caution.

Loading the Unified Split

Do not re-split the dataset. Load data/splits.csv and prepend your local path to the filepath column:
python
import os
import pandas as pd

splits_df = pd.read_csv("data/splits.csv")
splits_df["full_path"] = splits_df["filepath"].apply(lambda p: os.path.join(path, p))
Use code with caution.

Unified Team Settings

• Random Seed: 42 (set this for random, numpy, and your framework torch or tensorflow).
• Image Preprocessing (OpenCV): Grayscale, Gaussian Blur (3, 3), CLAHE (clipLimit=2.0, tileGridSize=(8, 8)), resize to 224x224, convert to 3-channel RGB, and normalize pixels to [0, 1].
• Training Augmentation: Random Horizontal Flip (p=0.5) and Random Rotation (±15°).
