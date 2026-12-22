# downloads the Brain Tumor MRI dataset from Kaggle
import kagglehub

path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
print("Dataset downloaded to:", path)
print("Copy the Training and Testing folders into data/")
