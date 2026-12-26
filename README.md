# Brain MRI Tumor Classification — DSC 311 (Fall 2026)

Team project for **Basic of AI Programming Skills**: classify brain MRI scans into four classes —
**glioma, meningioma, notumor, pituitary** — using transfer learning and fine-tuning, and compare
five pretrained CNNs against two from-scratch baselines.

> Research/demo project only. This is not a medical device and must not be used for diagnosis.

## Dataset

**Brain Tumor MRI Dataset** by Masoud Nickparvar on Kaggle:
<https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset>

- Four classes: `glioma`, `meningioma`, `notumor`, `pituitary` (combined Training and Testing folders,
  duplicate images removed, then one shared stratified 70/15/15 train/val/test split with seed 42).
- Preprocessing: resize to 224×224, grayscale conversion, Gaussian blur, **CLAHE** contrast
  enhancement (OpenCV), converted back to RGB. Each pretrained model applies its own ImageNet
  normalization inside the model graph (InceptionV3 resizes internally to 299×299).
- `notebooks/member1/member1_data_preprocessing.ipynb` uses the dataset already in `data/Training`
  and `data/Testing` (or downloads it with KaggleHub if missing), deduplicates images, creates the
  split, writes `notebooks/data/splits.csv`, and copies images into
  `notebooks/data/{train,val,test}/<class>/`. Every model notebook reads this same file via
  `notebooks/common.py`.

## Repository structure

```text
.
├── README.md                  ← this file
├── requirements.txt           ← all dependencies (notebooks + bonus apps)
├── data/                      ← local dataset: Training/ and Testing/ (not committed)
├── docs/README.md             ← baseline table, quantization summary, report links
├── models/README.md           ← trained model download links (models are written to notebooks/models/)
├── notebooks/
│   ├── common.py              ← shared split/preprocessing/result-saving helper
│   ├── requirements.txt
│   ├── member1/member1_data_preprocessing.ipynb
│   ├── member2/member2_baselines.ipynb
│   ├── member3/member3_vgg16.ipynb
│   ├── member3/member3_resnet50.ipynb
│   ├── member4/03_inceptionv3.ipynb
│   ├── member4/04_densenet121.ipynb
│   ├── member5/member5_mobilenetv2.ipynb
│   ├── member5/member5_comparison.ipynb
│   ├── member5/member5_quantization.ipynb   ← bonus: quantization
│   ├── member5/member5_bonus_demo.ipynb     ← optional: API test inside Colab
│   ├── member5/app.py                       ← bonus: Streamlit front end
│   ├── member5/README.md
│   └── member5/requirements.txt
└── api/
    ├── app.py                 ← bonus: FastAPI backend (Swagger UI at /docs)
    ├── webcam_client.py       ← bonus: real-time webcam client
    ├── requirements.txt
    └── README.md
```

## Team roles

| Member | Role / contribution |
|---|---|
| Member 1 | Dataset download, EDA, deduplication, shared 70/15/15 split, OpenCV preprocessing (`member1_data_preprocessing.ipynb`, `common.py`) |
| Member 2 | MLP and Custom CNN baselines, error analysis (`member2_baselines.ipynb`) |
| Member 3 | VGG16 and ResNet50 transfer learning + fine-tuning (`member3_vgg16.ipynb`, `member3_resnet50.ipynb`) |
| Member 4 | InceptionV3 and DenseNet121 transfer learning + fine-tuning (`03_inceptionv3.ipynb`, `04_densenet121.ipynb`) |
| Member 5 | MobileNetV2, final comparison, bonus deployment (`member5_mobilenetv2.ipynb`, `member5_comparison.ipynb`, `member5_quantization.ipynb`, `api/app.py`, `api/webcam_client.py`, `member5/app.py`) |

Every member commits their own work on GitHub. The course requires a team of 5 to compare **5
pretrained models**; the MLP and Custom CNN are extra baselines and are not counted toward the 5.
All seven models use the same split, seed 42, and test set used only for final evaluation.

## Setup

Python 3.10–3.12 is recommended (TensorFlow 2.15–2.19). From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter lab
```

On Google Colab (T4 GPU recommended): zip the whole `Brain_MRI_Project_FINAL` folder (including
`data/`), upload the zip through the Files pane, and unzip it in a cell:

```python
!unzip -q Brain_MRI_Project_FINAL.zip -d /content
```

Then open each notebook from `notebooks/` with **File → Open notebook → Upload** (or from the file
browser; double-clicking a `.ipynb` may show raw JSON) and click **Run All** in the order below in
the **same runtime**. You can also copy `notebooks/` to Google Drive between sessions, because
Colab's local files disappear when the runtime ends.

**Only the nine `.ipynb` files inside `notebooks/` are run.** `notebooks/common.py` is imported
automatically (do not run it), `data/` is only input data, and everything in `api/` plus
`notebooks/member5/app.py` is for the bonus deployment demos after training — not part of the
Colab training run. The notebooks locate `notebooks/` automatically, so they work whether Colab's
working directory is `/content`, the project root, `notebooks/`, or a member folder. If `data/` is
not uploaded, Member 1's notebook downloads the Kaggle dataset with KaggleHub automatically.

## Execution order (important)

Run each notebook from top to bottom with **Run All** so all cells execute and the saved `.ipynb`
contains visible outputs.

1. `notebooks/member1/member1_data_preprocessing.ipynb` — creates `notebooks/data/splits.csv` and the image folders.
2. `notebooks/member2/member2_baselines.ipynb` — MLP + Custom CNN.
3. `notebooks/member3/member3_vgg16.ipynb`
4. `notebooks/member3/member3_resnet50.ipynb`
5. `notebooks/member4/03_inceptionv3.ipynb`
6. `notebooks/member4/04_densenet121.ipynb`
7. `notebooks/member5/member5_mobilenetv2.ipynb`
8. `notebooks/member5/member5_comparison.ipynb` — requires all seven `results/<model>.json` files.
9. `notebooks/member5/member5_quantization.ipynb` — quantizes the best model and writes TFLite files.

Optional (not part of the training run): `notebooks/member5/member5_bonus_demo.ipynb` tests the
FastAPI endpoints inside Colab with `TestClient` and shows saved API output. Streamlit (`app.py`)
and the live webcam need a browser/camera, so run those locally (or via a tunnel); see the bonus
sections below.

After running, download the executed notebooks (File → Download → Download `.ipynb`) and commit
them with their outputs, plus the `notebooks/results/` JSON/CSV/PNG artifacts. Do not commit the raw
dataset. Trained `.keras` files can be shared via a download link in `models/README.md` if they are
too large for GitHub.

Expected outputs after a complete run:

- `notebooks/data/splits.csv`, `notebooks/data/{train,val,test}/`
- `notebooks/models/*.keras` for all seven models
- `notebooks/results/<model>.json`, confusion matrices, Grad-CAM images, `comparison.csv`,
  `metrics.png`, `tradeoffs.png`, `quantization_comparison.csv`, `quantization_tradeoff.png`
- `notebooks/models/<best>_float32.tflite`, `_dynamic_int8.tflite`, `_float16.tflite`
- `notebooks/docs/baseline_results.csv`, `notebooks/docs/quantization_result.json`

## Results and comparison

The comparison notebook chooses the best model by **validation macro F1** (so the test set does not
drive model selection) and reads one identically formatted result JSON per model. Copy the final
table from `notebooks/results/comparison.csv` into the README after the final run:

| Model | Accuracy | Precision | Recall | F1 | Val F1 | Params | Size (MB) | Train time (s) | Inference (ms) |
|---|---|---|---|---|---|---|---|---|---|
| MLP | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| CustomCNN | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| VGG16 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| ResNet50 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| InceptionV3 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DenseNet121 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| MobileNetV2 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

> Replace `_TBD_` with the real numbers from `notebooks/results/comparison.csv` after running. Do not
> estimate or invent metric values.

Performance graphs: `notebooks/results/metrics.png` and `notebooks/results/tradeoffs.png`.
Explainability: per-model `*_cm.png` confusion matrices and `*_gradcam_*.png` Grad-CAM examples for
correct and incorrect predictions (required for every model).

## Bonus features

### 1. Quantization (1 bonus point) — `notebooks/member5/member5_quantization.ipynb`

Takes the best model by validation F1 and converts it to three TFLite variants (float32,
dynamic-range int8, float16) without retraining. Reports **size, test accuracy/precision/recall/F1,
single-image latency, and agreement with the float model** in
`notebooks/results/quantization_comparison.csv` and `quantization_tradeoff.png`, with a JSON copy in
`notebooks/docs/quantization_result.json`.

### 2. FastAPI backend (1 bonus point) — `api/app.py`

Loads the trained `.keras` models **once at startup** (FastAPI lifespan), exposes Swagger UI at
`/docs`, a health endpoint, a model list endpoint, and a prediction endpoint that accepts an image
upload and returns the **top-3 classes with confidence scores**. The caller chooses the model with
the `model` query parameter; invalid files/unknown models return clear 4xx errors. Run from the
repository root:

```bash
pip install -r api/requirements.txt
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs> to test it in Swagger UI. Test endpoints directly:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/models
curl -X POST "http://127.0.0.1:8000/predict?model=MobileNetV2" \
     -F "file=@some_mri.jpg"
```

`model` accepts `MLP`, `CustomCNN`, `VGG16`, `ResNet50`, `InceptionV3`, `DenseNet121`,
`MobileNetV2`, or `best` (default when omitted). The API searches `models/` and `notebooks/models/`;
set `MODEL_DIR` to override the folder.

### 3. Small front end (1 bonus point) — `notebooks/member5/app.py`

Streamlit app that loads a trained model directly, lets the user pick any available model, upload an
MRI image, and shows the top-3 probabilities. From the repository root:

```bash
streamlit run notebooks/member5/app.py
# or from notebooks/:  streamlit run member5/app.py
```

### 4. Real-time webcam client (2 bonus points) — `api/webcam_client.py`

Live OpenCV webcam client loaded directly with a trained model. It classifies a center square
crop of the frame, averages the last 5 frames to reduce flicker, and overlays the predicted
class, its confidence, and the top-3 scores. Run locally on a machine with a webcam:

```bash
python api/webcam_client.py --source 0 --model best
python api/webcam_client.py --source 0 --model MobileNetV2 --roi 0.65 --mirror
python api/webcam_client.py --source demo.mp4 --model best
```

Press `Q` or `ESC` to quit. Use `--source 0` for the default webcam, another integer for a second
camera, or a video file path for a recorded demo.

## Reproducibility and fairness

- All models load `notebooks/data/splits.csv` through `common.get_split()`; the split is created
  once by Member 1 with seed 42.
- Test set is only used for final reported metrics; model selection uses validation F1.
- `common.preprocess` is shared by all notebooks, the API, webcam client, and Streamlit app.
- `member5_comparison.ipynb` validates that all seven models exist, share one seed, and provide the
  required metric keys.
- Absolute timings depend on hardware; compare timings only when measured on the same runtime.

## Grad-CAM and error analysis

Each pretrained model notebook generates Grad-CAM overlays on up to four correct and four incorrect
test predictions, saved under `notebooks/results/` (`*_gradcam_correct.png`,
`*_gradcam_incorrect.png` / `*_gradcam_wrong.png`). Grad-CAM shows which image regions influenced a
prediction; it is not a tumor segmentation or clinical proof.
