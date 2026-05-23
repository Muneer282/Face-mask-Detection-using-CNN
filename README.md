# Face Mask Detection



Python
TensorFlow
License

**A deep learning model that classifies face images as mask-wearing or not.**

[Features](#features) • [Project Structure](#project-structure) • [Installation](#installation) • [Usage](#usage) • [Publishing to GitHub](#publishing-to-github)



---

## Overview

**Face Mask Detection** uses a Convolutional Neural Network (CNN) built with **TensorFlow / Keras** to classify face images into two categories:


| Class          | Description                  |
| -------------- | ---------------------------- |
| `with_mask`    | Person is wearing a mask     |
| `without_mask` | Person is not wearing a mask |


The model is trained on a folder-organized image dataset, then saved to `face_mask_detector_model.h5` for inference on new images.

---

## Features

- Binary classification with a **Sigmoid** output layer
- **CNN** architecture with three convolutional blocks, **MaxPooling**, and **Dropout**
- Automatic pixel normalization via a `Rescaling` layer
- Modern Keras data loading with `image_dataset_from_directory`
- Ready-to-use training (`app.py`) and inference (`predict.py`) scripts
- Dependency management via **[uv](https://docs.astral.sh/uv/)** and `pyproject.toml`

---

## Model Architecture

```
Input (150×150×3)
    ↓
Rescaling (1/255)
    ↓
Conv2D(32) → MaxPooling2D
    ↓
Conv2D(64) → MaxPooling2D
    ↓
Conv2D(128) → MaxPooling2D
    ↓
Flatten → Dense(128) → Dropout(0.5) → Dense(1, sigmoid)
```


| Setting       | Value               |
| ------------- | ------------------- |
| Image size    | 150 × 150           |
| Optimizer     | Adam                |
| Loss function | Binary Crossentropy |
| Batch size    | 32                  |
| Epochs        | 10                  |


---

## Dataset

You can download dataset from the following link => [https://www.kaggle.com/datasets/omkargurav/face-mask-dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)


Images must be organized as follows (the `dataset/` folder is **not uploaded** to GitHub due to its size):

```
dataset/
├── train/
│   ├── with_mask/      # 2,723 images
│   └── without_mask/   # 2,828 images
└── validation/
    ├── with_mask/      # 1,002 images
    └── without_mask/   # 1,000 images
```

> **Note:** During training, Keras sorts folders alphabetically (`with_mask` = 0, `without_mask` = 1). The `predict.py` script maps this ordering when displaying results.

---

## Project Structure

```
Face-Mask-Detection/
├── app.py                          # Train and save the model
├── predict.py                      # Run inference on a single image
├── face_mask_detector_model.h5     # Trained model weights (~55 MB)
├── image-for-test/                 # Sample test images
├── pyproject.toml                  # Dependencies (uv / pip)
├── uv.lock
├── .python-version
└── README.md
```

---

## Requirements

- **Python** 3.12 or newer
- **TensorFlow** ≥ 2.21
- **Pillow** ≥ 12.2

---

## Installation

### Using uv (recommended)

```bash
git clone https://github.com/YOUR_USERNAME/Face-Mask-Detection.git
cd Face-Mask-Detection
uv sync
```

### Using pip

```bash
git clone https://github.com/YOUR_USERNAME/Face-Mask-Detection.git
cd Face-Mask-Detection
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install tensorflow pillow
```

---

## Usage

### 1. Train the model

Make sure the `dataset/` folder exists with the structure above, then run:

```bash
uv run python app.py
```

After training completes, `face_mask_detector_model.h5` is saved in the project root.

### 2. Predict on an image

1. Place your image in the project (e.g. inside `image-for-test/`)
2. Update the image path in `predict.py`:

```python
IMAGE_NAME = "image-for-test/test_person.jpg"
```

1. Run the script:

```bash
uv run python predict.py
```

**Example output:**

```
Loading face mask detection model...
Result: Wearing a Mask ✅ (Confidence: 94.32%)
```


| Output score (0–1) | Meaning                             |
| ------------------ | ----------------------------------- |
| `< 0.5`            | Wearing a mask (`with_mask`)        |
| `≥ 0.5`            | Not wearing a mask (`without_mask`) |


---

## Future Improvements

- Web UI (Streamlit / Gradio)
- Automatic face detection before classification (OpenCV / MTCNN)
- Real-time webcam support
- Export to TensorFlow Lite for mobile deployment

---

## License

This project is released under the **MIT License** — free to use and modify with attribution.

---

## Contributing

Contributions are welcome! Open an **Issue** or submit a **Pull Request** to improve the code or documentation.

---



Built with TensorFlow and Python

If you find this project useful, consider giving it a star

