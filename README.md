# 🔬 Restoration Lab: RDNet vs U-Net

### Deep Learning-Based Image Reflection Removal

A computer vision project that explores and compares two deep learning approaches for removing unwanted reflections from images: a custom **U-Net architecture** and a pretrained **RDNet (Reflection Detection + Reflection Removal) pipeline**.

The project provides an interactive web application where users can upload images, run both restoration models, and compare their outputs. It also includes an evaluation pipeline to measure restoration quality quantitatively.

---

## 📌 Overview

Reflections on glass surfaces, windows, and transparent objects can significantly degrade image quality and obscure important visual information.

This project investigates how deep learning can be used to separate unwanted reflections from the original scene and reconstruct a cleaner image.

Two approaches are implemented:

- **U-Net:** A custom encoder-decoder convolutional neural network trained for image restoration.
- **RDNet:** A pretrained two-stage pipeline combining reflection detection and reflection removal networks.

The objective is to compare their restoration capabilities through visual inspection and quantitative evaluation.

## ✨ Features

- **Dual Model Comparison:** Compare restoration outputs from U-Net and RDNet.
- **Image Reflection Removal:** Process images to reduce unwanted reflections.
- **Interactive Web Interface:** Upload images and view restoration results through a browser-based application.
- **Pretrained Model Support:** Load pretrained model weights for inference.
- **Quantitative Evaluation:** Calculate SSIM and L1 error against ground-truth images.
- **Model Information:** View model architecture, summaries, and available training information.
- **Weight Verification:** Includes a utility to verify model checkpoint compatibility.

## 🧠 Models and Architecture

### 1. U-Net

U-Net is a convolutional neural network based on an encoder-decoder architecture with skip connections.

It consists of:

- **Encoder:** Extracts image features while progressively reducing spatial dimensions.
- **Bottleneck:** Captures deeper contextual information.
- **Decoder:** Reconstructs the restored image.
- **Skip Connections:** Preserve spatial information by connecting corresponding encoder and decoder layers.

The project uses a custom U-Net implementation with convolutional layers, ReLU activations, pooling, and transposed convolutions.

### 2. RDNet

RDNet follows a two-stage reflection-removal pipeline:

**Stage 1 – Reflection Detection (RD)**

Identifies reflection-related information in the input image using an EfficientNet-B3-based detection network.

**Stage 2 – Reflection Removal (RR)**

Uses a NAFNet-style restoration network to produce the reflection-reduced image.

The implementation uses pretrained checkpoints for both stages.

### Model Comparison

| Aspect | U-Net | RDNet |
|---|---|---|
| Architecture | Encoder-decoder CNN | Two-stage pipeline |
| Main components | Convolutional layers and skip connections | EfficientNet-B3 detector and NAFNet-style restorer |
| Weights | Custom checkpoint | Pretrained checkpoints |
| Processing | Direct image restoration | Detection followed by restoration |
| Evaluation | SSIM and L1 | SSIM and L1 |

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning and model inference |
| NumPy | Numerical operations |
| OpenCV | Image processing |
| Pillow | Image loading and manipulation |
| Flask | Backend web server |
| Flask-CORS | Cross-origin resource sharing |
| HTML, CSS, JavaScript | Frontend interface |
| Matplotlib | Visualization |

## 📂 Project Structure

```text
rdnet-vs-unet/
│
├── training/                  # Training-related files
│
├── weights/                   # Pretrained and trained model checkpoints
│   ├── unet.pth
│   ├── rdnet_det_ft195.pth
│   └── rdnet_rr_ft195.pth
│
├── models.py                  # U-Net and RDNet architecture definitions
│
├── server.py                  # Flask backend and model inference
│
├── evaluate.py                # Quantitative model evaluation
│
├── verify_weights.py          # Checkpoint verification utility
│
├── index.html                 # Web application interface
│
├── requirements.txt           # Project dependencies
│
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.9 or later
- pip
- Git
- PyTorch-compatible hardware (GPU recommended for faster inference)

### 1. Clone the Repository

```bash
git clone https://github.com/Ishi-cloud132/rdnet-vs-unet.git
```

Navigate to the project directory:

```bash
cd rdnet-vs-unet
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch build compatible with your CUDA version if necessary. Refer to the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 4. Verify Model Weights

Run the checkpoint verification utility:

```bash
python verify_weights.py
```

Ensure the required checkpoint files are available in the `weights/` directory.

## 🚀 Running the Application

Start the Flask server:

```bash
python server.py
```

By default, the application runs at:

```text
http://127.0.0.1:5000
```

Open this address in your web browser.

### Using the Application

1. Open the Restoration Lab interface.
2. Upload an image containing unwanted reflections.
3. Select the restoration model.
4. Run the image restoration process.
5. View and compare the generated outputs.
6. Explore the available model information and evaluation results.

## 📊 Model Evaluation

The project includes an evaluation script to compare U-Net and RDNet on the same test images.

Two evaluation metrics are used:

### 1. Structural Similarity Index (SSIM)

SSIM measures the structural similarity between a restored image and its ground-truth image.

- Higher SSIM indicates greater structural similarity.
- A value closer to 1 generally indicates better similarity.

### 2. L1 Error (Mean Absolute Error)

L1 measures the average absolute pixel-wise difference between the predicted image and the ground truth.

\[
L1 = \frac{1}{N}\sum_{i=1}^{N}|I_i-\hat I_i|
\]

Where:

- \(I\) represents the ground-truth image.
- \(\hat I\) represents the restored image.
- \(N\) represents the total number of pixel values.

Lower L1 error indicates a smaller pixel-wise difference.

### Running Evaluation

Prepare two directories:

```text
dataset/
├── input/
│   ├── image1.png
│   ├── image2.png
│   └── image3.png
│
└── ground_truth/
    ├── image1.png
    ├── image2.png
    └── image3.png
```

**Important:** Input and ground-truth images must have matching filenames (without extensions) and identical dimensions.

Run:

```bash
python evaluate.py dataset/input dataset/ground_truth
```

The script:

1. Matches images using their filenames.
2. Runs the original input through the evaluation baseline.
3. Generates predictions using U-Net and RDNet.
4. Calculates SSIM and L1 for each image.
5. Computes average scores across the dataset.
6. Saves the results to `eval_results.json`.

The evaluation results are also displayed in the application's training cards after restarting the server.

## 🔧 Configuration

The RDNet inference pipeline supports the following environment variables:

| Variable | Default | Description |
|---|---|---|
| `RDNET_VARIANT` | `ft195` | Selects the RDNet checkpoint variant (`ft195` or `base`). |
| `RDNET_MAX_SIDE` | `1024` | Maximum image side length used for RDNet processing. |
| `PORT` | `5000` | Flask server port. |

Example:

**Windows PowerShell:**
```powershell
$env:RDNET_VARIANT="ft195"
$env:RDNET_MAX_SIDE="1024"
python server.py
```

**Linux / macOS:**
```bash
export RDNET_VARIANT=ft195
export RDNET_MAX_SIDE=1024
python server.py
```

## 🎯 Project Objectives

- Explore deep learning approaches for image reflection removal.
- Understand encoder-decoder architectures through U-Net.
- Investigate pretrained, multi-stage restoration pipelines through RDNet.
- Compare model outputs under consistent evaluation conditions.
- Understand the relationship between visual restoration quality and quantitative image similarity metrics.

## 🔮 Future Improvements

- Expand evaluation to larger and more diverse image datasets.
- Introduce additional image restoration architectures.
- Compare inference time, computational complexity, and memory consumption.
- Add more quantitative metrics such as PSNR.
- Improve model visualization and side-by-side comparisons.
- Explore model optimization for faster inference.

## 📚 References

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [NAFNet: Simple Baselines for Image Restoration](https://arxiv.org/abs/2204.04676)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Flask Documentation](https://flask.palletsprojects.com/)

## 👩‍💻 Contributors

Developed as a deep learning and computer vision project exploring image restoration and comparative model evaluation.
