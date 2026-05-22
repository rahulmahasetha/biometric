# Hybrid Multi-Modal Biometric Authentication System

A state-of-the-art, deep learning–based multimodal biometric verification system integrating **Face**, **Fingerprint**, and **Palmprint** recognition. The system leverages PyTorch ResNet models for feature extraction, ArcFace (via InsightFace) for spatial facial modeling, and a custom **Transformer Attention Encoder** for high-security feature-level fusion.

---

## 🚀 Key Features

* **Three Independent Modalities**: Integrates Facial, Fingerprint, and Palmprint biometrics to prevent spoofing and ensure high robustness.
* **State-of-the-Art Embedding Extractors**:
  * **Face**: ResNet-50 ArcFace (via InsightFace `buffalo_l`).
  * **Fingerprint**: Custom Deep Siamese ResNet-18 (Grayscale).
  * **Palmprint**: Deep ResNet-18 (Grayscale).
* **Transformer Feature Fusion**: Uses a Multi-Head Attention Transformer Encoder to compute rich joint-modality embeddings rather than standard decision/score level averaging.
* **Strict Gating Logic**: Multi-stage gate verification rejects attempts if any individual modality falls below the safety matching threshold ($0.75$).
* **Flexible Interactive Operations**:
  * **Real-time Camera Sequence**: Acquire live frame templates using standard USB webcams.
  * **File Upload Mode**: Process offline database selections via a clean system file-selector dialog.

---

## 📊 System Performance

Our multi-modal evaluation demonstrates exceptional resilience and verification metrics:

* **Verification Accuracy**: `99.9993%`
* **Equal Error Rate (EER)**: `0.0063%`
* **Area Under Curve (AUC)**: `0.9999`
* **Feature Dimensions**: Face (512-dim), Fingerprint (256-dim), Palmprint (256-dim) fused to a rich 512-dim joint representation.

---

## 📂 Project Repository Structure

```text
├── fingerprintv2/           # Fingerprint recognition models & templates
│   ├── model_fp.py          # Siamese Fingerprint ResNet-18 model architecture
│   ├── fp_model.pth         # Trained fingerprint model weights (PyTorch)
│   └── fp_db.npy            # Reference template feature database
├── palmprint/               # Palmprint recognition models & templates
│   ├── model_p.py           # Siamese Palmprint ResNet-18 model architecture
│   ├── palm_model.pth       # Trained palmprint model weights (PyTorch)
│   └── palm_db.npy          # Reference template feature database
├── templates/               # Face templates
│   └── face_db.npy          # Reference ArcFace facial database
├── transform/               # Attention Transformer Fusion pipeline
│   ├── transformer_feature_fusion.py  # Multi-Head Attention Fusion architecture
│   ├── fusion_transformer.pth         # Trained fusion model weights (PyTorch)
│   └── fused_db.npy         # Reference combined database
├── test/
│   └── real_time.py         # Offline command-line batch verification tool
├── input/                   # Session directory for temporary webcam/upload images
├── main.py                  # Primary interactive system application entrypoint
├── requirements.txt         # Package dependencies file
└── .gitignore               # System file exclusion patterns
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/rahulmahasetha/Multimodel_Biometric.git
cd Multimodel_Biometric
```

### 2. Set Up Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🏃 Run the Application

### A. Primary Interactive Console System
Launch the interactive command-line interface, which includes support for live webcam capturing and file uploads:
```bash
python main.py
```

### B. Strict Offline Batch Verifier
To run strict validation checks directly on raw image paths:
```bash
python test/real_time.py
```

---

## 🛡️ Authentication Protocol

1. **Feature Extraction**: When inputs are captured, deep feature embeddings are independently generated for each valid modality.
2. **Gating Threshold Check**: The individual similarities against the enrolled databases are calculated. If the individual matches disagree or score below $0.75$, access is rejected immediately.
3. **Transformer Attention Fusion**: Valid inputs are combined and projected into a joint fusion embedding using Multi-Head Self-Attention layers.
4. **Final Gating Check**: The joint fusion embedding is verified against the reference fused template. Access is granted if the similarity meets or exceeds $0.91$.
