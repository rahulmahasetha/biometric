"""
Strict Multimodal Biometric Verification Script (Offline Testing)

This script validates matching accuracy by accepting path inputs for face, fingerprint,
and palmprint modalities, comparing extracted embeddings against enrolled databases
with strict threshold gating and transformer fusion.
"""

import os
import sys
import logging
import cv2
import numpy as np
import torch
from typing import Optional

# Configure clean logging format
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("OfflineVerifier")

# Setup project root pathing
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

# Import custom neural network models
from fingerprintv2.model_fp import FingerprintNet
from palmprint.model_p import PalmprintNet
from transform.transformer_feature_fusion import TransformerFeatureFusion

# Configure execution device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

logger.info(f"Using deep learning device: {device.type.upper()}")

# Load system reference databases
try:
    logger.info("Loading template databases...")
    face_database = np.load(os.path.join(ROOT_DIR, "templates", "face_db.npy"), allow_pickle=True).item()
    fingerprint_database = np.load(os.path.join(ROOT_DIR, "fingerprintv2", "fp_db.npy"), allow_pickle=True).item()
    palmprint_database = np.load(os.path.join(ROOT_DIR, "palmprint", "palm_db.npy"), allow_pickle=True).item()
    
    fused_db_raw = np.load(os.path.join(ROOT_DIR, "transform", "fused_db.npy"), allow_pickle=True).item()
    fused_database = {
        user: torch.tensor(feat, dtype=torch.float32, device=device)
        for user, feat in fused_db_raw.items()
    }
except Exception as e:
    logger.critical(f"Failed to load databases: {e}")
    sys.exit(1)

# Load neural network models
try:
    logger.info("Initializing neural network checkpoints...")
    
    # Initialize Face Analysis (InsightFace ArcFace)
    ctx_id = 0 if device.type in ["cuda", "mps"] else -1
    from insightface.app import FaceAnalysis
    face_analysis_app = FaceAnalysis(name="buffalo_l")
    face_analysis_app.prepare(ctx_id=ctx_id, det_size=(640, 640))
    
    # Initialize Fingerprint ResNet18-grayscale
    fingerprint_model = FingerprintNet().to(device)
    fingerprint_model.load_state_dict(
        torch.load(os.path.join(ROOT_DIR, "fingerprintv2", "fp_model.pth"), map_location=device)
    )
    fingerprint_model.eval()
    
    # Initialize Palmprint ResNet18-grayscale
    palmprint_model = PalmprintNet().to(device)
    palmprint_model.load_state_dict(
        torch.load(os.path.join(ROOT_DIR, "palmprint", "palm_model.pth"), map_location=device)
    )
    palmprint_model.eval()
    
    # Initialize Transformer Feature Fusion
    fusion_model = TransformerFeatureFusion().to(device)
    fusion_model.load_state_dict(
        torch.load(os.path.join(ROOT_DIR, "transform", "fusion_transformer.pth"), map_location=device)
    )
    fusion_model.eval()
    
    logger.info("All neural networks loaded successfully.")
except Exception as e:
    logger.critical(f"Model initialization failed: {e}")
    sys.exit(1)


def load_grayscale_image(path: str) -> Optional[np.ndarray]:
    """Loads an image as grayscale. Handles directories by taking the first valid file."""
    if os.path.isdir(path):
        image_files = [
            f for f in os.listdir(path)
            if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp"))
        ]
        if not image_files:
            return None
        path = os.path.join(path, image_files[0])
    
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        logger.warning(f"Could not load grayscale image: {path}")
    return img


def extract_face_embedding(path: str) -> Optional[torch.Tensor]:
    """Extracts the Face (ArcFace) embedding from a path."""
    img = cv2.imread(path)
    if img is None:
        logger.warning(f"Could not read face image: {path}")
        return None
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = face_analysis_app.get(rgb_img)
    if not faces:
        logger.warning("No face detected.")
        return None
    return torch.tensor(faces[0].normed_embedding, dtype=torch.float32, device=device)


def extract_fingerprint_embedding(path: str) -> Optional[torch.Tensor]:
    """Extracts fingerprint features using PyTorch FingerprintNet."""
    img = load_grayscale_image(path)
    if img is None:
        return None
    resized_img = cv2.resize(img, (128, 128)) / 255.0
    tensor_input = torch.tensor(resized_img, dtype=torch.float32, device=device)
    tensor_input = tensor_input.unsqueeze(0).unsqueeze(0)
    
    with torch.no_grad():
        embedding = fingerprint_model(tensor_input)[0]
    return embedding / torch.norm(embedding)


def extract_palmprint_embedding(path: str) -> Optional[torch.Tensor]:
    """Extracts palmprint features using PyTorch PalmprintNet."""
    img = load_grayscale_image(path)
    if img is None:
        return None
    resized_img = cv2.resize(img, (128, 128)) / 255.0
    tensor_input = torch.tensor(resized_img, dtype=torch.float32, device=device)
    tensor_input = tensor_input.unsqueeze(0).unsqueeze(0)
    
    with torch.no_grad():
        embedding = palmprint_model(tensor_input)[0]
    return embedding / torch.norm(embedding)


def main() -> None:
    """Verifies a set of inputs using strict multi-modal criteria."""
    print("\n" + "=" * 60)
    print("           STRICT MULTIMODAL OFFLINE AUTHENTICATOR")
    print("=" * 60)
    
    # Prompt the user for biometric image paths
    face_path = input("Enter Face image file path       : ").strip().strip("'\"")
    fp_path   = input("Enter Fingerprint image file path: ").strip().strip("'\"")
    palm_path = input("Enter Palmprint image file path  : ").strip().strip("'\"")
    
    if not os.path.exists(face_path) or not os.path.exists(fp_path) or not os.path.exists(palm_path):
        logger.error("One or more input files do not exist. Please check your paths.")
        sys.exit(1)
        
    logger.info("Extracting spatial features across modalities...")
    face_emb = extract_face_embedding(face_path)
    fp_emb   = extract_fingerprint_embedding(fp_path)
    palm_emb = extract_palmprint_embedding(palm_path)
    
    if face_emb is None or fp_emb is None or palm_emb is None:
        logger.critical("Biometric extraction failed on one or more inputs.")
        sys.exit(1)
        
    # Strict matching thresholds
    face_threshold = 0.75
    finger_threshold = 0.75
    palm_threshold = 0.75
    fusion_threshold = 0.91
    
    best_identity = None
    best_score = -1.0
    
    logger.info("Matching query embeddings against system databases...")
    
    for user_id in face_database.keys():
        face_ref = torch.tensor(face_database[user_id], dtype=torch.float32, device=device)
        fp_ref   = torch.tensor(fingerprint_database[user_id], dtype=torch.float32, device=device)
        palm_ref = torch.tensor(palmprint_database[user_id], dtype=torch.float32, device=device)
        
        # Calculate cosine similarity metrics
        face_sim = torch.cosine_similarity(face_emb.unsqueeze(0), face_ref.unsqueeze(0)).item()
        fp_sim   = torch.cosine_similarity(fp_emb.unsqueeze(0), fp_ref.unsqueeze(0)).item()
        palm_sim = torch.cosine_similarity(palm_emb.unsqueeze(0), palm_ref.unsqueeze(0)).item()
        
        # Strict gating check: reject user if ANY single modality score is below threshold
        if face_sim < face_threshold or fp_sim < finger_threshold or palm_sim < palm_threshold:
            continue
            
        # Modalities passed strict gating, calculate overall Transformer Fusion Similarity
        with torch.no_grad():
            fused_query = fusion_model(
                face_emb.unsqueeze(0),
                fp_emb.unsqueeze(0),
                palm_emb.unsqueeze(0)
            )
            
        fused_ref = fused_database[user_id].unsqueeze(0)
        fusion_sim = torch.cosine_similarity(fused_query, fused_ref).item()
        
        if fusion_sim >= fusion_threshold and fusion_sim > best_score:
            best_score = fusion_sim
            best_identity = user_id
            
    print("\n" + "=" * 18 + " VERIFICATION RESULT " + "=" * 21)
    if best_identity is not None:
        print(f"  Matched Identity   : User {best_identity}")
        print(f"  Fusion Similarity  : {best_score:.4f}")
        print("  STATUS             : ACCESS GRANTED (Verification Succeeded)")
    else:
        print("  STATUS             : ACCESS DENIED (No matching profile passed thresholds)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()