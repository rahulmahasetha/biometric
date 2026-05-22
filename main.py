"""
Hybrid Multi-Modal Biometric Authentication System

This script serves as the primary entrypoint for the Hybrid Multi-Modal Biometric
System, incorporating Face, Fingerprint, and Palmprint recognition. It includes
support for both real-time webcam capture and local image uploads, fusing
extracted features via a Transformer Encoder architecture.
"""

import os
import sys
import logging
import cv2
import numpy as np
import torch
from typing import Dict, Optional, Tuple, List
from tkinter import Tk, filedialog

# Configure clean logging format
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("BiometricSystem")

# Setup project root pathing
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

# Import custom neural network models
from fingerprintv2.model_fp import FingerprintNet
from palmprint.model_p import PalmprintNet
from transform.transformer_feature_fusion import TransformerFeatureFusion

# Global model and database holders
device: torch.device = torch.device("cpu")
face_analysis_app = None
fingerprint_model: Optional[FingerprintNet] = None
palmprint_model: Optional[PalmprintNet] = None
fusion_model: Optional[TransformerFeatureFusion] = None

face_database: Optional[Dict[str, np.ndarray]] = None
fingerprint_database: Optional[Dict[str, np.ndarray]] = None
palmprint_database: Optional[Dict[str, np.ndarray]] = None
fused_database: Optional[Dict[str, torch.Tensor]] = None


def check_system_assets() -> bool:
    """
    Verifies that all required PyTorch checkpoints and database files
    are present in the workspace.
    
    Returns:
        bool: True if all assets are present, False otherwise.
    """
    required_paths = [
        os.path.join(ROOT_DIR, "templates", "face_db.npy"),
        os.path.join(ROOT_DIR, "fingerprintv2", "fp_db.npy"),
        os.path.join(ROOT_DIR, "palmprint", "palm_db.npy"),
        os.path.join(ROOT_DIR, "transform", "fused_db.npy"),
        os.path.join(ROOT_DIR, "fingerprintv2", "fp_model.pth"),
        os.path.join(ROOT_DIR, "palmprint", "palm_model.pth"),
        os.path.join(ROOT_DIR, "transform", "fusion_transformer.pth")
    ]
    
    missing_assets = [path for path in required_paths if not os.path.exists(path)]
    
    if missing_assets:
        logger.error("Missing required system assets/models:")
        for path in missing_assets:
            relative_path = os.path.relpath(path, ROOT_DIR)
            logger.error(f"  - {relative_path}")
        logger.info("Please ensure all pre-trained models and database templates are placed in their respective directories.")
        return False
        
    return True


def ensure_input_directory() -> None:
    """Creates the input directory for captured/uploaded session frames if it does not exist."""
    os.makedirs(os.path.join(ROOT_DIR, "input"), exist_ok=True)


def load_grayscale_image(path: str) -> Optional[np.ndarray]:
    """
    Loads an image as grayscale. If a directory is provided, reads the first available image.
    
    Args:
        path (str): Filepath or directory containing the image.
        
    Returns:
        Optional[np.ndarray]: The loaded grayscale image, or None if reading failed.
    """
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
        logger.warning(f"Failed to load image: {path}")
    return img


def extract_face_embedding(path: str) -> Optional[torch.Tensor]:
    """
    Extracts face embedding using the preloaded FaceAnalysis module.
    
    Args:
        path (str): Path to the face image.
        
    Returns:
        Optional[torch.Tensor]: The normalized face embedding tensor on the active device.
    """
    img = cv2.imread(path)
    if img is None:
        logger.warning(f"Could not read face image from: {path}")
        return None
        
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = face_analysis_app.get(rgb_img)
    if not faces:
        logger.warning("No face detected in the image.")
        return None
        
    # Return the normalized ArcFace embedding
    embedding = faces[0].normed_embedding
    return torch.tensor(embedding, dtype=torch.float32, device=device)


def extract_fingerprint_embedding(path: str) -> Optional[torch.Tensor]:
    """
    Extracts fingerprint embedding using the PyTorch FingerprintNet.
    
    Args:
        path (str): Path to the fingerprint image.
        
    Returns:
        Optional[torch.Tensor]: The normalized fingerprint embedding tensor.
    """
    img = load_grayscale_image(path)
    if img is None:
        logger.warning("Fingerprint image could not be loaded.")
        return None
        
    resized_img = cv2.resize(img, (128, 128)) / 255.0
    tensor_input = torch.tensor(resized_img, dtype=torch.float32, device=device)
    tensor_input = tensor_input.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 128, 128)
    
    with torch.no_grad():
        embedding = fingerprint_model(tensor_input)[0]
    return embedding / torch.norm(embedding)


def extract_palmprint_embedding(path: str) -> Optional[torch.Tensor]:
    """
    Extracts palmprint embedding using the PyTorch PalmprintNet.
    
    Args:
        path (str): Path to the palmprint image.
        
    Returns:
        Optional[torch.Tensor]: The normalized palmprint embedding tensor.
    """
    img = load_grayscale_image(path)
    if img is None:
        logger.warning("Palmprint image could not be loaded.")
        return None
        
    resized_img = cv2.resize(img, (128, 128)) / 255.0
    tensor_input = torch.tensor(resized_img, dtype=torch.float32, device=device)
    tensor_input = tensor_input.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 128, 128)
    
    with torch.no_grad():
        embedding = palmprint_model(tensor_input)[0]
    return embedding / torch.norm(embedding)


def capture_from_webcam(modality: str) -> bool:
    """
    Captures an image from the default camera for a specific modality.
    
    Args:
        modality (str): The biometric modality (e.g., 'face', 'finger', 'palm').
        
    Returns:
        bool: True if capture was successful, False otherwise.
    """
    logger.info(f"Opening camera for {modality.upper()} capture...")
    logger.info("Instructions: Press SPACE to capture, ESC to cancel.")
    
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        logger.error("Could not open the webcam. Please verify connections.")
        return False
        
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    captured = False
    
    while True:
        ret, frame = cam.read()
        if not ret:
            logger.error("Failed to read frame from webcam.")
            break
            
        display_frame = frame.copy()
        
        # Add visual layout indicators to camera feed
        cv2.putText(
            display_frame, f"Capture: {modality.upper()}", (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        cv2.putText(
            display_frame, "SPACE: Capture  |  ESC: Cancel", (15, 450),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )
        
        cv2.imshow(f"Webcam capture - {modality.capitalize()}", display_frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == 32:  # SPACE
            save_path = os.path.join(ROOT_DIR, "input", f"{modality}.jpg")
            cv2.imwrite(save_path, frame)
            logger.info(f"Successfully captured and saved to: {save_path}")
            captured = True
            break
        elif key == 27:  # ESC
            logger.warning(f"Capture sequence for {modality} was cancelled.")
            break
            
    cam.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # Refresh window manager to close visual frames
    return captured


def select_image_file(modality: str) -> bool:
    """
    Launches a file selection GUI dialog for a specific modality and saves it.
    
    Args:
        modality (str): The biometric modality.
        
    Returns:
        bool: True if a file was successfully loaded, False otherwise.
    """
    logger.info(f"Opening dialog window to select {modality.upper()} image...")
    
    root = Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    
    selected_path = filedialog.askopenfilename(
        title=f"Select {modality.capitalize()} Image",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp"),
            ("All files", "*.*")
        ]
    )
    
    root.destroy()
    
    if selected_path:
        selected_path = selected_path.strip().strip("'\"")
        if os.path.exists(selected_path):
            try:
                img = cv2.imread(selected_path)
                if img is None:
                    logger.error(f"Failed to decode the selected image file: {selected_path}")
                    return False
                    
                destination = os.path.join(ROOT_DIR, "input", f"{modality}.jpg")
                cv2.imwrite(destination, img)
                logger.info(f"Loaded {modality.capitalize()} template: {selected_path}")
                return True
            except Exception as e:
                logger.error(f"Error while copying selected file: {e}")
                return False
        else:
            logger.error(f"Target path does not exist: {selected_path}")
            return False
            
    logger.warning(f"No file selected for {modality}.")
    return False


def verify_biometric_inputs() -> None:
    """
    Performs verification by processing current session files in the input folder
    and evaluating similarity metrics using deep features and transformer fusion.
    """
    print("\n" + "=" * 60)
    print("                AUTHENTICATION SYSTEM VERIFICATION")
    print("=" * 60)
    
    modalities = ["face", "finger", "palm"]
    available_files = []
    
    for mod in modalities:
        path = os.path.join(ROOT_DIR, "input", f"{mod}.jpg")
        if os.path.exists(path):
            available_files.append(mod)
            
    if len(available_files) < 3:
        logger.error("Verification failed: Requires Face, Fingerprint, and Palmprint inputs.")
        print("=" * 60)
        return
        
    try:
        embeddings = {}
        logger.info("Extracting spatial facial representations...")
        embeddings["face"] = extract_face_embedding(os.path.join(ROOT_DIR, "input", "face.jpg"))
        
        logger.info("Extracting micro-texture fingerprint descriptors...")
        embeddings["finger"] = extract_fingerprint_embedding(os.path.join(ROOT_DIR, "input", "finger.jpg"))
        
        logger.info("Extracting structural palmprint descriptors...")
        embeddings["palm"] = extract_palmprint_embedding(os.path.join(ROOT_DIR, "input", "palm.jpg"))
        
        # Verify extraction status
        failed_modalities = [k for k, v in embeddings.items() if v is None]
        if failed_modalities:
            logger.error(f"Feature extraction failed for modalities: {failed_modalities}")
            print("=" * 60)
            return
            
        # Match each modality against its respective database
        matches = {}
        for mod in modalities:
            best_identity = "Unknown"
            highest_similarity = -1.0
            
            db = face_database if mod == "face" else fingerprint_database if mod == "finger" else palmprint_database
            query_emb = embeddings[mod]
            
            for identity in db.keys():
                ref_emb = torch.tensor(db[identity], dtype=torch.float32, device=device)
                similarity = torch.cosine_similarity(query_emb.unsqueeze(0), ref_emb.unsqueeze(0)).item()
                
                if similarity > highest_similarity:
                    highest_similarity = similarity
                    best_identity = identity
                    
            matches[mod] = (best_identity, highest_similarity)
            
        print("\n--- INDIVIDUAL MODALITY RESULTS ---")
        for mod, (identity, score) in matches.items():
            name = mod.capitalize()
            print(f"  * {name:<12} Identified User: {identity:<8} (Similarity: {score:.4f})")
            
        identities = [match[0] for match in matches.values()]
        
        # Check cross-modality consensus
        if all(identity == identities[0] for identity in identities):
            matched_user = identities[0]
            print(f"\n[Consensus] All modalities align on: User {matched_user}")
            
            # Target Gating Thresholds
            face_threshold = 0.75
            finger_threshold = 0.75
            palm_threshold = 0.75
            
            sim_scores = {mod: matches[mod][1] for mod in modalities}
            
            # Gating validation check
            gating_passed = True
            for mod in modalities:
                thresh = face_threshold if mod == "face" else finger_threshold if mod == "finger" else palm_threshold
                if sim_scores[mod] < thresh:
                    logger.warning(f"User {matched_user} failed gating threshold for {mod} ({sim_scores[mod]:.4f} < {thresh})")
                    gating_passed = False
                    
            if not gating_passed:
                print("\n>>> STATUS: ACCESS DENIED (Failed individual modality thresholds) <<<")
                print("=" * 60)
                return
                
            # Perform Transformer Feature Fusion
            logger.info("Applying Transformer Feature Fusion across modalities...")
            with torch.no_grad():
                fused_query = fusion_model(
                    embeddings["face"].unsqueeze(0),
                    embeddings["finger"].unsqueeze(0),
                    embeddings["palm"].unsqueeze(0)
                )
            
            fused_ref = fused_database[matched_user].unsqueeze(0)
            fusion_score = torch.cosine_similarity(fused_query, fused_ref).item()
            
            fusion_threshold = 0.91
            print(f"\nFusion Classifier: Transformer Attention Model")
            print(f"Combined Score    : {fusion_score:.4f}")
            
            print("-" * 60)
            if fusion_score >= fusion_threshold:
                print(f"STATUS: ACCESS GRANTED for User {matched_user}")
                print(f"Confidence Level  : {fusion_score:.2%}")
                sec_level = "HIGH" if fusion_score > 0.94 else "MEDIUM" if fusion_score > 0.91 else "STANDARD"
                print(f"Security Index    : {sec_level}")
            else:
                print("STATUS: ACCESS DENIED")
                print(f"Details           : Score {fusion_score:.4f} below fusion limit ({fusion_threshold})")
        else:
            print("\n>>> STATUS: ACCESS DENIED (Modalities Disagree) <<<")
            print("Mismatch Details:")
            for mod in modalities:
                identity, score = matches[mod]
                print(f"  - {mod.capitalize():<10} User {identity:<5} (Similarity: {score:.4f})")
            logger.warning("Potential presentation attack or high-noise mismatched biometrics detected.")
            
    except Exception as e:
        logger.error(f"An unexpected error occurred during verification: {e}")
        import traceback
        traceback.print_exc()
        
    print("=" * 60)


def purge_input_cache() -> None:
    """Deletes temporary files in the input folder to preserve security and session hygiene."""
    input_dir = os.path.join(ROOT_DIR, "input")
    if os.path.exists(input_dir):
        for file in os.listdir(input_dir):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                try:
                    os.remove(os.path.join(input_dir, file))
                except OSError as e:
                    logger.warning(f"Could not purge temporary file {file}: {e}")


def main() -> None:
    """Main terminal interface workflow."""
    global device, face_analysis_app, fingerprint_model, palmprint_model, fusion_model
    global face_database, fingerprint_database, palmprint_database, fused_database
    
    # Pre-flight asset check
    if not check_system_assets():
        sys.exit(1)
        
    logger.info("Initializing PyTorch device configurations...")
    # Use MPS on Apple devices, CUDA on NVidia devices, otherwise CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    logger.info(f"Active deep learning execution unit: {device.type.upper()}")
    
    # Load databases
    try:
        logger.info("Loading reference databases into memory...")
        face_database = np.load(os.path.join(ROOT_DIR, "templates", "face_db.npy"), allow_pickle=True).item()
        fingerprint_database = np.load(os.path.join(ROOT_DIR, "fingerprintv2", "fp_db.npy"), allow_pickle=True).item()
        palmprint_database = np.load(os.path.join(ROOT_DIR, "palmprint", "palm_db.npy"), allow_pickle=True).item()
        
        fused_db_raw = np.load(os.path.join(ROOT_DIR, "transform", "fused_db.npy"), allow_pickle=True).item()
        fused_database = {
            user: torch.tensor(feat, dtype=torch.float32, device=device)
            for user, feat in fused_db_raw.items()
        }
        
    except Exception as e:
        logger.critical(f"Database templates failed to load: {e}")
        sys.exit(1)
        
    # Load models
    try:
        logger.info("Initializing FaceAnalysis (InsightFace buffalo_l)...")
        # Load InsightFace on cpu or gpu accordingly
        ctx_id = 0 if device.type in ["cuda", "mps"] else -1
        from insightface.app import FaceAnalysis
        face_analysis_app = FaceAnalysis(name="buffalo_l")
        face_analysis_app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        
        logger.info("Loading PyTorch fingerprint network model weights...")
        fingerprint_model = FingerprintNet().to(device)
        fingerprint_model.load_state_dict(
            torch.load(os.path.join(ROOT_DIR, "fingerprintv2", "fp_model.pth"), map_location=device)
        )
        fingerprint_model.eval()
        
        logger.info("Loading PyTorch palmprint network model weights...")
        palmprint_model = PalmprintNet().to(device)
        palmprint_model.load_state_dict(
            torch.load(os.path.join(ROOT_DIR, "palmprint", "palm_model.pth"), map_location=device)
        )
        palmprint_model.eval()
        
        logger.info("Loading PyTorch feature fusion transformer network weights...")
        fusion_model = TransformerFeatureFusion().to(device)
        fusion_model.load_state_dict(
            torch.load(os.path.join(ROOT_DIR, "transform", "fusion_transformer.pth"), map_location=device)
        )
        fusion_model.eval()
        
        logger.info("All models loaded successfully!")
    except Exception as e:
        logger.critical(f"Neural models initialization failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
        
    ensure_input_directory()
    
    while True:
        print("\n" + "=" * 60)
        print("          HYBRID MULTI-MODAL BIOMETRIC SYSTEM")
        print("=" * 60)
        print("  1. 📷 Real-Time Camera Acquisition Sequence")
        print("  2. 📁 Upload Biometric Image Files")
        print("  3. 🚪 Exit System")
        print("=" * 60)
        
        try:
            choice = input("\nSelect operation [1-3]: ").strip()
            
            if choice == "1":
                purge_input_cache()
                print("\n>>> Beginning camera capture loop...")
                
                if not capture_from_webcam("face"):
                    continue
                if not capture_from_webcam("finger"):
                    continue
                if not capture_from_webcam("palm"):
                    continue
                    
                verify_biometric_inputs()
                
            elif choice == "2":
                purge_input_cache()
                print("\n>>> Launching image selector sequence...")
                
                if not select_image_file("face"):
                    continue
                if not select_image_file("finger"):
                    continue
                if not select_image_file("palm"):
                    continue
                    
                verify_biometric_inputs()
                
            elif choice == "3":
                purge_input_cache()
                print("\nShutting down biometric scanner. System offline.")
                break
            else:
                print("Invalid input. Please enter a number from 1 to 3.")
                
        except KeyboardInterrupt:
            purge_input_cache()
            print("\n\nSystem interrupted. Exiting.")
            break
        except Exception as e:
            logger.error(f"Error in menu loop: {e}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("      SECURE HYBRID MULTI-MODAL BIOMETRIC AUTHENTICATION")
    print("=" * 60)
    print("  Engine Pipeline:")
    print("    • Facematch: ArcFace / ResNet Architecture")
    print("    • Fingerprint: Customized Deep Siamese Network")
    print("    • Palmprint: Deep CNN feature-extractor")
    print("    • Fusion: Self-Attention Transformer Classifier")
    print("=" * 60)
    
    main()