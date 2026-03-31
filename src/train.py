#!/usr/bin/env python3
"""
Face Recognition Training Script
Trains face recognition model on images in data/raw/train/
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
from typing import List, Tuple, Dict
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config_loader import load_config
from src.utils.logger import setup_logger
from src.detection.face_detector import create_detector
from src.models.lbph_recognizer import LBPHRecognizer

logger = setup_logger("train", level="INFO")


def load_training_data(
    train_dir: Path,
    detector,
    augment: bool = False,
    target_size: Tuple[int, int] = (160, 160)
) -> Tuple[List[np.ndarray], List[int], Dict[int, str]]:
    """
    Load training data from directory structure.
    
    Args:
        train_dir: Path to training directory
        detector: Face detector instance
        augment: Whether to apply data augmentation
        target_size: Target face size (width, height)
        
    Returns:
        Tuple of (faces, labels, label_to_name)
    """
    faces = []
    labels = []
    label_to_name = {}
    current_label = 0
    
    logger.info(f"Loading training data from {train_dir}")
    
    # Iterate through person directories
    for person_dir in sorted(train_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        
        person_name = person_dir.name
        logger.info(f"Processing person: {person_name}")
        
        # Assign label ID
        label_to_name[current_label] = person_name
        
        # Count images
        image_files = list(person_dir.glob("*.jpg")) + \
                     list(person_dir.glob("*.jpeg")) + \
                     list(person_dir.glob("*.png"))
        
        logger.info(f"  Found {len(image_files)} images")
        
        face_count = 0
        
        for img_path in image_files:
            # Load image
            img = cv2.imread(str(img_path))
            img = cv2.resize(img, (640, 480))
            if img is None:
                logger.warning(f"  Failed to load: {img_path.name}")
                continue
            
            # Detect faces
            detected_faces = detector.detect(img)
            
            if len(detected_faces) == 0:
                logger.warning(f"  No face detected in: {img_path.name}")
                continue
            
            # Use the largest face
            largest_face = max(detected_faces, key=lambda f: f[2] * f[3])
            x, y, w, h = largest_face
            
            # Extract face ROI
            face_roi = img[y:y+h, x:x+w]
            
            # Convert to grayscale and resize
            gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            resized_face = cv2.resize(gray_face, target_size)
            
            # Add to training set
            faces.append(resized_face)
            labels.append(current_label)
            face_count += 1
            
            # Simple augmentation (horizontal flip)
            if augment:
                flipped = cv2.flip(resized_face, 1)
                faces.append(flipped)
                labels.append(current_label)
                face_count += 1
        
        logger.info(f"  Extracted {face_count} face samples")
        current_label += 1
    
    logger.info(f"Total: {len(faces)} faces from {len(label_to_name)} people")
    
    return faces, labels, label_to_name


def main():
    parser = argparse.ArgumentParser(description="Train face recognition model")
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--train-dir',
        type=str,
        help='Training data directory (overrides config)'
    )
    parser.add_argument(
        '--augment',
        action='store_true',
        help='Enable data augmentation'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/models',
        help='Output directory for trained model'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    logger.info("Loading configuration...")
    config = load_config(args.config)
    
    # Determine training directory
    if args.train_dir:
        train_dir = Path(args.train_dir)
    else:
        train_dir = Path(config.get('training.train_data_dir', 'data/raw/train'))
    
    if not train_dir.exists():
        logger.error(f"Training directory not found: {train_dir}")
        logger.info("Please create the directory and add training images:")
        logger.info(f"  mkdir -p {train_dir}/person_name")
        logger.info(f"  # Add images to {train_dir}/person_name/")
        sys.exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create face detector
    logger.info("Initializing face detector...")
    detector = create_detector(config.config)
    
    # Load training data
    logger.info("Loading and processing training data...")
    faces, labels, label_to_name = load_training_data(
        train_dir,
        detector,
        augment=args.augment or config.get('training.augmentation.enabled', False)
    )
    
    if len(faces) == 0:
        logger.error("No training data found!")
        logger.info(f"Add images to subdirectories in: {train_dir}")
        logger.info("Example structure:")
        logger.info(f"  {train_dir}/")
        logger.info("    person1/")
        logger.info("      image1.jpg")
        logger.info("      image2.jpg")
        logger.info("    person2/")
        logger.info("      image1.jpg")
        sys.exit(1)
    
    # Create and train recognizer
    logger.info("Training face recognizer...")
    recognizer = LBPHRecognizer(config.config)
    recognizer.train(faces, labels, label_to_name)
    
    # Save model
    model_path = output_dir / "face_recognizer.yml"
    labels_path = output_dir / "labels.pkl"
    
    logger.info("Saving model...")
    recognizer.save(str(model_path), str(labels_path))
    
    logger.info("=" * 60)
    logger.info("Training Complete!")
    logger.info("=" * 60)
    logger.info(f"Model saved to: {model_path}")
    logger.info(f"Labels saved to: {labels_path}")
    logger.info(f"Trained on {len(faces)} face samples")
    logger.info(f"Recognized people: {', '.join(label_to_name.values())}")
    logger.info("")
    logger.info("Next step: Run recognition")
    logger.info("  python src/recognize.py")


if __name__ == "__main__":
    main()