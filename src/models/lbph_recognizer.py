"""
LBPH (Local Binary Patterns Histograms) face recognizer.
Fast and efficient for Termux/mobile deployment.
"""

import cv2
import numpy as np
import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LBPHRecognizer:
    """LBPH face recognition model."""
    
    def __init__(self, config: dict):
        """
        Initialize LBPH recognizer.
        
        Args:
            config: Model configuration
        """
        self.config = config
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.labels = {}
        self.label_to_name = {}
        self.trained = False
        
        logger.info("Initialized LBPH recognizer")
    
    def train(
        self,
        faces: List[np.ndarray],
        labels: List[int],
        label_names: Dict[int, str]
    ):
        """
        Train the recognizer.
        
        Args:
            faces: List of face images (grayscale)
            labels: List of corresponding label IDs
            label_names: Mapping of label ID to person name
        """
        if len(faces) == 0:
            raise ValueError("No faces provided for training")
        
        if len(faces) != len(labels):
            raise ValueError("Number of faces and labels must match")
        
        logger.info(f"Training LBPH recognizer on {len(faces)} faces")
        
        # Convert to numpy arrays
        faces_array = np.array(faces)
        labels_array = np.array(labels)
        
        # Train the recognizer
        self.recognizer.train(faces_array, labels_array)
        
        # Store label mappings
        self.label_to_name = label_names
        self.labels = {name: label_id for label_id, name in label_names.items()}
        self.trained = True
        
        logger.info(f"Training complete. Learned {len(label_names)} people")
    
    def predict(
        self,
        face: np.ndarray,
        threshold: Optional[float] = None
    ) -> Tuple[str, float]:
        """
        Predict identity of a face.
        
        Args:
            face: Face image (grayscale)
            threshold: Distance threshold (lower = stricter)
            
        Returns:
            Tuple of (name, confidence)
            confidence is 0-1 where 1 is most confident
        """
        if not self.trained:
            raise RuntimeError("Model not trained yet")
        
        if threshold is None:
            threshold = self.config.get('recognition', {}).get('distance_threshold', 70)
        
        # Predict
        label_id, distance = self.recognizer.predict(face)
        
        # Convert distance to confidence (lower distance = higher confidence)
        # LBPH distances typically range from 0-100+
        # We'll normalize and invert
        confidence = max(0, 1 - (distance / 100.0))
        
        # Check if distance is below threshold
        if distance > threshold:
            return "Unknown", confidence
        
        # Get name from label
        name = self.label_to_name.get(label_id, "Unknown")
        
        return name, confidence
    
    def predict_batch(
        self,
        faces: List[np.ndarray],
        threshold: Optional[float] = None
    ) -> List[Tuple[str, float]]:
        """
        Predict identities for multiple faces.
        
        Args:
            faces: List of face images
            threshold: Distance threshold
            
        Returns:
            List of (name, confidence) tuples
        """
        results = []
        for face in faces:
            result = self.predict(face, threshold)
            results.append(result)
        return results
    
    def save(self, model_path: str, labels_path: str):
        """
        Save model and labels to disk.
        
        Args:
            model_path: Path to save model (.yml)
            labels_path: Path to save labels (.pkl)
        """
        if not self.trained:
            raise RuntimeError("Cannot save untrained model")
        
        # Save recognizer model
        self.recognizer.write(model_path)
        logger.info(f"Saved model to {model_path}")
        
        # Save label mappings
        with open(labels_path, 'wb') as f:
            pickle.dump({
                'labels': self.labels,
                'label_to_name': self.label_to_name
            }, f)
        logger.info(f"Saved labels to {labels_path}")
    
    def load(self, model_path: str, labels_path: str):
        """
        Load model and labels from disk.
        
        Args:
            model_path: Path to model file (.yml)
            labels_path: Path to labels file (.pkl)
        """
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        if not Path(labels_path).exists():
            raise FileNotFoundError(f"Labels file not found: {labels_path}")
        
        # Load recognizer model
        self.recognizer.read(model_path)
        logger.info(f"Loaded model from {model_path}")
        
        # Load label mappings
        with open(labels_path, 'rb') as f:
            label_data = pickle.load(f)
            self.labels = label_data['labels']
            self.label_to_name = label_data['label_to_name']
        
        self.trained = True
        logger.info(f"Loaded labels for {len(self.labels)} people")
    
    def update(
        self,
        faces: List[np.ndarray],
        labels: List[int]
    ):
        """
        Update existing model with new faces (incremental learning).
        
        Args:
            faces: New face images
            labels: Corresponding labels
        """
        if not self.trained:
            raise RuntimeError("Cannot update untrained model")
        
        logger.info(f"Updating model with {len(faces)} new faces")
        
        faces_array = np.array(faces)
        labels_array = np.array(labels)
        
        self.recognizer.update(faces_array, labels_array)
        
        logger.info("Model update complete")
    
    def get_people(self) -> List[str]:
        """
        Get list of people the model knows.
        
        Returns:
            List of person names
        """
        return list(self.labels.keys())
    
    def get_label_id(self, name: str) -> Optional[int]:
        """
        Get label ID for a person name.
        
        Args:
            name: Person name
            
        Returns:
            Label ID or None if not found
        """
        return self.labels.get(name)