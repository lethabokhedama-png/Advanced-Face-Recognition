"""
Face detection module supporting multiple detection methods.
Implements Haar Cascades, MTCNN, and DNN-based detection.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FaceDetector:
    """Base class for face detection."""
    
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in frame.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            List of bounding boxes (x, y, w, h)
        """
        raise NotImplementedError


class HaarCascadeDetector(FaceDetector):
    """Haar Cascade face detector."""
    
    def __init__(self, config: dict):
        """
        Initialize Haar Cascade detector.
        
        Args:
            config: Detection configuration
        """
        self.config = config
        cascade_path = config.get('cascades', {}).get(
            'face',
            'cascades/haarcascade_frontalface_default.xml'
        )
        
        if not Path(cascade_path).exists():
            raise FileNotFoundError(f"Cascade file not found: {cascade_path}")
        
        self.cascade = cv2.CascadeClassifier(cascade_path)
        self.scale_factor = config.get('scale_factor', 1.1)
        self.min_neighbors = config.get('min_neighbors', 5)
        self.min_size = config.get('min_face_size', 40)
        
        logger.info(f"Initialized Haar Cascade detector: {cascade_path}")
    
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using Haar Cascades."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_size, self.min_size)
        )
        
        return [tuple(face) for face in faces]


class MTCNNDetector(FaceDetector):
    """MTCNN face detector (requires mtcnn package)."""
    
    def __init__(self, config: dict):
        """
        Initialize MTCNN detector.
        
        Args:
            config: Detection configuration
        """
        try:
            from mtcnn import MTCNN
            self.detector = MTCNN()
            self.min_confidence = config.get('confidence_threshold', 0.9)
            logger.info("Initialized MTCNN detector")
        except ImportError:
            logger.error("MTCNN not installed. Install with: pip install mtcnn")
            raise
    
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using MTCNN."""
        # MTCNN expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        detections = self.detector.detect_faces(rgb)
        
        faces = []
        for detection in detections:
            if detection['confidence'] >= self.min_confidence:
                x, y, w, h = detection['box']
                # Ensure positive values
                x, y = max(0, x), max(0, y)
                faces.append((x, y, w, h))
        
        return faces


class DNNDetector(FaceDetector):
    """DNN-based face detector using OpenCV."""
    
    def __init__(self, config: dict):
        """
        Initialize DNN detector.
        
        Args:
            config: Detection configuration
        """
        # You would need to download the model files
        model_path = "data/models/opencv_face_detector.caffemodel"
        config_path = "data/models/opencv_face_detector.prototxt"
        
        if Path(model_path).exists() and Path(config_path).exists():
            self.net = cv2.dnn.readNetFromCaffe(config_path, model_path)
            self.confidence_threshold = config.get('confidence_threshold', 0.5)
            logger.info("Initialized DNN detector")
        else:
            logger.warning("DNN model files not found, falling back to Haar")
            raise FileNotFoundError("DNN model files not found")
    
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using DNN."""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
        
        self.net.setInput(blob)
        detections = self.net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                
                # Convert to (x, y, w, h) format
                x, y = x1, y1
                width, height = x2 - x1, y2 - y1
                
                faces.append((x, y, width, height))
        
        return faces


def create_detector(config: dict) -> FaceDetector:
    """
    Create face detector based on configuration.
    
    Args:
        config: Configuration dict
        
    Returns:
        FaceDetector instance
    """
    detector_type = config.get('model', {}).get('detector', 'haar').lower()
    
    try:
        if detector_type == 'mtcnn':
            return MTCNNDetector(config.get('detection', {}))
        elif detector_type == 'dnn':
            return DNNDetector(config.get('detection', {}))
        else:  # default to haar
            return HaarCascadeDetector(config)
    except (ImportError, FileNotFoundError) as e:
        logger.warning(f"Failed to create {detector_type} detector: {e}")
        logger.info("Falling back to Haar Cascade detector")
        return HaarCascadeDetector(config)