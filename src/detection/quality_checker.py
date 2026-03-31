"""
Face quality assessment module.
Checks blur, brightness, pose, and overall face quality.
"""

import cv2
import numpy as np
from typing import Tuple, Dict
from src.utils.logger import get_logger

logger = get_logger(__name__)


class QualityChecker:
    """Face quality assessment."""
    
    def __init__(self, config: dict):
        """
        Initialize quality checker.
        
        Args:
            config: Quality check configuration
        """
        self.enabled = config.get('enabled', True)
        self.min_quality_score = config.get('min_quality_score', 0.5)
        self.check_blur = config.get('check_blur', True)
        self.check_brightness = config.get('check_brightness', True)
        self.check_pose = config.get('check_pose', False)
        
        self.blur_threshold = config.get('blur_threshold', 100)
        self.brightness_range = config.get('brightness_range', [40, 220])
        
        logger.info("Initialized quality checker")
    
    def check_quality(
        self,
        face_roi: np.ndarray
    ) -> Tuple[bool, float, Dict[str, float]]:
        """
        Check face quality.
        
        Args:
            face_roi: Face region of interest
            
        Returns:
            Tuple of (is_good_quality, quality_score, metrics_dict)
        """
        if not self.enabled:
            return True, 1.0, {}
        
        metrics = {}
        scores = []
        
        # Check blur
        if self.check_blur:
            blur_score = self._check_blur(face_roi)
            metrics['blur'] = blur_score
            scores.append(blur_score)
        
        # Check brightness
        if self.check_brightness:
            brightness_score = self._check_brightness(face_roi)
            metrics['brightness'] = brightness_score
            scores.append(brightness_score)
        
        # Overall quality score
        quality_score = sum(scores) / len(scores) if scores else 1.0
        is_good = quality_score >= self.min_quality_score
        
        return is_good, quality_score, metrics
    
    def _check_blur(self, face_roi: np.ndarray) -> float:
        """
        Check if face is blurry using Laplacian variance.
        
        Args:
            face_roi: Face region
            
        Returns:
            Blur quality score (0-1, higher is better)
        """
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Normalize to 0-1 score
        score = min(laplacian_var / self.blur_threshold, 1.0)
        
        return score
    
    def _check_brightness(self, face_roi: np.ndarray) -> float:
        """
        Check if face has good brightness.
        
        Args:
            face_roi: Face region
            
        Returns:
            Brightness quality score (0-1, higher is better)
        """
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        
        min_bright, max_bright = self.brightness_range
        
        # Check if within acceptable range
        if min_bright <= mean_brightness <= max_bright:
            # Calculate how centered it is in the range
            optimal = (min_bright + max_bright) / 2
            deviation = abs(mean_brightness - optimal)
            max_deviation = (max_bright - min_bright) / 2
            score = 1.0 - (deviation / max_deviation)
        else:
            # Outside acceptable range
            if mean_brightness < min_bright:
                score = mean_brightness / min_bright
            else:
                score = max_bright / mean_brightness
        
        return max(0.0, min(1.0, score))
    
    def _check_pose(self, face_roi: np.ndarray) -> float:
        """
        Estimate face pose quality (simplified).
        
        Args:
            face_roi: Face region
            
        Returns:
            Pose quality score (0-1, higher is better)
        """
        # Simplified pose check using face symmetry
        # A proper implementation would use facial landmarks
        
        h, w = face_roi.shape[:2]
        left_half = face_roi[:, :w//2]
        right_half = cv2.flip(face_roi[:, w//2:], 1)
        
        # Resize to same size if needed
        if left_half.shape != right_half.shape:
            min_w = min(left_half.shape[1], right_half.shape[1])
            left_half = left_half[:, :min_w]
            right_half = right_half[:, :min_w]
        
        # Calculate similarity
        diff = cv2.absdiff(left_half, right_half)
        symmetry_score = 1.0 - (np.mean(diff) / 255.0)
        
        return symmetry_score


def check_face_size(bbox: Tuple[int, int, int, int], min_size: int = 40) -> bool:
    """
    Check if face is large enough.
    
    Args:
        bbox: Bounding box (x, y, w, h)
        min_size: Minimum face size in pixels
        
    Returns:
        True if face is large enough
    """
    _, _, w, h = bbox
    return w >= min_size and h >= min_size