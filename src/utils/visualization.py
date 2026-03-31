"""
Visualization utilities for face recognition system.
Handles drawing bounding boxes, labels, confidence scores, and FPS display.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class DetectionResult:
    """Face detection result."""
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    label: str
    confidence: float
    landmarks: Optional[List[Tuple[int, int]]] = None


class Visualizer:
    """Visualization manager for face recognition."""
    
    def __init__(self, config: dict):
        """
        Initialize visualizer.
        
        Args:
            config: Output configuration dict
        """
        self.config = config
        self.show_boxes = config.get('show_boxes', True)
        self.show_confidence = config.get('show_confidence', True)
        self.show_landmarks = config.get('show_landmarks', False)
        self.show_fps = config.get('show_fps', True)
        
        # Colors (BGR format)
        colors = config.get('box_colors', {})
        self.color_recognized = tuple(colors.get('recognized', [0, 255, 0]))
        self.color_unrecognized = tuple(colors.get('unrecognized', [0, 0, 255]))
        self.color_low_confidence = tuple(colors.get('low_confidence', [0, 165, 255]))
        
        self.box_thickness = config.get('box_thickness', 2)
        self.font_scale = config.get('font_scale', 0.7)
        self.font_thickness = config.get('font_thickness', 2)
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        
        # FPS calculation
        self.fps_history = []
        self.max_fps_samples = 30
    
    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[DetectionResult],
        fps: Optional[float] = None
    ) -> np.ndarray:
        """
        Draw all detections on frame.
        
        Args:
            frame: Input frame
            detections: List of detection results
            fps: Current FPS
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Draw each detection
        for detection in detections:
            annotated = self.draw_detection(annotated, detection)
        
        # Draw FPS
        if self.show_fps and fps is not None:
            annotated = self.draw_fps(annotated, fps)
        
        return annotated
    
    def draw_detection(
        self,
        frame: np.ndarray,
        detection: DetectionResult
    ) -> np.ndarray:
        """
        Draw single detection on frame.
        
        Args:
            frame: Input frame
            detection: Detection result
            
        Returns:
            Annotated frame
        """
        x, y, w, h = detection.bbox
        
        # Determine color based on recognition status
        if detection.label == "Unknown":
            color = self.color_unrecognized
        elif detection.confidence < 0.5:
            color = self.color_low_confidence
        else:
            color = self.color_recognized
        
        # Draw bounding box
        if self.show_boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, self.box_thickness)
        
        # Draw confidence bar
        if self.show_confidence:
            bar_width = int(w * detection.confidence)
            cv2.rectangle(
                frame,
                (x, y - 15),
                (x + bar_width, y - 5),
                color,
                -1
            )
        
        # Draw label
        label_text = detection.label
        if self.show_confidence:
            label_text += f" ({detection.confidence * 100:.1f}%)"
        
        # Calculate text size for background
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text,
            self.font,
            self.font_scale,
            self.font_thickness
        )
        
        # Draw text background
        cv2.rectangle(
            frame,
            (x, y - 25 - text_h),
            (x + text_w, y - 25),
            color,
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            label_text,
            (x, y - 25),
            self.font,
            self.font_scale,
            (255, 255, 255),
            self.font_thickness,
            cv2.LINE_AA
        )
        
        # Draw landmarks
        if self.show_landmarks and detection.landmarks:
            for lx, ly in detection.landmarks:
                cv2.circle(frame, (lx, ly), 2, (255, 255, 0), -1)
        
        return frame
    
    def draw_fps(self, frame: np.ndarray, fps: float) -> np.ndarray:
        """
        Draw FPS counter on frame.
        
        Args:
            frame: Input frame
            fps: Current FPS
            
        Returns:
            Annotated frame
        """
        # Update FPS history
        self.fps_history.append(fps)
        if len(self.fps_history) > self.max_fps_samples:
            self.fps_history.pop(0)
        
        # Calculate average FPS
        avg_fps = sum(self.fps_history) / len(self.fps_history)
        
        # Draw FPS text
        fps_text = f"FPS: {avg_fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            (10, 30),
            self.font,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        
        return frame
    
    def draw_info_panel(
        self,
        frame: np.ndarray,
        info: Dict[str, str]
    ) -> np.ndarray:
        """
        Draw information panel on frame.
        
        Args:
            frame: Input frame
            info: Dictionary of info to display
            
        Returns:
            Annotated frame
        """
        y_offset = 60
        for key, value in info.items():
            text = f"{key}: {value}"
            cv2.putText(
                frame,
                text,
                (10, y_offset),
                self.font,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )
            y_offset += 25
        
        return frame


def draw_text_with_background(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font_scale: float = 0.7,
    color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0)
) -> np.ndarray:
    """
    Draw text with background rectangle.
    
    Args:
        frame: Input frame
        text: Text to draw
        position: (x, y) position
        font_scale: Font scale
        color: Text color (BGR)
        bg_color: Background color (BGR)
        
    Returns:
        Annotated frame
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    
    # Get text size
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Draw background
    x, y = position
    cv2.rectangle(
        frame,
        (x, y - text_h - 5),
        (x + text_w, y + 5),
        bg_color,
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )
    
    return frame