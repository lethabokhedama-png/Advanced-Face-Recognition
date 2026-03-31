"""
Video capture utilities for multiple input sources.
Supports webcam, IP camera, RTSP streams, video files, and image folders.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Generator
from src.utils.logger import get_logger

logger = get_logger(__name__)


class VideoCapture:
    """Unified video capture interface for multiple sources."""
    
    def __init__(
        self,
        source_type: str = "webcam",
        source: str = "0",
        resolution: Optional[Tuple[int, int]] = None
    ):
        """
        Initialize video capture.
        
        Args:
            source_type: Type of source (webcam, ip_camera, rtsp, video, image, folder)
            source: Source identifier (camera index, URL, or file path)
            resolution: Target resolution (width, height)
        """
        self.source_type = source_type
        self.source = source
        self.resolution = resolution
        self.cap = None
        self.frame_count = 0
        
        self._initialize_capture()
    
    def _initialize_capture(self):
        """Initialize video capture based on source type."""
        if self.source_type == "webcam":
            camera_index = int(self.source)
            self.cap = cv2.VideoCapture(camera_index)
            logger.info(f"Initialized webcam capture (index: {camera_index})")
            
        elif self.source_type in ["ip_camera", "rtsp"]:
            self.cap = cv2.VideoCapture(self.source)
            logger.info(f"Initialized stream capture: {self.source}")
            
        elif self.source_type == "video":
            if not Path(self.source).exists():
                raise FileNotFoundError(f"Video file not found: {self.source}")
            self.cap = cv2.VideoCapture(self.source)
            logger.info(f"Initialized video file capture: {self.source}")
            
        elif self.source_type in ["image", "folder"]:
            # Will handle image loading separately
            logger.info(f"Initialized image source: {self.source}")
            
        else:
            raise ValueError(f"Unknown source type: {self.source_type}")
        
        # Set resolution if specified
        if self.resolution and self.cap is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from the source.
        
        Returns:
            Tuple of (success, frame)
        """
        if self.source_type in ["image", "folder"]:
            return self._read_image()
        
        if self.cap is None or not self.cap.isOpened():
            logger.error("Capture device not opened")
            return False, None
        
        ret, frame = self.cap.read()
        
        if ret:
            self.frame_count += 1
            # Resize if needed
            if self.resolution and frame is not None:
                frame = cv2.resize(frame, self.resolution)
        
        return ret, frame
    
    def _read_image(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read image from file or folder."""
        source_path = Path(self.source)
        
        if source_path.is_file():
            frame = cv2.imread(str(source_path))
            if frame is not None:
                if self.resolution:
                    frame = cv2.resize(frame, self.resolution)
                return True, frame
            return False, None
        
        # For folder, return None (caller should handle iteration)
        return False, None
    
    def get_images_from_folder(self) -> Generator[Tuple[str, np.ndarray], None, None]:
        """
        Get images from folder.
        
        Yields:
            Tuple of (filename, image)
        """
        if self.source_type != "folder":
            raise ValueError("Source type must be 'folder'")
        
        folder_path = Path(self.source)
        if not folder_path.exists():
            raise FileNotFoundError(f"Folder not found: {self.source}")
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        
        for img_path in sorted(folder_path.iterdir()):
            if img_path.suffix.lower() in image_extensions:
                frame = cv2.imread(str(img_path))
                if frame is not None:
                    if self.resolution:
                        frame = cv2.resize(frame, self.resolution)
                    yield img_path.name, frame
    
    def is_opened(self) -> bool:
        """Check if capture is opened."""
        if self.source_type in ["image", "folder"]:
            return Path(self.source).exists()
        return self.cap is not None and self.cap.isOpened()
    
    def get_fps(self) -> float:
        """Get FPS of video source."""
        if self.cap is not None and self.source_type == "video":
            return self.cap.get(cv2.CAP_PROP_FPS)
        return 30.0  # Default for live sources
    
    def get_frame_count(self) -> int:
        """Get total frame count (for video files)."""
        if self.cap is not None and self.source_type == "video":
            return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return self.frame_count
    
    def release(self):
        """Release video capture resources."""
        if self.cap is not None:
            self.cap.release()
            logger.info("Released video capture")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()


def create_capture(config: dict) -> VideoCapture:
    """
    Create video capture from configuration.
    
    Args:
        config: Configuration dict with input settings
        
    Returns:
        VideoCapture instance
    """
    source_type = config.get('source', 'webcam')
    resolution = tuple(config.get('resolution', [640, 480]))
    
    # Determine source based on type
    if source_type == 'webcam':
        source = str(config.get('webcam_index', 0))
    elif source_type == 'ip_camera':
        source = config.get('ip_camera_url', '')
    elif source_type == 'rtsp':
        source = config.get('rtsp_url', '')
    elif source_type == 'video':
        source = config.get('video_path', '')
    elif source_type in ['image', 'folder']:
        source = config.get('image_path', '')
    else:
        logger.warning(f"Unknown source type: {source_type}, defaulting to webcam")
        source_type = 'webcam'
        source = '0'
    
    return VideoCapture(source_type, source, resolution)