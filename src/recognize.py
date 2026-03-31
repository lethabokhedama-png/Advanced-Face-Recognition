#!/usr/bin/env python3
"""
Face Recognition Script
Performs real-time face recognition using trained model
"""

import cv2
import numpy as np
import argparse
import time
from pathlib import Path
from datetime import datetime
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config_loader import load_config
from src.utils.logger import setup_logger, PerformanceLogger
from src.utils.video_capture import create_capture
from src.utils.visualization import Visualizer, DetectionResult
from src.detection.face_detector import create_detector
from src.detection.quality_checker import QualityChecker, check_face_size
from src.models.lbph_recognizer import LBPHRecognizer

logger = setup_logger("recognize", level="INFO")


class FaceRecognitionSystem:
    """Main face recognition system."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the system."""
        logger.info("Initializing Face Recognition System...")
        
        # Load configuration
        self.config = load_config(config_path)
        
        # Initialize components
        self.detector = create_detector(self.config.config)
        self.quality_checker = QualityChecker(
            self.config.get('detection.quality_check', {})
        )
        self.visualizer = Visualizer(self.config.output)
        
        # Load trained model
        self.recognizer = self._load_model()
        
        # Performance tracking
        self.perf_logger = PerformanceLogger(logger)
        
        # Results saving
        self.save_results = self.config.get('output.save_results', False)
        if self.save_results:
            self._setup_results_dir()
        
        logger.info("System initialized successfully!")
    
    def _load_model(self) -> LBPHRecognizer:
        """Load trained model."""
        model_path = self.config.get('model.model_path', 'data/models/face_recognizer.yml')
        labels_path = self.config.get('model.labels_path', 'data/models/labels.pkl')
        
        if not Path(model_path).exists():
            logger.error(f"Model file not found: {model_path}")
            logger.info("Please train the model first:")
            logger.info("  python src/train.py")
            sys.exit(1)
        
        recognizer = LBPHRecognizer(self.config.config)
        recognizer.load(model_path, labels_path)
        
        logger.info(f"Loaded model for people: {', '.join(recognizer.get_people())}")
        
        return recognizer
    
    def _setup_results_dir(self):
        """Set up results directory structure."""
        output_dir = Path(self.config.get('output.output_dir', 'results'))
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        self.session_dir = output_dir / f"session_{timestamp}"
        self.recognized_dir = self.session_dir / "recognized"
        self.unrecognized_dir = self.session_dir / "unrecognized"
        
        self.recognized_dir.mkdir(parents=True, exist_ok=True)
        self.unrecognized_dir.mkdir(parents=True, exist_ok=True)
        
        self.recognized_count = 0
        self.unrecognized_count = 0
        self.max_save = self.config.get('output.max_save_per_person', 50)
        
        logger.info(f"Results will be saved to: {self.session_dir}")
    
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process single frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Tuple of (annotated_frame, detections_list)
        """
        # Detect faces
        faces = self.detector.detect(frame)
        
        detections = []
        
        for face_bbox in faces:
            x, y, w, h = face_bbox
            
            # Check face size
            if not check_face_size(face_bbox):
                continue
            
            # Extract face ROI
            face_roi = frame[y:y+h, x:x+w]
            
            # Check quality
            is_good, quality_score, _ = self.quality_checker.check_quality(face_roi)
            
            if not is_good:
                logger.debug(f"Low quality face (score: {quality_score:.2f})")
                continue
            
            # Prepare face for recognition
            gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            resized_face = cv2.resize(gray_face, (160, 160))
            
            # Recognize
            name, confidence = self.recognizer.predict(resized_face)
            
            # Create detection result
            detection = DetectionResult(
                bbox=face_bbox,
                label=name,
                confidence=confidence
            )
            detections.append(detection)
            
            # Save results if enabled
            if self.save_results:
                self._save_detection(face_roi, name, confidence)
        
        return detections
    
    def _save_detection(self, face_roi: np.ndarray, name: str, confidence: float):
        """Save detected face."""
        if name != "Unknown" and self.recognized_count < self.max_save:
            filename = f"{name}_{self.recognized_count:03d}_{confidence:.2f}.jpg"
            cv2.imwrite(str(self.recognized_dir / filename), face_roi)
            self.recognized_count += 1
        elif name == "Unknown" and self.unrecognized_count < self.max_save:
            filename = f"unknown_{self.unrecognized_count:03d}.jpg"
            cv2.imwrite(str(self.unrecognized_dir / filename), face_roi)
            self.unrecognized_count += 1
    
    def run(self):
        """Run the recognition system."""
        logger.info("Starting face recognition...")
        logger.info("Press 'q' to quit, 's' to save frame, 'p' to pause")
        
        # Create video capture
        capture = create_capture(self.config.input)
        
        if not capture.is_opened():
            logger.error("Failed to open video source")
            return
        
        # FPS calculation
        fps = 0
        frame_count = 0
        start_time = time.time()
        
        paused = False
        
        try:
            while True:
                if not paused:
                    # Read frame
                    ret, frame = capture.read()
                    
                    if not ret or frame is None:
                        logger.warning("Failed to read frame")
                        break
                    
                    # Process frame
                    frame_start = time.time()
                    detections = self.process_frame(frame)
                    process_time = time.time() - frame_start
                    
                    # Calculate FPS
                    frame_count += 1
                    elapsed = time.time() - start_time
                    if elapsed > 0:
                        fps = frame_count / elapsed
                    
                    # Log performance
                    self.perf_logger.log_metric('fps', fps)
                    self.perf_logger.log_metric('process_time_ms', process_time * 1000)
                    
                    # Visualize
                    annotated = self.visualizer.draw_detections(frame, detections, fps)
                else:
                    # Use last frame when paused
                    annotated = frame.copy()
                    cv2.putText(
                        annotated, "PAUSED", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
                    )
                
                # Display
                if self.config.get('output.display', True):
                    cv2.imshow("Face Recognition", annotated)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    logger.info("Quit requested")
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"frame_{timestamp}.jpg"
                    cv2.imwrite(filename, annotated)
                    logger.info(f"Saved frame: {filename}")
                elif key == ord('p'):
                    # Toggle pause
                    paused = not paused
                    logger.info(f"{'Paused' if paused else 'Resumed'}")
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        finally:
            # Cleanup
            capture.release()
            cv2.destroyAllWindows()
            
            # Log summary
            self.perf_logger.log_summary()
            
            logger.info("=" * 60)
            logger.info("Session Summary")
            logger.info("=" * 60)
            logger.info(f"Total frames processed: {frame_count}")
            logger.info(f"Average FPS: {fps:.2f}")
            if self.save_results:
                logger.info(f"Recognized faces saved: {self.recognized_count}")
                logger.info(f"Unknown faces saved: {self.unrecognized_count}")
                logger.info(f"Results saved to: {self.session_dir}")


def main():
    parser = argparse.ArgumentParser(description="Face Recognition System")
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--source',
        type=str,
        help='Video source (overrides config): webcam, ip_camera, video, image'
    )
    parser.add_argument(
        '--url',
        type=str,
        help='URL for IP camera or RTSP stream'
    )
    parser.add_argument(
        '--path',
        type=str,
        help='Path to video file or image'
    )
    parser.add_argument(
        '--save-results',
        action='store_true',
        help='Save detected faces'
    )
    
    args = parser.parse_args()
    
    # Load config and override if needed
    config = load_config(args.config)
    
    if args.source:
        config.set('input.source', args.source)
    if args.url:
        config.set('input.ip_camera_url', args.url)
    if args.path:
        if args.source == 'video':
            config.set('input.video_path', args.path)
        else:
            config.set('input.image_path', args.path)
    if args.save_results:
        config.set('output.save_results', True)
    
    # Create and run system
    system = FaceRecognitionSystem(args.config)
    system.run()


if __name__ == "__main__":
    main()