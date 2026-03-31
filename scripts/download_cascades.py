#!/usr/bin/env python3
"""
Download Haar Cascade XML files from OpenCV GitHub repository
"""

import os
import urllib.request
from pathlib import Path

# Cascade files to download
CASCADE_FILES = {
    "haarcascade_frontalface_default.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml",
    "haarcascade_frontalface_alt.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_alt.xml",
    "haarcascade_frontalface_alt2.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_alt2.xml",
    "haarcascade_frontalface_alt_tree.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_alt_tree.xml",
    "haarcascade_profileface.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_profileface.xml",
    "haarcascade_eye.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml",
    "haarcascade_eye_tree_eyeglasses.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye_tree_eyeglasses.xml",
    "haarcascade_smile.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_smile.xml",
    "haarcascade_fullbody.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_fullbody.xml",
    "haarcascade_upperbody.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_upperbody.xml",
}

def download_file(url, destination):
    """Download a file from URL to destination."""
    try:
        print(f"Downloading {os.path.basename(destination)}...")
        urllib.request.urlretrieve(url, destination)
        print(f"✓ Downloaded: {os.path.basename(destination)}")
        return True
    except Exception as e:
        print(f"✗ Failed to download {os.path.basename(destination)}: {e}")
        return False

def main():
    # Get project root directory
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    cascades_dir = project_root / "cascades"
    
    # Create cascades directory if it doesn't exist
    cascades_dir.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("Downloading Haar Cascade XML files...")
    print("=" * 60)
    
    success_count = 0
    total_count = len(CASCADE_FILES)
    
    for filename, url in CASCADE_FILES.items():
        destination = cascades_dir / filename
        
        # Skip if file already exists
        if destination.exists():
            print(f"⊙ Already exists: {filename}")
            success_count += 1
            continue
        
        if download_file(url, destination):
            success_count += 1
    
    print("\n" + "=" * 60)
    print(f"Download complete: {success_count}/{total_count} files")
    print("=" * 60)
    
    if success_count == total_count:
        print("\n✅ All cascade files downloaded successfully!")
    else:
        print(f"\n⚠️  {total_count - success_count} files failed to download.")
        print("Please check your internet connection and try again.")
    
    print(f"\nCascade files location: {cascades_dir}")

if __name__ == "__main__":
    main()