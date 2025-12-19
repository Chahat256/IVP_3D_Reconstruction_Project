#!/usr/bin/env python3
"""
Convert COLMAP output to NeRF format (transforms.json)
Creates proper train/test splits with transforms files

Usage:
    python 02_colmap_to_nerf.py --colmap outputs/colmap/sparse/0 --images data/lego/images --output data/lego
"""

import argparse
import json
import numpy as np
from pathlib import Path
import shutil
import sys

def read_cameras_text(path):
    """Read cameras.txt from COLMAP"""
    cameras = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue
            
            parts = line.split()
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(x) for x in parts[4:]]
            
            cameras[camera_id] = {
                'model': model,
                'width': width,
                'height': height,
                'params': params
            }
    
    return cameras

def read_images_text(path):
    """Read images.txt from COLMAP"""
    images = {}
    with open(path, 'r') as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
    
    # images.txt has 2 lines per image
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        image_id = int(parts[0])
        qw, qx, qy, qz = [float(x) for x in parts[1:5]]
        tx, ty, tz = [float(x) for x in parts[5:8]]
        camera_id = int(parts[8])
        name = parts[9]
        
        images[image_id] = {
            'qvec': np.array([qw, qx, qy, qz]),
            'tvec': np.array([tx, ty, tz]),
            'camera_id': camera_id,
            'name': name
        }
    
    return images

def qvec2rotmat(qvec):
    """Convert quaternion to rotation matrix"""
    qvec = qvec / np.linalg.norm(qvec)
    w, x, y, z = qvec
    
    R = np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
    ])
    
    return R

def create_transform_matrix(qvec, tvec):
    """Create 4x4 transform matrix from quaternion and translation"""
    R = qvec2rotmat(qvec)
    
    # COLMAP to NeRF coordinate system
    # COLMAP: X right, Y down, Z forward
    # NeRF: X right, Y up, Z backward
    transform = np.eye(4)
    transform[:3, :3] = R.T  # Transpose for NeRF
    transform[:3, 3] = -R.T @ tvec  # Negative for NeRF
    
    # Convert coordinate system: Y and Z axes flipped
    transform = transform @ np.diag([1, -1, -1, 1])
    
    return transform

class COLMAPToNeRF:
    def __init__(self, colmap_dir: str, images_dir: str, output_dir: str, test_fraction: float = 0.2):
        self.colmap_dir = Path(colmap_dir)
        self.images_dir = Path(images_dir)
        self.output_dir = Path(output_dir)
        self.test_fraction = test_fraction
        
        # Check if text files exist, if not try binary
        self.cameras_file = self.colmap_dir / "cameras.txt"
        self.images_file = self.colmap_dir / "images.txt"
        
        # If text files don't exist, look for them in *_text subfolder
        if not self.cameras_file.exists():
            text_dir = self.colmap_dir.parent / (self.colmap_dir.name + "_text")
            if text_dir.exists():
                self.cameras_file = text_dir / "cameras.txt"
                self.images_file = text_dir / "images.txt"
        
        if not self.cameras_file.exists():
            raise ValueError(f"cameras.txt not found in {self.colmap_dir}")
        if not self.images_file.exists():
            raise ValueError(f"images.txt not found in {self.colmap_dir}")
        
        print(f"✓ Found COLMAP text files")
    
    def convert(self):
        """Convert COLMAP to NeRF format"""
        print("\n" + "="*70)
        print("CONVERTING COLMAP TO NERF FORMAT")
        print("="*70)
        
        # Read COLMAP data
        print("\n[1/5] Reading COLMAP outputs...")
        cameras = read_cameras_text(self.cameras_file)
        images = read_images_text(self.images_file)
        
        print(f"  ✓ Cameras: {len(cameras)}")
        print(f"  ✓ Images: {len(images)}")
        
        # Get camera parameters (assuming single camera)
        camera = list(cameras.values())[0]
        print(f"\n  Camera model: {camera['model']}")
        print(f"  Resolution: {camera['width']}x{camera['height']}")
        
        # Calculate camera angle
        if camera['model'] in ['PINHOLE', 'OPENCV']:
            fx = camera['params'][0]
            camera_angle_x = 2 * np.arctan(camera['width'] / (2 * fx))
        else:
            # Approximate for other models
            fx = camera['params'][0]
            camera_angle_x = 2 * np.arctan(camera['width'] / (2 * fx))
        
        # Create transforms for each image
        print("\n[2/5] Creating transforms...")
        frames = []
        
        for img_id in sorted(images.keys()):
            img = images[img_id]
            transform_matrix = create_transform_matrix(img['qvec'], img['tvec'])
            
            frame = {
                'file_path': f"./images/{img['name']}",
                'transform_matrix': transform_matrix.tolist()
            }
            frames.append(frame)
        
        print(f"  ✓ Created {len(frames)} transforms")
        
        # Split into train/test
        print(f"\n[3/5] Splitting train/test ({int((1-self.test_fraction)*100)}% train, {int(self.test_fraction*100)}% test)...")
        
        n_test = max(1, int(len(frames) * self.test_fraction))
        test_indices = set(np.linspace(0, len(frames)-1, n_test, dtype=int))
        
        train_frames = [f for i, f in enumerate(frames) if i not in test_indices]
        test_frames = [f for i, f in enumerate(frames) if i in test_indices]
        
        print(f"  ✓ Train: {len(train_frames)} images")
        print(f"  ✓ Test: {len(test_frames)} images")
        
        # Create base transforms dict
        base_transforms = {
            'camera_angle_x': float(camera_angle_x),
            'fl_x': float(camera['params'][0]),
            'fl_y': float(camera['params'][1]) if len(camera['params']) > 1 else float(camera['params'][0]),
            'cx': float(camera['params'][2]) if len(camera['params']) > 2 else float(camera['width'] / 2),
            'cy': float(camera['params'][3]) if len(camera['params']) > 3 else float(camera['height'] / 2),
            'w': int(camera['width']),
            'h': int(camera['height'])
        }
        
        # Create output structure
        print(f"\n[4/5] Creating output structure...")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        images_out = self.output_dir / "images"
        images_out.mkdir(exist_ok=True)
        
        # Copy images
        print("\n  Copying images...")
        all_image_names = set(img['name'] for img in images.values())
        
        for img_name in all_image_names:
            src = self.images_dir / img_name
            dst = images_out / img_name
            
            if src.exists():
                shutil.copy2(src, dst)
            else:
                print(f"    ⚠ Image not found: {img_name}")
        
        print(f"  ✓ Copied {len(list(images_out.iterdir()))} images")
        
        # Save transforms files
        print(f"\n[5/5] Saving transforms files...")
        
        # Save train transforms
        train_transforms = base_transforms.copy()
        train_transforms['frames'] = train_frames
        
        with open(self.output_dir / "transforms_train.json", 'w') as f:
            json.dump(train_transforms, f, indent=2)
        print(f"  ✓ transforms_train.json ({len(train_frames)} frames)")
        
        # Save test transforms
        test_transforms = base_transforms.copy()
        test_transforms['frames'] = test_frames
        
        with open(self.output_dir / "transforms_test.json", 'w') as f:
            json.dump(test_transforms, f, indent=2)
        print(f"  ✓ transforms_test.json ({len(test_frames)} frames)")
        
        # Save complete transforms (all frames)
        all_transforms = base_transforms.copy()
        all_transforms['frames'] = frames
        
        with open(self.output_dir / "transforms.json", 'w') as f:
            json.dump(all_transforms, f, indent=2)
        print(f"  ✓ transforms.json ({len(frames)} frames)")
        
        # Success summary
        print("\n" + "="*70)
        print("✓ CONVERSION COMPLETE!")
        print("="*70)
        print(f"\nOutput directory: {self.output_dir}")
        print(f"  - transforms_train.json: {len(train_frames)} frames")
        print(f"  - transforms_test.json: {len(test_frames)} frames")
        print(f"  - transforms.json: {len(frames)} frames")
        print(f"  - images/: {len(list(images_out.iterdir()))} images")
        
        print("\n" + "="*70)
        print("NEXT STEP")
        print("="*70)
        print("\nTrain Nerfacto:")
        print(f"  python 03_train_nerfacto.py --data {self.output_dir}")
        
        return True

def main():
    parser = argparse.ArgumentParser(
        description='Convert COLMAP output to NeRF format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python 02_colmap_to_nerf.py --colmap outputs/colmap/sparse/0 --images data/lego/images --output data/lego
  
  # Custom train/test split
  python 02_colmap_to_nerf.py --colmap outputs/colmap/sparse/0 --images data/lego/images --output data/lego --test-fraction 0.1
        """
    )
    
    parser.add_argument('--colmap', type=str, required=True,
                       help='COLMAP sparse reconstruction directory')
    parser.add_argument('--images', type=str, required=True,
                       help='Directory containing original images')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory for NeRF dataset')
    parser.add_argument('--test-fraction', type=float, default=0.2,
                       help='Fraction of images to use for testing (default: 0.2)')
    
    args = parser.parse_args()
    
    try:
        converter = COLMAPToNeRF(args.colmap, args.images, args.output, args.test_fraction)
        success = converter.convert()
        sys.exit(0 if success else 1)
    
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
