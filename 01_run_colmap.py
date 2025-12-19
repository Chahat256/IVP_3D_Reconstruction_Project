#!/usr/bin/env python3
"""
Complete COLMAP Pipeline
Runs feature extraction, matching, and sparse reconstruction

Usage:
    python 01_run_colmap.py --images data/lego/images --output outputs/colmap
"""

import argparse
import subprocess
import shutil
from pathlib import Path
import sys

class COLMAPPipeline:
    def __init__(self, images_dir: str, output_dir: str, camera_model: str = "OPENCV"):
        self.images_dir = Path(images_dir)
        self.output_dir = Path(output_dir)
        self.camera_model = camera_model
        
        # Create output structure
        self.database_path = self.output_dir / "database.db"
        self.sparse_dir = self.output_dir / "sparse"
        self.sparse_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.images_dir.exists():
            raise ValueError(f"Images directory not found: {self.images_dir}")
        
        # Count images
        self.image_files = list(self.images_dir.glob("*.png")) + \
                          list(self.images_dir.glob("*.jpg")) + \
                          list(self.images_dir.glob("*.jpeg"))
        
        if not self.image_files:
            raise ValueError(f"No images found in {self.images_dir}")
        
        print(f"✓ Found {len(self.image_files)} images")
    
    def check_colmap(self) -> bool:
        """Check if COLMAP is installed"""
        try:
            result = subprocess.run(['colmap', '-h'], 
                                  capture_output=True, 
                                  text=True, 
                                  timeout=5)
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
    
    def feature_extraction(self):
        """Extract features from images"""
        print("\n" + "="*70)
        print("[1/4] FEATURE EXTRACTION")
        print("="*70)
        
        cmd = [
            'colmap', 'feature_extractor',
            '--database_path', str(self.database_path),
            '--image_path', str(self.images_dir),
            '--ImageReader.camera_model', self.camera_model,
            '--ImageReader.single_camera', '1',
            '--SiftExtraction.use_gpu', '0'  # CPU mode for compatibility
        ]
        
        print(f"Running: {' '.join(cmd)}\n")
        
        try:
            subprocess.run(cmd, check=True)
            print("\n✓ Feature extraction complete")
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Feature extraction failed: {e}")
            return False
    
    def feature_matching(self):
        """Match features between images"""
        print("\n" + "="*70)
        print("[2/4] FEATURE MATCHING")
        print("="*70)
        
        cmd = [
            'colmap', 'exhaustive_matcher',
            '--database_path', str(self.database_path),
            '--SiftMatching.use_gpu', '0'  # CPU mode
        ]
        
        print(f"Running: {' '.join(cmd)}\n")
        
        try:
            subprocess.run(cmd, check=True)
            print("\n✓ Feature matching complete")
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Feature matching failed: {e}")
            return False
    
    def sparse_reconstruction(self):
        """Run sparse reconstruction (SfM)"""
        print("\n" + "="*70)
        print("[3/4] SPARSE RECONSTRUCTION")
        print("="*70)
        
        sparse_output = self.sparse_dir / "0"
        
        cmd = [
            'colmap', 'mapper',
            '--database_path', str(self.database_path),
            '--image_path', str(self.images_dir),
            '--output_path', str(self.sparse_dir)
        ]
        
        print(f"Running: {' '.join(cmd)}\n")
        
        try:
            subprocess.run(cmd, check=True)
            print("\n✓ Sparse reconstruction complete")
            
            # Check if reconstruction was successful
            if sparse_output.exists():
                print(f"✓ Reconstruction saved to: {sparse_output}")
                return True
            else:
                print("✗ No reconstruction output found")
                return False
                
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Sparse reconstruction failed: {e}")
            return False
    
    def convert_to_txt(self):
        """Convert binary files to text format"""
        print("\n" + "="*70)
        print("[4/4] CONVERTING TO TEXT FORMAT")
        print("="*70)
        
        sparse_binary = self.sparse_dir / "0"
        sparse_text = self.sparse_dir / "0_text"
        sparse_text.mkdir(exist_ok=True)
        
        cmd = [
            'colmap', 'model_converter',
            '--input_path', str(sparse_binary),
            '--output_path', str(sparse_text),
            '--output_type', 'TXT'
        ]
        
        print(f"Running: {' '.join(cmd)}\n")
        
        try:
            subprocess.run(cmd, check=True)
            print(f"\n✓ Text files saved to: {sparse_text}")
            
            # List the files
            txt_files = list(sparse_text.glob("*.txt"))
            if txt_files:
                print("\nGenerated files:")
                for f in txt_files:
                    print(f"  - {f.name}")
            
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Conversion failed: {e}")
            return False
    
    def run_full_pipeline(self):
        """Run complete COLMAP pipeline"""
        print("\n" + "="*70)
        print("COLMAP SPARSE RECONSTRUCTION PIPELINE")
        print("="*70)
        print(f"\nImages: {self.images_dir}")
        print(f"Output: {self.output_dir}")
        print(f"Camera model: {self.camera_model}")
        print(f"Number of images: {len(self.image_files)}")
        
        # Check COLMAP
        if not self.check_colmap():
            print("\n✗ COLMAP not found!")
            print("\nInstallation instructions:")
            print("  macOS: brew install colmap")
            print("  Linux: sudo apt install colmap")
            print("  Or visit: https://colmap.github.io/install.html")
            return False
        
        print("\n✓ COLMAP found")
        
        # Run pipeline
        steps = [
            ("Feature Extraction", self.feature_extraction),
            ("Feature Matching", self.feature_matching),
            ("Sparse Reconstruction", self.sparse_reconstruction),
            ("Convert to Text", self.convert_to_txt)
        ]
        
        for step_name, step_func in steps:
            if not step_func():
                print(f"\n✗ Pipeline failed at: {step_name}")
                return False
        
        # Success summary
        print("\n" + "="*70)
        print("✓ COLMAP PIPELINE COMPLETE!")
        print("="*70)
        print(f"\nOutput directory: {self.output_dir}")
        print(f"  - Database: {self.database_path}")
        print(f"  - Sparse model: {self.sparse_dir / '0'}")
        print(f"  - Text files: {self.sparse_dir / '0_text'}")
        
        print("\n" + "="*70)
        print("NEXT STEPS")
        print("="*70)
        print("\n1. Convert to NeRF format:")
        print(f"   python 02_colmap_to_nerf.py --colmap {self.output_dir}/sparse/0 --images {self.images_dir} --output data/lego")
        print("\n2. Train NeRF:")
        print("   python 03_train_nerfacto.py --data data/lego")
        
        return True

def main():
    parser = argparse.ArgumentParser(
        description='Run complete COLMAP pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python 01_run_colmap.py --images data/lego/images --output outputs/colmap
  
  # With specific camera model
  python 01_run_colmap.py --images data/lego/images --output outputs/colmap --camera-model PINHOLE
        """
    )
    
    parser.add_argument('--images', type=str, required=True,
                       help='Directory containing input images')
    parser.add_argument('--output', type=str, default='outputs/colmap',
                       help='Output directory for COLMAP results')
    parser.add_argument('--camera-model', type=str, default='OPENCV',
                       choices=['SIMPLE_PINHOLE', 'PINHOLE', 'SIMPLE_RADIAL', 'RADIAL', 'OPENCV'],
                       help='Camera model to use')
    
    args = parser.parse_args()
    
    try:
        pipeline = COLMAPPipeline(args.images, args.output, args.camera_model)
        success = pipeline.run_full_pipeline()
        sys.exit(0 if success else 1)
    
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
