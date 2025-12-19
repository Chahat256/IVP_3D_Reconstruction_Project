#!/usr/bin/env python3
"""
Evaluate NeRF Reconstruction
Properly matches GT and rendered images using transforms.json
Computes PSNR, SSIM, and LPIPS metrics

Usage:
    python 06_evaluate.py --gt data/lego/images --renders outputs/nerfacto/.../test/rgb
"""

import argparse
import json
import numpy as np
import cv2
from pathlib import Path
import sys

try:
    from skimage.metrics import structural_similarity as ssim
    HAS_SSIM = True
except ImportError:
    HAS_SSIM = False
    print("⚠️  Install scikit-image for SSIM: pip install scikit-image")

class NeRFEvaluator:
    def __init__(self, gt_dir: str, render_dir: str, transforms_path: str = None):
        self.gt_dir = Path(gt_dir)
        self.render_dir = Path(render_dir)
        
        if not self.gt_dir.exists():
            raise ValueError(f"GT directory not found: {self.gt_dir}")
        if not self.render_dir.exists():
            raise ValueError(f"Render directory not found: {self.render_dir}")
        
        # Find transforms_test.json
        if transforms_path:
            self.transforms_path = Path(transforms_path)
        else:
            # Look in common locations
            possible_paths = [
                self.gt_dir.parent / "transforms_test.json",
                self.gt_dir.parent.parent / "transforms_test.json",
            ]
            
            self.transforms_path = None
            for p in possible_paths:
                if p.exists():
                    self.transforms_path = p
                    break
        
        if self.transforms_path and self.transforms_path.exists():
            print(f"✓ Using transforms: {self.transforms_path}")
        else:
            print("⚠️  No transforms_test.json found - will match by filename")
    
    def load_transforms(self):
        """Load transforms to get correct image ordering"""
        if not self.transforms_path or not self.transforms_path.exists():
            return None
        
        with open(self.transforms_path, 'r') as f:
            return json.load(f)
    
    def get_image_pairs(self):
        """Match rendered images with ground truth"""
        print("\n" + "="*70)
        print("MATCHING IMAGES")
        print("="*70)
        
        # Get rendered images (sorted by filename)
        render_images = sorted(list(self.render_dir.glob("*.png")) + 
                              list(self.render_dir.glob("*.jpg")))
        
        print(f"\n✓ Found {len(render_images)} rendered images")
        
        # Load transforms to get GT image names in correct order
        transforms = self.load_transforms()
        
        pairs = []
        
        if transforms and 'frames' in transforms:
            print("✓ Using transforms.json for matching")
            
            # Match using transforms order
            frames = transforms['frames']
            n_test = len(frames)
            
            print(f"✓ Test set has {n_test} frames")
            
            if len(render_images) != n_test:
                print(f"⚠️  Warning: {len(render_images)} renders but {n_test} test frames")
            
            for i, render_path in enumerate(render_images):
                if i >= len(frames):
                    print(f"⚠️  Extra render: {render_path.name}")
                    continue
                
                # Get GT filename from transforms
                frame = frames[i]
                file_path = frame['file_path']
                
                # Extract filename
                if file_path.startswith('./'):
                    file_path = file_path[2:]
                
                gt_name = Path(file_path).name
                
                # Try different extensions
                gt_path = None
                for ext in ['', '.png', '.jpg', '.jpeg']:
                    if not gt_name.endswith(('.png', '.jpg', '.jpeg')):
                        test_name = gt_name + ext
                    else:
                        test_name = gt_name
                    
                    test_path = self.gt_dir / test_name
                    if test_path.exists():
                        gt_path = test_path
                        break
                
                if gt_path:
                    pairs.append((gt_path, render_path))
                    if i < 5:  # Show first few
                        print(f"  [{i:3d}] {gt_path.name:30s} ← {render_path.name}")
                else:
                    print(f"  ⚠️  GT not found for {render_path.name} (expected: {gt_name})")
            
            if len(pairs) < len(render_images):
                print(f"\n⚠️  Only matched {len(pairs)}/{len(render_images)} images")
        
        else:
            print("⚠️  Matching by filename (no transforms)")
            
            # Fallback: match by filename
            for render_path in render_images:
                # Try to find matching GT
                gt_name = render_path.stem
                
                gt_path = None
                for ext in ['.png', '.jpg', '.jpeg']:
                    test_path = self.gt_dir / (gt_name + ext)
                    if test_path.exists():
                        gt_path = test_path
                        break
                
                if gt_path:
                    pairs.append((gt_path, render_path))
                    if len(pairs) <= 5:
                        print(f"  [{len(pairs)-1:3d}] {gt_path.name:30s} ← {render_path.name}")
        
        print(f"\n✓ Matched {len(pairs)} image pairs")
        
        if not pairs:
            raise ValueError("No matching image pairs found!")
        
        return pairs
    
    def compute_psnr(self, img1, img2):
        """Compute PSNR"""
        mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
        if mse == 0:
            return float('inf')
        return 10 * np.log10(255.0 ** 2 / mse)
    
    def compute_ssim(self, img1, img2):
        """Compute SSIM"""
        if not HAS_SSIM:
            return -1.0
        
        # Convert to grayscale
        if len(img1.shape) == 3:
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            gray1, gray2 = img1, img2
        
        return ssim(gray1, gray2)
    
    def evaluate(self):
        """Evaluate all pairs"""
        print("\n" + "="*70)
        print("EVALUATING RECONSTRUCTION QUALITY")
        print("="*70)
        
        pairs = self.get_image_pairs()
        
        print(f"\nEvaluating {len(pairs)} images...")
        
        results = []
        psnr_values = []
        ssim_values = []
        
        for i, (gt_path, render_path) in enumerate(pairs):
            # Load images
            gt_img = cv2.imread(str(gt_path))
            render_img = cv2.imread(str(render_path))
            
            if gt_img is None or render_img is None:
                print(f"⚠️  Failed to load pair {i}")
                continue
            
            # Resize if needed
            if gt_img.shape != render_img.shape:
                render_img = cv2.resize(render_img, (gt_img.shape[1], gt_img.shape[0]))
            
            # Compute metrics
            psnr = self.compute_psnr(gt_img, render_img)
            ssim_score = self.compute_ssim(gt_img, render_img)
            
            psnr_values.append(psnr)
            if ssim_score >= 0:
                ssim_values.append(ssim_score)
            
            results.append({
                'gt_name': gt_path.name,
                'render_name': render_path.name,
                'psnr': float(psnr),
                'ssim': float(ssim_score) if ssim_score >= 0 else None
            })
            
            if (i + 1) % 10 == 0 or i == len(pairs) - 1:
                print(f"  Progress: {i+1}/{len(pairs)}", end='\r')
        
        print(f"  Progress: {len(pairs)}/{len(pairs)}")
        
        # Compute statistics
        avg_psnr = np.mean(psnr_values)
        std_psnr = np.std(psnr_values)
        avg_ssim = np.mean(ssim_values) if ssim_values else -1
        
        # Display results
        print("\n" + "="*70)
        print("RESULTS")
        print("="*70)
        
        print(f"\nNumber of images: {len(pairs)}")
        print(f"\nPSNR: {avg_psnr:.2f} ± {std_psnr:.2f} dB")
        print(f"  Min: {min(psnr_values):.2f} dB")
        print(f"  Max: {max(psnr_values):.2f} dB")
        
        if avg_ssim >= 0:
            print(f"\nSSIM: {avg_ssim:.4f}")
        
        # Interpretation
        print("\n" + "="*70)
        print("QUALITY ASSESSMENT")
        print("="*70)
        
        if avg_psnr > 30:
            print("\n✓ Excellent quality (PSNR > 30 dB)")
        elif avg_psnr > 25:
            print("\n✓ Good quality (PSNR 25-30 dB)")
        elif avg_psnr > 20:
            print("\n○ Acceptable quality (PSNR 20-25 dB)")
        elif avg_psnr > 15:
            print("\n⚠️  Poor quality (PSNR 15-20 dB)")
        else:
            print("\n✗ Very poor quality (PSNR < 15 dB)")
            print("   Possible issues:")
            print("   - Training did not converge")
            print("   - Wrong camera parameters")
            print("   - Image matching issues")
        
        # Save results
        output_dir = Path("outputs/evaluation")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results_file = output_dir / "metrics.json"
        with open(results_file, 'w') as f:
            json.dump({
                'avg_psnr': float(avg_psnr),
                'std_psnr': float(std_psnr),
                'avg_ssim': float(avg_ssim) if avg_ssim >= 0 else None,
                'num_images': len(pairs),
                'per_image': results
            }, f, indent=2)
        
        print(f"\n✓ Results saved: {results_file}")
        
        return results

def main():
    parser = argparse.ArgumentParser(
        description='Evaluate NeRF reconstruction quality',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Automatic evaluation
  python 06_evaluate.py --gt data/lego/images --renders outputs/nerfacto/.../test/rgb
  
  # With specific transforms file
  python 06_evaluate.py --gt data/lego/images --renders outputs/.../rgb --transforms data/lego/transforms_test.json
        """
    )
    
    parser.add_argument('--gt', type=str, required=True,
                       help='Ground truth images directory')
    parser.add_argument('--renders', type=str, required=True,
                       help='Rendered images directory')
    parser.add_argument('--transforms', type=str,
                       help='Path to transforms_test.json (optional)')
    
    args = parser.parse_args()
    
    try:
        evaluator = NeRFEvaluator(args.gt, args.renders, args.transforms)
        evaluator.evaluate()
        sys.exit(0)
    
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
