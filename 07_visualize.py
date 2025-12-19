#!/usr/bin/env python3
"""
Visualize NeRF Results
Create comparison images and videos

Usage:
    python 07_visualize.py --gt data/lego/images --renders outputs/nerfacto/.../test/rgb
"""

import argparse
import numpy as np
import cv2
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

class NeRFVisualizer:
    def __init__(self, gt_dir: str, render_dir: str):
        self.gt_dir = Path(gt_dir)
        self.render_dir = Path(render_dir)
        self.output_dir = Path("outputs/visualizations")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.gt_dir.exists():
            raise ValueError(f"GT directory not found: {self.gt_dir}")
        if not self.render_dir.exists():
            raise ValueError(f"Render directory not found: {self.render_dir}")
    
    def get_pairs(self):
        """Get matching GT and render pairs"""
        render_images = sorted(list(self.render_dir.glob("*.png")) + 
                              list(self.render_dir.glob("*.jpg")))
        
        pairs = []
        for render_path in render_images:
            # Try to find matching GT
            gt_name = render_path.stem
            
            for ext in ['.png', '.jpg', '.jpeg']:
                gt_path = self.gt_dir / (gt_name + ext)
                if gt_path.exists():
                    pairs.append((gt_path, render_path))
                    break
        
        return pairs
    
    def compute_psnr(self, img1, img2):
        """Compute PSNR"""
        mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
        if mse == 0:
            return float('inf')
        return 10 * np.log10(255.0 ** 2 / mse)
    
    def create_comparison_grid(self, num_samples=9):
        """Create comparison grid"""
        print("\n" + "="*70)
        print("CREATING COMPARISON GRID")
        print("="*70)
        
        pairs = self.get_pairs()
        
        if not pairs:
            print("✗ No matching pairs found")
            return None
        
        # Sample uniformly
        num_samples = min(num_samples, len(pairs))
        indices = np.linspace(0, len(pairs)-1, num_samples, dtype=int)
        
        # Create figure
        fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)
        
        print(f"\nGenerating {num_samples} comparisons...")
        
        for i, idx in enumerate(indices):
            gt_path, render_path = pairs[idx]
            
            # Load images
            gt_img = cv2.imread(str(gt_path))
            render_img = cv2.imread(str(render_path))
            
            if gt_img is None or render_img is None:
                continue
            
            # Resize if needed
            if gt_img.shape != render_img.shape:
                render_img = cv2.resize(render_img, (gt_img.shape[1], gt_img.shape[0]))
            
            # Convert to RGB for display
            gt_rgb = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
            render_rgb = cv2.cvtColor(render_img, cv2.COLOR_BGR2RGB)
            
            # Compute difference
            diff = np.abs(gt_img.astype(float) - render_img.astype(float)).astype(np.uint8)
            
            # Compute PSNR
            psnr = self.compute_psnr(gt_img, render_img)
            
            # Plot
            axes[i, 0].imshow(gt_rgb)
            axes[i, 0].set_title(f'Ground Truth\n{gt_path.name}', fontsize=10)
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(render_rgb)
            axes[i, 1].set_title(f'Rendered\n{render_path.name}\nPSNR: {psnr:.2f} dB', fontsize=10)
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(diff)
            axes[i, 2].set_title('Absolute Difference', fontsize=10)
            axes[i, 2].axis('off')
            
            print(f"  [{i+1}/{num_samples}] {gt_path.name} - PSNR: {psnr:.2f} dB")
        
        plt.tight_layout()
        
        output_path = self.output_dir / "comparison_grid.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved: {output_path}")
        return output_path
    
    def create_side_by_side(self, num_samples=5):
        """Create simple side-by-side comparisons"""
        print("\n" + "="*70)
        print("CREATING SIDE-BY-SIDE COMPARISONS")
        print("="*70)
        
        pairs = self.get_pairs()
        
        if not pairs:
            print("✗ No matching pairs found")
            return None
        
        num_samples = min(num_samples, len(pairs))
        indices = np.linspace(0, len(pairs)-1, num_samples, dtype=int)
        
        fig, axes = plt.subplots(num_samples, 2, figsize=(12, 5*num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i, idx in enumerate(indices):
            gt_path, render_path = pairs[idx]
            
            gt_img = cv2.imread(str(gt_path))
            render_img = cv2.imread(str(render_path))
            
            if gt_img is None or render_img is None:
                continue
            
            if gt_img.shape != render_img.shape:
                render_img = cv2.resize(render_img, (gt_img.shape[1], gt_img.shape[0]))
            
            gt_rgb = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
            render_rgb = cv2.cvtColor(render_img, cv2.COLOR_BGR2RGB)
            
            psnr = self.compute_psnr(gt_img, render_img)
            
            axes[i, 0].imshow(gt_rgb)
            axes[i, 0].set_title(f'Ground Truth - {gt_path.name}')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(render_rgb)
            axes[i, 1].set_title(f'Rendered - PSNR: {psnr:.2f} dB')
            axes[i, 1].axis('off')
        
        plt.tight_layout()
        
        output_path = self.output_dir / "side_by_side.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved: {output_path}")
        return output_path
    
    def create_video(self, fps=10):
        """Create video from renders"""
        print("\n" + "="*70)
        print("CREATING VIDEO")
        print("="*70)
        
        render_images = sorted(list(self.render_dir.glob("*.png")) + 
                              list(self.render_dir.glob("*.jpg")))
        
        if not render_images:
            print("✗ No images found")
            return None
        
        print(f"\nCreating video from {len(render_images)} images...")
        
        # Read first image to get dimensions
        first_img = cv2.imread(str(render_images[0]))
        height, width = first_img.shape[:2]
        
        # Create video writer
        output_path = self.output_dir / "rendered_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        for i, img_path in enumerate(render_images):
            img = cv2.imread(str(img_path))
            if img is not None:
                video.write(img)
            
            if (i + 1) % 10 == 0 or i == len(render_images) - 1:
                print(f"  Progress: {i+1}/{len(render_images)}", end='\r')
        
        print(f"  Progress: {len(render_images)}/{len(render_images)}")
        
        video.release()
        
        print(f"\n✓ Saved: {output_path}")
        return output_path
    
    def create_all(self):
        """Create all visualizations"""
        print("\n" + "="*70)
        print("CREATING VISUALIZATIONS")
        print("="*70)
        print(f"\nGT directory: {self.gt_dir}")
        print(f"Render directory: {self.render_dir}")
        print(f"Output directory: {self.output_dir}")
        
        outputs = []
        
        # Comparison grid
        grid = self.create_comparison_grid(num_samples=9)
        if grid:
            outputs.append(grid)
        
        # Side-by-side
        sbs = self.create_side_by_side(num_samples=5)
        if sbs:
            outputs.append(sbs)
        
        # Video
        video = self.create_video(fps=10)
        if video:
            outputs.append(video)
        
        # Summary
        print("\n" + "="*70)
        print("✓ VISUALIZATION COMPLETE")
        print("="*70)
        print(f"\nGenerated {len(outputs)} visualizations:")
        for output in outputs:
            print(f"  - {output}")
        
        return outputs

def main():
    parser = argparse.ArgumentParser(
        description='Create NeRF visualizations',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create all visualizations
  python 07_visualize.py --gt data/lego/images --renders outputs/nerfacto/.../test/rgb
  
  # Just comparison grid
  python 07_visualize.py --gt data/lego/images --renders outputs/.../rgb --grid-only
  
  # Just video
  python 07_visualize.py --gt data/lego/images --renders outputs/.../rgb --video-only
        """
    )
    
    parser.add_argument('--gt', type=str, required=True,
                       help='Ground truth images directory')
    parser.add_argument('--renders', type=str, required=True,
                       help='Rendered images directory')
    parser.add_argument('--grid-only', action='store_true',
                       help='Only create comparison grid')
    parser.add_argument('--video-only', action='store_true',
                       help='Only create video')
    
    args = parser.parse_args()
    
    try:
        visualizer = NeRFVisualizer(args.gt, args.renders)
        
        if args.grid_only:
            visualizer.create_comparison_grid()
        elif args.video_only:
            visualizer.create_video()
        else:
            visualizer.create_all()
        
        sys.exit(0)
    
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
