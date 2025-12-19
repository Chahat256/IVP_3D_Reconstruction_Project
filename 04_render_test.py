#!/usr/bin/env python3
"""
Render Test Views
Renders all test images from transforms_test.json

Usage:
    python 04_render_test.py --config outputs/nerfacto/lego/nerfacto/TIMESTAMP/config.yml
"""

import argparse
import subprocess
import json
from pathlib import Path
import sys
import yaml

class TestRenderer:
    def __init__(self, config_path: str, output_dir: str = None):
        self.config_path = Path(config_path)
        
        if not self.config_path.exists():
            raise ValueError(f"Config not found: {self.config_path}")
        
        # Read config to get data path
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Get data directory from config
        if 'pipeline' in self.config and 'datamanager' in self.config['pipeline']:
            data_path = self.config['pipeline']['datamanager'].get('data')
            if data_path:
                self.data_dir = Path(str(data_path))
            else:
                self.data_dir = None
        else:
            self.data_dir = None
        
        # Set output directory
        if output_dir:
            self.output_dir = Path(output_dir)
        else:
            # Default: put renders next to config
            self.output_dir = self.config_path.parent / "renders_test"
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Config: {self.config_path}")
        if self.data_dir:
            print(f"✓ Data: {self.data_dir}")
        print(f"✓ Output: {self.output_dir}")
    
    def check_test_transforms(self):
        """Check if test transforms exist"""
        if not self.data_dir:
            print("\n⚠ Could not determine data directory from config")
            return False
        
        test_transforms = self.data_dir / "transforms_test.json"
        
        if not test_transforms.exists():
            print(f"\n⚠ No transforms_test.json found in {self.data_dir}")
            return False
        
        with open(test_transforms, 'r') as f:
            test_data = json.load(f)
        
        n_test = len(test_data.get('frames', []))
        print(f"\n✓ Found transforms_test.json with {n_test} test views")
        
        return True
    
    def render_dataset(self):
        """Render test dataset using ns-render"""
        print("\n" + "="*70)
        print("RENDERING TEST VIEWS")
        print("="*70)
        
        # Check if test transforms exist
        has_test = self.check_test_transforms()
        
        if not has_test:
            print("\n⚠ Falling back to rendering train set")
            split = "train"
        else:
            split = "test"
        
        cmd = [
            'ns-render', 'dataset',
            '--load-config', str(self.config_path),
            '--output-path', str(self.output_dir),
            '--split', split,
            '--rendered-output-names', 'rgb'
        ]
        
        print(f"\nCommand:")
        print(f"  {' '.join(cmd)}")
        print(f"\nRendering {split} split...")
        print("This may take several minutes...\n")
        
        try:
            subprocess.run(cmd, check=True)
            
            print(f"\n{'='*70}")
            print("✓ RENDERING COMPLETE!")
            print(f"{'='*70}")
            
            # Check output
            render_output = self.output_dir / split / "rgb"
            
            if render_output.exists():
                rendered_images = list(render_output.glob("*.png")) + list(render_output.glob("*.jpg"))
                print(f"\nRendered {len(rendered_images)} images")
                print(f"Output directory: {render_output}")
                
                return render_output
            else:
                print(f"\n⚠ Expected output directory not found: {render_output}")
                return None
        
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Rendering failed: {e}")
            return None
    
    def show_next_steps(self, render_path):
        """Show next steps after rendering"""
        if not render_path:
            return
        
        # Determine GT directory
        if self.data_dir:
            gt_dir = self.data_dir / "images"
        else:
            gt_dir = "data/lego/images"
        
        print("\n" + "="*70)
        print("NEXT STEPS")
        print("="*70)
        
        print("\n1. Evaluate reconstruction quality:")
        print(f"   python 06_evaluate.py --gt {gt_dir} --renders {render_path}")
        
        print("\n2. Create visualizations:")
        print(f"   python 07_visualize.py --gt {gt_dir} --renders {render_path}")
        
        print("\n3. View individual renders:")
        print(f"   open {render_path}")

def main():
    parser = argparse.ArgumentParser(
        description='Render test views from trained NeRF',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Render test set
  python 04_render_test.py --config outputs/nerfacto/lego/nerfacto/2024-XX-XX_XXXXXX/config.yml
  
  # Custom output directory
  python 04_render_test.py --config outputs/.../config.yml --output outputs/my_renders
  
  # Find config automatically
  python 04_render_test.py --config $(find outputs/nerfacto -name config.yml | head -1)
        """
    )
    
    parser.add_argument('--config', type=str, required=True,
                       help='Path to model config.yml')
    parser.add_argument('--output', type=str,
                       help='Output directory for renders')
    
    args = parser.parse_args()
    
    try:
        renderer = TestRenderer(args.config, args.output)
        render_path = renderer.render_dataset()
        
        if render_path:
            renderer.show_next_steps(render_path)
            sys.exit(0)
        else:
            sys.exit(1)
    
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
