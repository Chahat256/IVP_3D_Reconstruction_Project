#!/usr/bin/env python3
"""
Train Nerfacto Model
Complete training pipeline with proper test set handling

Usage:
    python 03_train_nerfacto.py --data data/lego
"""

import argparse
import subprocess
import json
from pathlib import Path
import sys
import time

class NerfactoTrainer:
    def __init__(self, data_dir: str, output_dir: str = "outputs/nerfacto", 
                 max_num_iterations: int = 30000, experiment_name: str = None):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.max_num_iterations = max_num_iterations
        self.experiment_name = experiment_name or self.data_dir.name
        
        if not self.data_dir.exists():
            raise ValueError(f"Data directory not found: {self.data_dir}")
        
        # Check for required files
        self.transforms_train = self.data_dir / "transforms_train.json"
        self.transforms_test = self.data_dir / "transforms_test.json"
        
        if not self.transforms_train.exists():
            raise ValueError(f"transforms_train.json not found in {self.data_dir}")
        
        print(f"✓ Data directory: {self.data_dir}")
        print(f"✓ Found transforms_train.json")
        
        if self.transforms_test.exists():
            print(f"✓ Found transforms_test.json")
            
            # Show split info
            with open(self.transforms_train) as f:
                n_train = len(json.load(f)['frames'])
            with open(self.transforms_test) as f:
                n_test = len(json.load(f)['frames'])
            
            print(f"  Train: {n_train} images")
            print(f"  Test: {n_test} images")
        else:
            print(f"⚠ No transforms_test.json found (will use train set)")
    
    def check_nerfstudio(self) -> bool:
        """Check if Nerfstudio is installed"""
        try:
            result = subprocess.run(['ns-train', '--help'],
                                  capture_output=True,
                                  text=True,
                                  timeout=5)
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
    
    def train(self):
        """Train Nerfacto model"""
        print("\n" + "="*70)
        print("TRAINING NERFACTO")
        print("="*70)
        
        # Check Nerfstudio
        if not self.check_nerfstudio():
            print("\n✗ Nerfstudio not installed!")
            print("\nInstallation:")
            print("  pip install nerfstudio")
            return None
        
        print(f"\n✓ Nerfstudio installed")
        print(f"\nConfiguration:")
        print(f"  Data: {self.data_dir}")
        print(f"  Output: {self.output_dir}")
        print(f"  Iterations: {self.max_num_iterations}")
        print(f"  Experiment: {self.experiment_name}")
        
        # Build command - using nerfstudio-data parser with explicit test split
        cmd = [
            'ns-train', 'nerfacto',
            '--data', str(self.data_dir),
            '--output-dir', str(self.output_dir),
            '--experiment-name', self.experiment_name,
            '--max-num-iterations', str(self.max_num_iterations),
            '--pipeline.model.background-color', 'white',
            '--vis', 'viewer+tensorboard',
            'nerfstudio-data',
            '--train-split-fraction', '0.0',  # Don't auto-split, use provided splits
        ]
        
        print(f"\nCommand:")
        print(f"  {' '.join(cmd)}")
        
        print(f"\n{'='*70}")
        print("TRAINING STARTED")
        print(f"{'='*70}")
        print("\nThis will take approximately 15-30 minutes...")
        print("Press Ctrl+C to stop training\n")
        
        start_time = time.time()
        
        try:
            subprocess.run(cmd, check=True)
            
            elapsed = time.time() - start_time
            print(f"\n{'='*70}")
            print("✓ TRAINING COMPLETE!")
            print(f"{'='*70}")
            print(f"Time elapsed: {elapsed/60:.1f} minutes")
            
            # Find the config file
            config_path = self.find_latest_config()
            
            if config_path:
                print(f"\nModel config: {config_path}")
                return config_path
            else:
                print("\n⚠ Could not find config file")
                return None
        
        except KeyboardInterrupt:
            print(f"\n\n⚠ Training interrupted by user")
            config_path = self.find_latest_config()
            if config_path:
                print(f"Partial model saved: {config_path}")
                return config_path
            return None
        
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Training failed: {e}")
            return None
    
    def find_latest_config(self):
        """Find the most recent config.yml"""
        if not self.output_dir.exists():
            return None
        
        configs = list(self.output_dir.rglob("config.yml"))
        if not configs:
            return None
        
        # Get most recent
        latest = max(configs, key=lambda p: p.stat().st_mtime)
        return latest
    
    def show_next_steps(self, config_path):
        """Show next steps after training"""
        print("\n" + "="*70)
        print("NEXT STEPS")
        print("="*70)
        
        print("\n1. Render test views:")
        print(f"   python 04_render_test.py --config {config_path}")
        
        print("\n2. View model interactively:")
        print(f"   ns-viewer --load-config {config_path}")
        
        print("\n3. Export mesh:")
        print(f"   python 05_export_mesh.py --config {config_path}")

def main():
    parser = argparse.ArgumentParser(
        description='Train Nerfacto model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic training
  python 03_train_nerfacto.py --data data/lego
  
  # Custom iterations and output
  python 03_train_nerfacto.py --data data/lego --iterations 50000 --output outputs/my_nerf
  
  # Quick test (fewer iterations)
  python 03_train_nerfacto.py --data data/lego --iterations 5000
        """
    )
    
    parser.add_argument('--data', type=str, required=True,
                       help='Data directory with transforms files')
    parser.add_argument('--output', type=str, default='outputs/nerfacto',
                       help='Output directory')
    parser.add_argument('--iterations', type=int, default=30000,
                       help='Maximum training iterations')
    parser.add_argument('--experiment-name', type=str,
                       help='Experiment name (default: data dir name)')
    
    args = parser.parse_args()
    
    try:
        trainer = NerfactoTrainer(
            args.data,
            args.output,
            args.iterations,
            args.experiment_name
        )
        
        config_path = trainer.train()
        
        if config_path:
            trainer.show_next_steps(config_path)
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
