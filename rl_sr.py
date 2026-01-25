#!/usr/bin/env python3
"""
RL-SR: Unified CLI for Drug Discovery Pipeline
Single command-line interface for all operations
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from examples.complete_research_pipeline import main as run_full_pipeline
from demo_backend import main as run_quick_demo
from demo_ensemble_dynamics import main as run_dynamics


def main():
    parser = argparse.ArgumentParser(
        description="RL-SR Drug Discovery System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s full              # Run complete research pipeline
  %(prog)s quick             # Quick 5-minute demo
  %(prog)s dynamics          # Analyze conformational dynamics
  %(prog)s screen --ligand dopamine  # Screen specific drug

For more information, see ARCHITECTURE.md
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Full pipeline
    full_parser = subparsers.add_parser('full', help='Run complete research pipeline (publication-ready)')
    
    # Quick demo
    quick_parser = subparsers.add_parser('quick', help='Quick demo (~90 seconds)')
    
    # Dynamics analysis
    dynamics_parser = subparsers.add_parser('dynamics', help='Analyze conformational dynamics')
    
    # Screen specific ligand
    screen_parser = subparsers.add_parser('screen', help='Screen specific drug')
    screen_parser.add_argument('--ligand', type=str, required=True,
                              help='Ligand name (fasudil, dopamine, curcumin, ibuprofen)')
    screen_parser.add_argument('--timesteps', type=int, default=5000,
                              help='Training timesteps (default: 5000)')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    print("="*80)
    print("RL-SR DRUG DISCOVERY SYSTEM")
    print("="*80)
    
    if args.command == 'full':
        print("\n🚀 Running FULL research pipeline...")
        print("   Expected time: ~25 seconds")
        print("   Output: Figures + JSON results\n")
        run_full_pipeline()
        
    elif args.command == 'quick':
        print("\n⚡ Running QUICK demo...")
        print("   Expected time: ~90 seconds")
        print("   Output: Binding affinity\n")
        run_quick_demo()
        
    elif args.command == 'dynamics':
        print("\n🔬 Analyzing conformational dynamics...")
        print("   Expected time: ~2 minutes")
        print("   Output: Conformer analysis\n")
        run_dynamics()
        
    elif args.command == 'screen':
        print(f"\n🎯 Screening ligand: {args.ligand}")
        print(f"   Timesteps: {args.timesteps}")
        print("   (Custom screening not yet implemented - use 'quick' or 'full')")
        
    print("\n" + "="*80)
    print("✅ COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
