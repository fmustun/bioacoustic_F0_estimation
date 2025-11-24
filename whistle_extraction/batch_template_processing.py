#!/usr/bin/env python3
"""
Batch Template Processing Script using YAML Configuration

This script processes F0 data against multiple template annotations
loaded from a YAML configuration file.

Usage:
    python batch_template_processing.py <f0_csv> [options]
"""

import os
import subprocess
import argparse
import yaml
import numpy as np
from tqdm import tqdm

def load_template_from_yaml(template_name, config_file='Template_annotations/templates_config.yaml'):
    """
    Load template data directly from YAML file
    
    Args:
        template_name (str): Name of the template to load
        config_file (str): Path to YAML config file
        
    Returns:
        tuple: (frequencies, times, threshold)
    """
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    if template_name not in config['templates']:
        raise ValueError(f'Template {template_name} not found in config')
    
    template = config['templates'][template_name]
    
    # Convert lists to numpy arrays
    frequencies = np.array(template['frequencies'])
    times = np.array(template['times'])
    threshold = template['threshold']
    
    return frequencies, times, threshold

def process_template(f0_csv, audio_file, template_name, output_base_dir, script_path, **kwargs):
    """
    Process a single template using YAML data
    
    Args:
        f0_csv (str): Path to F0 CSV file
        audio_file (str): Path to audio file (optional)
        template_name (str): Name of the template to process
        output_base_dir (str): Base directory for outputs
        script_path (str): Path to the DTW processing script
        **kwargs: Additional arguments to pass to the script
        
    Returns:
        bool: True if successful, False otherwise
    """
    # Load template data from YAML
    try:
        frequencies, times, threshold = load_template_from_yaml(template_name)
    except Exception as e:
        print(f"Error loading template {template_name}: {e}")
        return False
    
    # Create output directory
    output_dir = os.path.join(output_base_dir, f"{template_name}_results")
    
    # Build command
    cmd = [
        'python', script_path,
        f0_csv,
        '--template_name', template_name,
        '--output_dir', output_dir,
        '--distance_threshold', str(threshold)
    ]
    
    # Add audio file if provided
    if audio_file:
        cmd.extend(['--audio_file', audio_file])
    
    # Add optional arguments
    for key, value in kwargs.items():
        if value is not None:
            if isinstance(value, bool):
                if value:
                    cmd.append(f'--{key}')
            else:
                cmd.extend([f'--{key}', str(value)])
    
    try:
        print(f"Processing template: {template_name}")
        print(f"  Threshold: {threshold}")
        print(f"  Duration: {times.max() - times.min():.3f}s")
        print(f"  Frequency range: {frequencies.min():.1f} - {frequencies.max():.1f} Hz")
        print(f"  Output: {output_dir}")
        
        # Run the DTW processing script
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        print(f"  ✓ Successfully processed {template_name}")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Error processing {template_name}:")
        print(f"    Command: {' '.join(cmd)}")
        print(f"    Error: {e.stderr}")
        return False
    except Exception as e:
        print(f"  ✗ Unexpected error processing {template_name}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description='Batch process F0 data with multiple template annotations from YAML')
    parser.add_argument('f0_csv', type=str, help='Path to CSV file with F0 predictions')
    parser.add_argument('--audio_file', type=str, default=None,
                       help='Path to audio file (optional, only needed for spectrograms)')
    parser.add_argument('--config_file', type=str, default='Template_annotations/templates_config.yaml',
                       help='Path to YAML configuration file')
    parser.add_argument('--output_dir', type=str, default='batch_template_results',
                       help='Base output directory for results')
    parser.add_argument('--script_path', type=str, default='process_f0_with_dtw.py',
                       help='Path to the DTW processing script')
    parser.add_argument('--templates', type=str, nargs='+', default=None,
                       help='Specific templates to process (default: all)')
    
    # DTW processing arguments
    parser.add_argument('--confidence_threshold', type=float, default=0.05,
                       help='Confidence threshold for filtering (default: 0.05)')
    parser.add_argument('--min_points', type=int, default=10,
                       help='Minimum points per segment (default: 10)')
    parser.add_argument('--min_gap', type=float, default=0.1,
                       help='Minimum time gap for segment separation (default: 0.1s)')
    parser.add_argument('--plot_spectrograms', action='store_true',
                       help='Create spectrogram plots with F0 points')
    parser.add_argument('--nfft', type=int, default=1024,
                       help='FFT window size for spectrograms (default: 1024)')
    
    args = parser.parse_args()
    
    # Check if files exist
    if not os.path.exists(args.f0_csv):
        print(f"Error: F0 CSV file not found: {args.f0_csv}")
        return
    
    if args.audio_file and not os.path.exists(args.audio_file):
        print(f"Error: Audio file not found: {args.audio_file}")
        return
    
    if not os.path.exists(args.config_file):
        print(f"Error: Config file not found: {args.config_file}")
        return
    
    if not os.path.exists(args.script_path):
        print(f"Error: DTW script not found: {args.script_path}")
        return
    
    # Check if spectrograms are requested but no audio file
    if args.plot_spectrograms and not args.audio_file:
        print("Error: --plot_spectrograms requires --audio_file to be specified")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load configuration
    try:
        with open(args.config_file, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"Error loading config file: {e}")
        return
    
    # Get list of templates to process
    if args.templates:
        templates_to_process = args.templates
    else:
        templates_to_process = list(config['templates'].keys())
    
    # Filter templates that exist in config
    available_templates = [t for t in templates_to_process if t in config['templates']]
    missing_templates = [t for t in templates_to_process if t not in config['templates']]
    
    if missing_templates:
        print(f"Warning: Templates not found in config: {missing_templates}")
    
    if not available_templates:
        print("No valid templates to process")
        return
    
    print(f"Found {len(available_templates)} templates to process:")
    for template in available_templates:
        threshold = config['templates'][template]['threshold']
        duration = config['templates'][template]['duration']
        print(f"  - {template} (threshold: {threshold}, duration: {duration}s)")
    print()
    
    # Process each template
    successful = 0
    failed = 0
    
    for template_name in tqdm(available_templates, desc="Processing templates"):
        # Extract DTW processing arguments
        dtw_args = {
            'confidence_threshold': args.confidence_threshold,
            'min_points': args.min_points,
            'min_gap': args.min_gap,
            'plot_spectrograms': args.plot_spectrograms,
            'nfft': args.nfft
        }
        
        if process_template(args.f0_csv, args.audio_file, template_name, 
                          args.output_dir, args.script_path, **dtw_args):
            successful += 1
        else:
            failed += 1
        
        print()  # Add spacing between templates
    
    # Print summary
    print("=" * 50)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 50)
    print(f"Total templates: {len(available_templates)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {successful/len(available_templates)*100:.1f}%")
    print(f"Results saved to: {args.output_dir}")
    
    # List output directories
    if successful > 0:
        print("\nOutput directories:")
        for template_name in available_templates:
            output_dir = os.path.join(args.output_dir, f"{template_name}_results")
            if os.path.exists(output_dir):
                print(f"  - {output_dir}")

if __name__ == "__main__":
    main()
