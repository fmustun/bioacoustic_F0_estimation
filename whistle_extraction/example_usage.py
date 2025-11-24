#!/usr/bin/env python3
"""
Example usage of process_f0_with_dtw.py

This script demonstrates how to use the DTW-based whistle extraction
on F0 prediction data.
"""

import os
import subprocess
import sys

def run_example():
    """
    Run an example using the process_f0_with_dtw.py script
    """
    
    # Example paths (modify these to match your setup)
    f0_csv = "../example/example_audio_1_f0.csv"
    audio_file = "../example/example_audio_1.wav"
    template_annotation = "Template_annotations/NSW_9.mat"
    output_dir = "example_dtw_results"
    
    # Check if files exist
    if not os.path.exists(f0_csv):
        print(f"Error: F0 CSV file not found: {f0_csv}")
        print("Please modify the paths in this script to point to your files.")
        return
    
    if not os.path.exists(audio_file):
        print(f"Error: Audio file not found: {audio_file}")
        print("Please modify the paths in this script to point to your files.")
        return
    
    if not os.path.exists(template_annotation):
        print(f"Error: Template annotation not found: {template_annotation}")
        print("Please modify the paths in this script to point to your files.")
        return
    
    # Build command
    cmd = [
        sys.executable, "process_f0_with_dtw.py",
        f0_csv,
        template_annotation,
        "--output_dir", output_dir,
        "--confidence_threshold", "0.05",
        "--min_points", "10",
        "--min_gap", "0.1",
        "--distance_threshold", "0.2e6",
        "--audio_file", audio_file,
        "--plot_spectrograms"
    ]
    
    print("Running DTW whistle extraction...")
    print(f"Command: {' '.join(cmd)}")
    print()
    
    try:
        # Run the script
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        print("Script completed successfully!")
        print("Output:")
        print(result.stdout)
        
        if result.stderr:
            print("Warnings/Errors:")
            print(result.stderr)
            
    except subprocess.CalledProcessError as e:
        print(f"Script failed with error code {e.returncode}")
        print("Error output:")
        print(e.stderr)
        print("Standard output:")
        print(e.stdout)

def print_usage_instructions():
    """
    Print usage instructions for the script
    """
    print("=" * 60)
    print("DTW Whistle Extraction Script Usage")
    print("=" * 60)
    print()
    print("The process_f0_with_dtw.py script processes F0 prediction CSV files")
    print("and extracts whistles using Dynamic Time Warping (DTW) comparison")
    print("with template annotations.")
    print()
    print("Basic usage:")
    print("  python process_f0_with_dtw.py <f0_csv> <template_annotation>")
    print()
    print("With spectrograms:")
    print("  python process_f0_with_dtw.py <f0_csv> <template_annotation> --audio_file <audio_file> --plot_spectrograms")
    print()
    print("Required arguments:")
    print("  f0_csv              Path to CSV file with F0 predictions")
    print("                      (must contain: time, f0, confidence columns)")
    print("  template_annotation Path to .mat file with template annotation")
    print()
    print("Optional arguments:")
    print("  --audio_file FILE   Path to audio file (only needed for spectrograms)")
    print("  --output_dir DIR    Output directory (default: dtw_results)")
    print("  --confidence_threshold FLOAT")
    print("                      Confidence threshold for filtering (default: 0.05)")
    print("  --distance_threshold FLOAT")
    print("                      Distance threshold for whistle detection (default: 0.2e6)")
    print("  --min_points INT    Minimum points per segment (default: 10)")
    print("  --min_gap FLOAT     Minimum time gap for segments (default: 0.1s)")
    print("  --plot_spectrograms Create spectrogram plots with F0 points")
    print("  --nfft INT          FFT window size for spectrograms (default: 1024)")
    print()
    print("Example:")
    print("  python process_f0_with_dtw.py example_audio_1_f0.csv \\")
    print("       Template_annotations/NSW_9.mat \\")
    print("       --audio_file example_audio_1.wav --plot_spectrograms \\")
    print("       --output_dir results --distance_threshold 0.1e6")
    print()
    print("Output files:")
    print("  - segment_summary.csv: Summary of all processed segments")
    print("  - whistle_detections.csv: Detailed whistle detection results")
    print("  - segment_XXX_spectrogram.png: Spectrogram plots (if --plot_spectrograms)")
    print()

if __name__ == "__main__":
    print_usage_instructions()
    
    # Ask user if they want to run the example
    response = input("Do you want to run the example? (y/n): ").lower().strip()
    
    if response in ['y', 'yes']:
        run_example()
    else:
        print("Example skipped. You can run the script manually using the instructions above.") 