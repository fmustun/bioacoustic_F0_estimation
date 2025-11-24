#!/usr/bin/env python3
"""
Batch Whistle F0 Processing Script

This script processes all recordings in the 2021_analysed folder,
running whistle F0 estimation on each one and creating organized output folders.

Usage:
    python batch_whistle_f0_processing.py [options]
"""

import os
import subprocess
import argparse
import glob
from pathlib import Path
from tqdm import tqdm


def find_audio_file(csv_filename, audio_base_dir):
    """
    Find the audio file based on CSV filename
    
    Args:
        csv_filename (str): Name of the CSV file (e.g., "Exp_01_Mar_2021_1145am.wav_predictions.csv")
        audio_base_dir (str): Base directory containing audio files
    
    Returns:
        str or None: Path to the audio file, or None if not found
    """
    # Remove "_predictions.csv" from the CSV filename to get the audio filename
    if csv_filename.endswith('_predictions.csv'):
        audio_filename = csv_filename[:-len('_predictions.csv')]
    else:
        # If it doesn't end with "_predictions.csv", try to find the audio file directly
        audio_filename = csv_filename.replace('.csv', '')
    
    # Check if the audio filename already has an extension
    if any(audio_filename.endswith(ext) for ext in ['.wav', '.flac', '.mp3', '.m4a', '.aac']):
        # Audio filename already has extension, use it directly
        audio_path = os.path.join(audio_base_dir, audio_filename)
        if os.path.exists(audio_path):
            return audio_path
    else:
        # Audio filename doesn't have extension, try adding common extensions
        audio_extensions = ['.wav', '.flac', '.mp3', '.m4a', '.aac']
        for ext in audio_extensions:
            audio_path = os.path.join(audio_base_dir, audio_filename + ext)
            if os.path.exists(audio_path):
                return audio_path
    
    return None


def find_csv_file(recording_folder):
    """
    Find the CSV file with whistle predictions in a recording folder
    
    Args:
        recording_folder (str): Path to the recording folder
    
    Returns:
        str or None: Path to the CSV file, or None if not found
    """
    # Look for CSV files that might contain whistle predictions
    csv_files = glob.glob(os.path.join(recording_folder, "*.csv"))
    
    # Prefer files with "predictions" in the name
    for csv_file in csv_files:
        if "predictions" in os.path.basename(csv_file).lower():
            return csv_file
    
    # If no predictions file found, return the first CSV file
    if csv_files:
        return csv_files[0]
    
    return None


def process_recording(recording_folder, output_base_dir, whistle_script_path, audio_base_dir, **kwargs):
    """
    Process a single recording folder
    
    Args:
        recording_folder (str): Path to the recording folder
        output_base_dir (str): Base directory for outputs
        whistle_script_path (str): Path to the whistle_f0_estimation.py script
        audio_base_dir (str): Base directory containing audio files
        **kwargs: Additional arguments to pass to the whistle script
    
    Returns:
        bool: True if successful, False otherwise
    """
    recording_name = os.path.basename(recording_folder)
    
    # Find CSV file
    csv_file = find_csv_file(recording_folder)
    
    if not csv_file:
        print(f"  Warning: No CSV file found in {recording_name}")
        return False
    
    # Find audio file based on CSV filename
    csv_filename = os.path.basename(csv_file)
    audio_file = find_audio_file(csv_filename, audio_base_dir)
    
    if not audio_file:
        print(f"  Warning: No audio file found for {csv_filename} in {audio_base_dir}")
        return False
    
    # Create output directory
    output_dir = os.path.join(output_base_dir, recording_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Build command
    cmd = [
        'python', whistle_script_path,
        csv_file,
        audio_file,
        '--output_dir', output_dir
    ]
    
    # Add optional arguments
    for key, value in kwargs.items():
        if value is not None:
            if isinstance(value, bool):
                if value:
                    cmd.append(f'--{key}')
            else:
                cmd.extend([f'--{key}', str(value)])
    
    try:
        print(f"  Processing {recording_name}...")
        print(f"    Audio: {os.path.basename(audio_file)}")
        print(f"    CSV: {os.path.basename(csv_file)}")
        print(f"    Output: {output_dir}")
        
        # Run the whistle F0 estimation script
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        print(f"  ✓ Successfully processed {recording_name}")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Error processing {recording_name}:")
        print(f"    Command: {' '.join(cmd)}")
        print(f"    Error: {e.stderr}")
        return False
    except Exception as e:
        print(f"  ✗ Unexpected error processing {recording_name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Batch process whistle F0 estimation for multiple recordings')
    parser.add_argument('--input_dir', type=str, 
                       default='/media/DOLPHIN/Analyses_alexis/2021_analysed',
                       help='Input directory containing recording folders')
    parser.add_argument('--output_dir', type=str,
                       default='/media/DOLPHIN1/new_extraction_dataset/start_2021',
                       help='Output directory for results')
    parser.add_argument('--audio_dir', type=str,
                       default='/media/zfnews31/Dolphins/Sound/2021',
                       help='Directory containing audio files')
    parser.add_argument('--whistle_script', type=str,
                       default='whistle_f0_estimation.py',
                       help='Path to the whistle_f0_estimation.py script')
    
    args = parser.parse_args()
    
    # Check if input directory exists
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory not found: {args.input_dir}")
        return
    
    # Check if audio directory exists
    if not os.path.exists(args.audio_dir):
        print(f"Error: Audio directory not found: {args.audio_dir}")
        return
    
    # Check if whistle script exists
    if not os.path.exists(args.whistle_script):
        print(f"Error: Whistle script not found: {args.whistle_script}")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Get all subdirectories in the input directory
    recording_folders = []
    for item in os.listdir(args.input_dir):
        item_path = os.path.join(args.input_dir, item)
        if os.path.isdir(item_path):
            recording_folders.append(item_path)
    
    if not recording_folders:
        print(f"No recording folders found in {args.input_dir}")
        return
    
    print(f"Found {len(recording_folders)} recording folders to process")
    print(f"Input directory: {args.input_dir}")
    print(f"Audio directory: {args.audio_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Whistle script: {args.whistle_script}")
    print()
    
    # Process each recording
    successful = 0
    failed = 0
    
    for recording_folder in tqdm(recording_folders, desc="Processing recordings"):
        # Hardcoded arguments for whistle_f0_estimation.py
        kwargs = {
            'model_path': 'paper_experiments/crepe_weights/model_only-0_bottlenose_dolphins.pth',
            'min_gap': 0.1,
            'padding': 0.1,
            'confidence_threshold': 0.05,
            'step': 0.005,
            'decoder': 'weighted_argmax',
            'compress': 20.0,
            'nfft': 1024,
            'no_spectrograms': False,
            'reduce_noise': True,
            'gain_db': 0.0
        }
        
        if process_recording(recording_folder, args.output_dir, args.whistle_script, args.audio_dir, **kwargs):
            successful += 1
        else:
            failed += 1
        
        print()  # Add spacing between recordings
    
    # Print summary
    print("=" * 50)
    print("PROCESSING SUMMARY")
    print("=" * 50)
    print(f"Total recordings: {len(recording_folders)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {successful/len(recording_folders)*100:.1f}%")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main() 