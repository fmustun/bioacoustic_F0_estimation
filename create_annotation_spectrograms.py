#!/usr/bin/env python3
"""
Create spectrograms with annotations overlaid for all WAV files in a folder

This script takes a folder containing WAV files and their corresponding annotation CSV files,
creates spectrograms with annotations overlaid, and saves them to a new output folder.
"""

import matplotlib.pyplot as plt
import argparse
import pandas as pd
import numpy as np
import librosa
import soundfile
import os
import glob
from pathlib import Path
from tqdm import tqdm

def create_annotation_spectrogram(audio_file, annotation_file, output_file, nfft=1024, figsize=(12, 8)):
    """
    Create a spectrogram with annotations overlaid
    
    Args:
        audio_file (str): Path to the audio file
        annotation_file (str): Path to the annotation CSV file (columns: Time, Freq)
        output_file (str): Output file path for saving the plot
        nfft (int): Window size for spectrogram computation
        figsize (tuple): Figure size (width, height)
    """
    
    try:
        # Load audio file
        sig, fs = librosa.load(audio_file, sr=None)
        
        # Load annotations
        df = pd.read_csv(annotation_file)
        
        # Extract annotation data
        time_annot = df['Time'].values
        freq_annot = df['Freq'].values
        
        # Filter out zero frequency annotations (unvoiced)
        voiced_mask = freq_annot > 0
        time_voiced = time_annot[voiced_mask]
        freq_voiced = freq_annot[voiced_mask]
        
        # Create figure
        plt.figure(figsize=figsize)
        
        # Create spectrogram
        plt.specgram(sig, Fs=fs, NFFT=nfft, noverlap=nfft-nfft//8, cmap='inferno', vmin=-150)
        
        # Overlay annotations in blue
        if len(time_voiced) > 0:
            plt.scatter(time_voiced, freq_voiced, c='blue', s=20, alpha=0.8, label='Annotations', zorder=5)
            plt.legend()
        
        # Set plot limits and labels
        plt.xlim(0, len(sig)/fs)
        
        # Set frequency limits: default 2000-20000 Hz, adjust only if annotations are outside this range
        freq_min = 2000
        freq_max = 20000
        
        if len(freq_voiced) > 0:
            # Check if any annotations are outside the default range
            if freq_voiced.min() < freq_min:
                freq_min = max(0, freq_voiced.min() * 0.8)  # Extend down with some margin
            if freq_voiced.max() > freq_max:
                freq_max = freq_voiced.max() * 1.2  # Extend up with some margin
        
        plt.ylim(freq_min, freq_max)
        
        plt.xlabel('Time (sec)')
        plt.ylabel('Frequency (Hz)')
        plt.title(f'Annotations: {os.path.basename(audio_file)}')
        plt.tight_layout()
        
        # Save plot
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return True
        
    except Exception as e:
        print(f'Failed to create spectrogram for {audio_file}: {e}')
        plt.close()
        return False

def process_folder(input_folder, output_folder, nfft=1024, figsize=(12, 8)):
    """
    Process all WAV files and their annotation CSV files in a folder
    
    Args:
        input_folder (str): Path to the input folder containing WAV and CSV files
        output_folder (str): Path to the output folder for saving spectrograms
        nfft (int): Window size for spectrogram computation
        figsize (tuple): Figure size (width, height)
    """
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Find all WAV files
    wav_files = glob.glob(os.path.join(input_folder, "*.wav"))
    wav_files.extend(glob.glob(os.path.join(input_folder, "*.WAV")))
    
    if not wav_files:
        print(f"No WAV files found in {input_folder}")
        return
    
    print(f"Found {len(wav_files)} WAV files")
    
    # Process each WAV file
    successful = 0
    failed = 0
    
    for wav_file in tqdm(wav_files, desc="Creating spectrograms"):
        # Get the base name without extension
        base_name = os.path.splitext(os.path.basename(wav_file))[0]
        
        # Look for corresponding CSV file
        csv_file = os.path.join(input_folder, f"{base_name}.csv")
        
        if not os.path.exists(csv_file):
            print(f"Warning: No annotation file found for {wav_file}")
            failed += 1
            continue
        
        # Create output filename
        output_file = os.path.join(output_folder, f"{base_name}_annotated.png")
        
        # Create spectrogram with annotations
        if create_annotation_spectrogram(wav_file, csv_file, output_file, nfft, figsize):
            successful += 1
        else:
            failed += 1
    
    print(f"\nProcessing complete!")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output folder: {output_folder}")

def main():
    parser = argparse.ArgumentParser(description="Create spectrograms with annotations for all WAV files in a folder")
    parser.add_argument('input_folder', type=str, 
                       help="Path to the input folder containing WAV and CSV files")
    parser.add_argument('--output_folder', type=str, default=None,
                       help="Output folder for spectrograms (default: input_folder_spectrograms)")
    parser.add_argument('--nfft', type=int, default=1024,
                       help="Window size for spectrogram computation (default: 1024)")
    parser.add_argument('--figsize', type=str, default="12,8",
                       help="Figure size as 'width,height' (default: 12,8)")
    
    args = parser.parse_args()
    
    # Check if input folder exists
    if not os.path.isdir(args.input_folder):
        print(f"Error: Input folder not found: {args.input_folder}")
        return
    
    # Parse figure size
    try:
        figsize = tuple(map(int, args.figsize.split(',')))
    except:
        print("Error: Invalid figsize format. Use 'width,height' (e.g., '12,8')")
        return
    
    # Set output folder
    if args.output_folder is None:
        input_path = Path(args.input_folder)
        output_folder = str(input_path.parent / f"{input_path.name}_spectrograms")
    else:
        output_folder = args.output_folder
    
    print(f"Input folder: {args.input_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Figure size: {figsize}")
    print(f"NFFT: {args.nfft}")
    print()
    
    # Process the folder
    process_folder(args.input_folder, output_folder, args.nfft, figsize)

if __name__ == "__main__":
    main() 