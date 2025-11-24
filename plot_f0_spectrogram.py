#!/usr/bin/env python3
"""
Plot F0 predictions on top of a spectrogram

This script takes a CSV file with F0 predictions and the corresponding audio file,
and creates a spectrogram plot with F0 predictions overlaid, using a confidence threshold.
"""

import matplotlib.pyplot as plt
import argparse
import pandas as pd
import numpy as np
import librosa
import soundfile

def plot_f0_on_spectrogram(audio_file, csv_file, confidence_threshold=0.1, nfft=1024, output_file=None):
    """
    Plot F0 predictions on top of a spectrogram
    
    Args:
        audio_file (str): Path to the audio file
        csv_file (str): Path to the CSV file with F0 predictions (columns: time, f0, confidence)
        confidence_threshold (float): Minimum confidence threshold for plotting F0 predictions
        nfft (int): Window size for spectrogram computation
        output_file (str): Output file path for saving the plot (optional)
    """
    
    # Load audio file
    print(f"Loading audio file: {audio_file}")
    sig, fs = librosa.load(audio_file, sr=None)
    
    # Load F0 predictions
    print(f"Loading F0 predictions: {csv_file}")
    df = pd.read_csv(csv_file)
    
    # Extract data from CSV
    time = df['time'].values
    f0s = df['f0'].values
    confidence = df['confidence'].values
    
    # Apply confidence threshold
    mask = confidence > confidence_threshold
    
    if not mask.any():
        print(f'With the chosen confidence threshold {confidence_threshold}, no section was detected as voiced')
        return
    
    try:
        # Create figure with dynamic width based on audio duration
        fig_width = max(6.4, 6.4 * time[-1] / 3)  # Minimum width of 6.4, scale with duration
        plt.figure(figsize=(fig_width, 4.8))
        
        # Create spectrogram (using the same parameters as in predict.py)
        plt.specgram(sig, Fs=fs, NFFT=nfft, noverlap=nfft-nfft//8, cmap='inferno', vmin=-150)
        
        # Overlay F0 predictions with confidence above threshold
        scatter = plt.scatter(time[mask], f0s[mask], c=confidence[mask], s=5, cmap='cool')
        
        # Set plot limits and labels
        plt.xlim(0, len(sig)/fs)
        plt.ylim(0, f0s[mask].max() * 1.5)
        plt.colorbar(scatter, label="Confidence")
        plt.xlabel('Time (sec)')
        plt.ylabel('Frequency (Hz)')
        plt.title(f'F0 Predictions (confidence > {confidence_threshold})')
        plt.tight_layout()
        
        # Save or show plot
        if output_file:
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"Plot saved to: {output_file}")
        else:
            # Default output filename based on CSV filename
            default_output = csv_file.rsplit('.', 1)[0] + '_plot.png'
            plt.savefig(default_output, dpi=150, bbox_inches='tight')
            print(f"Plot saved to: {default_output}")
        
        plt.show()
        
    except Exception as e:
        print(f'Failed to create the spectrogram figure: {e}')
        return
    
    finally:
        plt.close()
    
    # Print some statistics
    total_points = len(time)
    confident_points = mask.sum()
    print(f"\nStatistics:")
    print(f"Total F0 predictions: {total_points}")
    print(f"Confident predictions (> {confidence_threshold}): {confident_points} ({confident_points/total_points*100:.1f}%)")
    print(f"F0 range: {f0s[mask].min():.1f} - {f0s[mask].max():.1f} Hz")
    print(f"Audio duration: {len(sig)/fs:.2f} seconds")

def main():
    parser = argparse.ArgumentParser(description="Plot F0 predictions on top of a spectrogram")
    parser.add_argument('audio_file', type=str, help="Path to the audio file")
    parser.add_argument('csv_file', type=str, help="Path to the CSV file with F0 predictions")
    parser.add_argument('--threshold', type=float, default=0.1, 
                       help="Confidence threshold for plotting F0 predictions (default: 0.1)")
    parser.add_argument('--nfft', type=int, default=1024,
                       help="Window size for spectrogram computation (default: 1024)")
    parser.add_argument('--output', type=str, default=None,
                       help="Output file path for saving the plot (default: CSV_filename_plot.png)")
    
    args = parser.parse_args()
    
    # Check if files exist
    import os
    if not os.path.isfile(args.audio_file):
        print(f"Error: Audio file not found: {args.audio_file}")
        return
    
    if not os.path.isfile(args.csv_file):
        print(f"Error: CSV file not found: {args.csv_file}")
        return
    
    # Create the plot
    plot_f0_on_spectrogram(
        audio_file=args.audio_file,
        csv_file=args.csv_file,
        confidence_threshold=args.threshold,
        nfft=args.nfft,
        output_file=args.output
    )

if __name__ == "__main__":
    main() 