#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Process F0 predictions with DTW whistle extraction

This script takes a CSV file with F0 predictions, filters by confidence,
and uses DTW functions to extract whistles from segments that have enough points.

Usage:
    python process_f0_with_dtw.py <f0_csv> <template_annotation> [options]
    python process_f0_with_dtw.py <f0_csv> <template_annotation> --audio_file <audio_file> --plot_spectrograms
"""

import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import librosa
import soundfile
from pathlib import Path
from tqdm import tqdm
import scipy.io as sio

# Import functions from dtw_variance module
from dtw_variance import (
    distance_wh_zones, 
    Extract_Whistles, 
    split_wh_zones,
    merge_consecutive_windows
)

def extract_recording_name(f0_csv_path):
    """
    Extract recording name from F0 CSV file path
    
    Parameters
    ----------
    f0_csv_path : str
        Path to the F0 CSV file
        
    Returns
    -------
    str
        Recording name extracted from the path
    """
    # Convert to Path object for easier manipulation
    path = Path(f0_csv_path)
    
    # Get the parent directory name (which should be the recording name)
    # Example: "/media/DOLPHIN1/new_extraction_dataset/start_2021/Exp_01_Apr_2021_0045am/whistle_f0_results.csv"
    # Recording name would be "Exp_01_Apr_2021_0045am"
    recording_name = path.parent.name
    
    return recording_name

def load_template_annotation(template_path):
    """
    Load template annotation from .mat file
    
    Parameters
    ----------
    template_path : str
        Path to the .mat file containing template annotation
        
    Returns
    -------
    tuple
        (annotation_freqs, annotation_times)
    """
    try:
        # Load the .mat file
        mat_data = sio.loadmat(template_path)
        
        # First, try the most common DolphinLab names
        if 'whf' in mat_data and 'wht' in mat_data:
            annotation_freqs = mat_data['whf'].flatten()
            annotation_times = mat_data['wht'].flatten()
        else:
            # Fallback to other possible names
            possible_freq_names = ['freqs', 'frequencies', 'f0', 'whistle_freqs', 'annotation_freqs']
            possible_time_names = ['times', 'time', 'whistle_times', 'annotation_times']
            annotation_freqs = None
            annotation_times = None
            for name in possible_freq_names:
                if name in mat_data:
                    annotation_freqs = mat_data[name].flatten()
                    break
            for name in possible_time_names:
                if name in mat_data:
                    annotation_times = mat_data[name].flatten()
                    break
            if annotation_freqs is None or annotation_times is None:
                raise ValueError(f"Could not find frequency/time data in {template_path}")
        print(f"Loaded template annotation: {len(annotation_freqs)} points")
        print(f"Frequency range: {annotation_freqs.min():.1f} - {annotation_freqs.max():.1f} Hz")
        print(f"Time range: {annotation_times.min():.3f} - {annotation_times.max():.3f} s")
        return annotation_freqs, annotation_times
    except Exception as e:
        print(f"Error loading template annotation: {e}")
        return None, None

def filter_and_segment_f0_data(df, confidence_threshold=0.05, min_points_per_segment=10, min_gap=0.1):
    """
    Filter F0 data by confidence and create segments
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with columns: time, f0, confidence, [segment_id]
    confidence_threshold : float
        Minimum confidence threshold
    min_points_per_segment : int
        Minimum number of points required for a segment
    min_gap : float
        Minimum time gap to consider segments as separate
        
    Returns
    -------
    list
        List of DataFrames, one for each segment
    """
    # Filter by confidence
    filtered_df = df[df['confidence'] >= confidence_threshold].copy()
    
    if len(filtered_df) == 0:
        print(f"No points with confidence >= {confidence_threshold}")
        return []
    
    print(f"Filtered data: {len(filtered_df)} points with confidence >= {confidence_threshold}")
    
    # Check if segment_id column exists
    if 'segment_id' in filtered_df.columns:
        # Group by segment_id
        segments = []
        for segment_id, group in filtered_df.groupby('segment_id'):
            if len(group) >= min_points_per_segment:
                segments.append(group.sort_values('time').reset_index(drop=True))
            else:
                print(f"Skipping segment {segment_id}: only {len(group)} points (minimum: {min_points_per_segment})")
        
        print(f"Created {len(segments)} segments from segment_id grouping")
        return segments
    
    else:
        # Create segments based on time gaps
        segments = []
        current_segment = []
        
        # Sort by time
        filtered_df = filtered_df.sort_values('time').reset_index(drop=True)
        
        for i, row in filtered_df.iterrows():
            if not current_segment:
                current_segment.append(row)
            else:
                # Check if gap is large enough to start new segment
                time_gap = row['time'] - current_segment[-1]['time']
                if time_gap > min_gap:
                    # Save current segment if it has enough points
                    if len(current_segment) >= min_points_per_segment:
                        segment_df = pd.DataFrame(current_segment)
                        segments.append(segment_df)
                    current_segment = [row]
                else:
                    current_segment.append(row)
        
        # Add the last segment
        if len(current_segment) >= min_points_per_segment:
            segment_df = pd.DataFrame(current_segment)
            segments.append(segment_df)
        
        print(f"Created {len(segments)} segments based on time gaps")
        return segments

def create_spectrogram_with_f0(audio_file, segment_df, output_file=None, nfft=1024, confidence_threshold=0.05):
    """
    Create spectrogram with F0 points overlaid (matching whistle_f0_estimation.py style)
    
    Parameters
    ----------
    audio_file : str
        Path to audio file
    segment_df : pandas.DataFrame
        DataFrame with time, f0, confidence columns
    output_file : str, optional
        Output file path for saving the plot
    nfft : int
        FFT window size for spectrogram
    confidence_threshold : float
        Confidence threshold for filtering F0 points
    """
    try:
        # Load audio
        sig, fs = librosa.load(audio_file, sr=None)
        
        # Get segment time range
        start_time = segment_df['time'].min()
        end_time = segment_df['time'].max()
        
        # Extract audio segment
        start_sample = int(start_time * fs)
        end_sample = int(end_time * fs)
        audio_segment = sig[start_sample:end_sample]
        
        # Extract F0 data
        time = segment_df['time'].values - start_time  # Relative time
        f0 = segment_df['f0'].values
        confidence = segment_df['confidence'].values
        
        # Apply confidence threshold
        mask = confidence > confidence_threshold
        
        if not mask.any():
            print(f'With the chosen confidence threshold {confidence_threshold}, no section was detected as voiced')
            return False
        
        # Create figure (matching whistle_f0_estimation.py style)
        plt.figure(figsize=(12, 8))
        
        # Create spectrogram (matching style)
        plt.specgram(audio_segment, Fs=fs, NFFT=nfft, noverlap=nfft-nfft//8, 
                    cmap='Greys', vmin=-150)
        
        # Overlay F0 contour (matching style)
        plt.scatter(time[mask], f0[mask], c=confidence[mask], s=10, 
                   cmap='Reds', alpha=0.8, zorder=5)
        
        # Set plot limits and labels (matching style)
        plt.xlim(0, len(audio_segment)/fs)
        plt.ylim(0, f0[mask].max() * 1.5 if mask.any() else 1000)
        
        plt.colorbar(label="Confidence")
        plt.xlabel('Time (sec)')
        plt.ylabel('Frequency (Hz)')
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"Spectrogram saved to: {output_file}")
        
        plt.close()
        return True
        
    except Exception as e:
        print(f"Failed to create the spectrogram figure: {e}")
        return False

def process_segment_with_dtw(segment_df, audio_file, annotation_freqs, annotation_times, 
                           annotation_name, output_dir, segment_id, recording_name, 
                           plot_spectrograms=False, distance_threshold=5000, confidence_threshold=0.05):
    """
    Process a single segment with DTW whistle extraction
    
    Parameters
    ----------
    segment_df : pandas.DataFrame
        DataFrame with time, f0, confidence columns
    audio_file : str
        Path to audio file (optional, only needed for spectrograms)
    annotation_freqs : numpy.ndarray
        Template annotation frequencies
    annotation_times : numpy.ndarray
        Template annotation times
    annotation_name : str
        Name of the annotation template
    output_dir : str
        Output directory
    segment_id : int
        Segment identifier
    recording_name : str
        Name of the recording (extracted from F0 CSV path)
    plot_spectrograms : bool
        Whether to create spectrogram plots
    distance_threshold : float
        Distance threshold for whistle detection
    confidence_threshold : float
        Confidence threshold for spectrogram plotting
        
    Returns
    -------
    dict
        Results dictionary with extracted whistles and statistics
    """
    print(f"\nProcessing segment {segment_id}...")
    
    # Extract time and frequency data
    times = segment_df['time'].values
    freqs = segment_df['f0'].values
    confidence = segment_df['confidence'].values
    
    # Compute DTW distances
    print("  Computing DTW distances...")
    try:
        distances, norm_distances = distance_wh_zones(
            times, freqs, annotation_freqs, annotation_times, 
            alphas=(0.5, 1.25), n_jobs=-1
        )
        
        # Extract whistles
        print("  Extracting whistles...")
        whistles, distance_vector, peaks = Extract_Whistles(
            distances, norm_distances, freqs, times, 
            annotation_times, annotation_freqs, annotation_name,
            threshold=distance_threshold, normalized=True, alpha=1.25
        )
        
        # Filter whistles by distance threshold
        filtered_whistles = []
        for whistle in whistles:
            if whistle['normalized distance'] <= distance_threshold:
                filtered_whistles.append(whistle)
        
        # Create spectrogram plot if requested
        if plot_spectrograms and audio_file:
            # Create one spectrogram per whistle
            for i, whistle in enumerate(filtered_whistles):
                whistle_id = i + 1
                spectrogram_file = os.path.join(output_dir, f'segment_{segment_id:03d}_whistle_{whistle_id:03d}_spectrogram.png')
                
                # Extract F0 data for this specific whistle
                whistle_start = whistle['onset']
                whistle_end = whistle['offset']
                whistle_mask = (segment_df['time'] >= whistle_start) & (segment_df['time'] <= whistle_end)
                whistle_df = segment_df[whistle_mask].copy()
                
                if len(whistle_df) > 0:
                    # Create spectrogram for this whistle
                    create_spectrogram_with_f0(audio_file, whistle_df, spectrogram_file, 
                                             confidence_threshold=confidence_threshold)
                    print(f"  Created spectrogram for whistle {whistle_id} ({whistle_start:.3f}s - {whistle_end:.3f}s)")
                else:
                    print(f"  Warning: No F0 data found for whistle {whistle_id}")
        elif plot_spectrograms and not audio_file:
            print("  Warning: Cannot create spectrogram - audio file not provided")
        
        # Create results dictionary
        results = {
            'segment_id': segment_id,
            'recording_name': recording_name,
            'num_points': len(segment_df),
            'time_range': (times.min(), times.max()),
            'freq_range': (freqs.min(), freqs.max()),
            'mean_confidence': confidence.mean(),
            'num_whistles': len(filtered_whistles),
            'whistles': filtered_whistles,
            'distances': distance_vector,
            'peaks': peaks,
            'annotation_name': annotation_name,
            'distance_threshold': distance_threshold
        }
        
        print(f"  Found {len(filtered_whistles)} whistles (distance <= {distance_threshold:.2e})")
        return results
        
    except Exception as e:
        print(f"  Error processing segment {segment_id}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Process F0 predictions with DTW whistle extraction')
    parser.add_argument('f0_csv', type=str, help='Path to CSV file with F0 predictions')
    parser.add_argument('template_annotation', type=str, help='Path to template annotation .mat file')
    parser.add_argument('--audio_file', type=str, default=None, 
                       help='Path to audio file (optional, only needed for spectrograms)')
    parser.add_argument('--output_dir', type=str, default='dtw_results',
                       help='Output directory for results')
    parser.add_argument('--confidence_threshold', type=float, default=0.05,
                       help='Confidence threshold for filtering (default: 0.05)')
    parser.add_argument('--min_points', type=int, default=10,
                       help='Minimum points per segment (default: 10)')
    parser.add_argument('--min_gap', type=float, default=0.1,
                       help='Minimum time gap for segment separation (default: 0.1s)')
    parser.add_argument('--plot_spectrograms', action='store_true',
                       help='Create spectrogram plots with F0 points (requires audio_file)')
    parser.add_argument('--nfft', type=int, default=1024,
                       help='FFT window size for spectrograms (default: 1024)')
    parser.add_argument('--distance_threshold', type=float, default=5000,
                       help='Distance threshold for whistle detection (default: 5000)')
    
    args = parser.parse_args()
    
    # Check if audio file is required for spectrograms
    if args.plot_spectrograms and not args.audio_file:
        print("Error: --plot_spectrograms requires --audio_file to be specified")
        return
    
    # Check input files
    if not os.path.exists(args.f0_csv):
        print(f"Error: F0 CSV file not found: {args.f0_csv}")
        return
    
    if args.audio_file and not os.path.exists(args.audio_file):
        print(f"Error: Audio file not found: {args.audio_file}")
        return
    
    if not os.path.exists(args.template_annotation):
        print(f"Error: Template annotation not found: {args.template_annotation}")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load template annotation
    print(f"Loading template annotation: {args.template_annotation}")
    annotation_freqs, annotation_times = load_template_annotation(args.template_annotation)
    
    if annotation_freqs is None:
        print("Failed to load template annotation")
        return
    
    # Load F0 data
    print(f"Loading F0 data: {args.f0_csv}")
    df = pd.read_csv(args.f0_csv)
    
    # Check required columns
    required_columns = ['time', 'f0', 'confidence']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Error: Missing required columns: {missing_columns}")
        return
    
    print(f"Loaded {len(df)} F0 predictions")
    
    # Extract recording name from F0 CSV path
    recording_name = extract_recording_name(args.f0_csv)
    print(f"Extracted recording name: {recording_name}")
    
    # Filter and segment data
    segments = filter_and_segment_f0_data(
        df, 
        confidence_threshold=args.confidence_threshold,
        min_points_per_segment=args.min_points,
        min_gap=args.min_gap
    )
    
    if not segments:
        print("No valid segments found")
        return
    
    # Process each segment
    all_results = []
    annotation_name = os.path.splitext(os.path.basename(args.template_annotation))[0]
    
    for i, segment_df in enumerate(tqdm(segments, desc="Processing segments")):
        segment_id = i + 1
        
        # Add segment_id if not present
        if 'segment_id' not in segment_df.columns:
            segment_df['segment_id'] = segment_id
        
        results = process_segment_with_dtw(
            segment_df, args.audio_file, annotation_freqs, annotation_times,
            annotation_name, args.output_dir, segment_id, recording_name, 
            args.plot_spectrograms, args.distance_threshold, args.confidence_threshold
        )
        
        if results:
            all_results.append(results)
    
    # Save results
    if all_results:
        # Create summary DataFrame
        summary_data = []
        for result in all_results:
            summary_data.append({
                'segment_id': result['segment_id'],
                'recording_name': result['recording_name'],
                'num_points': result['num_points'],
                'start_time': result['time_range'][0],
                'end_time': result['time_range'][1],
                'duration': result['time_range'][1] - result['time_range'][0],
                'freq_min': result['freq_range'][0],
                'freq_max': result['freq_range'][1],
                'mean_confidence': result['mean_confidence'],
                'num_whistles': result['num_whistles'],
                'annotation_name': result['annotation_name'],
                'distance_threshold': result['distance_threshold']
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = os.path.join(args.output_dir, 'segment_summary.csv')
        summary_df.to_csv(summary_file, index=False)
        print(f"\nSegment summary saved to: {summary_file}")
        
        # Save detailed results
        detailed_results = []
        for result in all_results:
            for i, whistle in enumerate(result['whistles']):
                detailed_results.append({
                    'segment_id': result['segment_id'],
                    'recording_name': result['recording_name'],
                    'whistle_id': i + 1,
                    'onset': whistle['onset'],
                    'offset': whistle['offset'],
                    'duration': whistle['offset'] - whistle['onset'],
                    'distance': whistle['distance'],
                    'normalized_distance': whistle['normalized distance'],
                    'annotation': whistle['annotation']
                })
        
        if detailed_results:
            detailed_df = pd.DataFrame(detailed_results)
            detailed_file = os.path.join(args.output_dir, 'whistle_extractions.csv')
            detailed_df.to_csv(detailed_file, index=False)
            print(f"Detailed whistle extractions saved to: {detailed_file}")
        
        # Print summary
        total_whistles = sum(result['num_whistles'] for result in all_results)
        print(f"\nProcessing complete!")
        print(f"Total segments processed: {len(all_results)}")
        print(f"Total whistles detected: {total_whistles}")
        print(f"Results saved to: {args.output_dir}")
        
    else:
        print("No results to save")

if __name__ == "__main__":
    main() 