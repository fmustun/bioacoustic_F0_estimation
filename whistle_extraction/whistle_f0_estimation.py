#!/usr/bin/env python3
"""
Whistle F0 Estimation Script

This script processes whistle detection CSVs, concatenates adjacent windows,
uses the CREPE model to estimate F0, and saves results with spectrograms.

Usage:
    python whistle_f0_estimation.py <whistle_csv> <audio_file> [options]
"""

import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchcrepe
import librosa
import soundfile
import noisereduce as nr
from tqdm import tqdm
from pathlib import Path


def amplify_signal(signal, gain_db):
    """
    Amplify a signal by a given gain in dB
    
    Args:
        signal (np.array): Input signal
        gain_db (float): Gain in dB
    
    Returns:
        np.array: Amplified signal
    """
    gain = 10 ** (gain_db / 20)
    return signal * gain


def load_crepe_model(model_path, device='auto'):
    """
    Load the CREPE model from the specified path
    
    Args:
        model_path (str): Path to the CREPE model weights
        device (str): Device to use ('auto', 'cuda', or 'cpu')
    
    Returns:
        tuple: (model, device, batch_size)
    """
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    batch_size = 64 if device == 'cuda' else 1
    
    print(f"Loading CREPE model from: {model_path}")
    model = torchcrepe.Crepe('full').eval().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    
    return model, device, batch_size


def process_whistle_segments(df, min_gap=0.1):
    """
    Process whistle segments from CSV with initial_point and finish_point columns
    
    Args:
        df (pd.DataFrame): DataFrame with whistle detections
        min_gap (float): Minimum gap in seconds to consider windows as separate
    
    Returns:
        list: List of (start_time, end_time) tuples for whistle segments
    """
    if len(df) == 0:
        return []
    
    # Check for required columns
    if 'initial_point' not in df.columns or 'finish_point' not in df.columns:
        print("Error: CSV must contain 'initial_point' and 'finish_point' columns")
        return []
    
    # Sort by initial_point
    df = df.sort_values('initial_point').reset_index(drop=True)
    
    segments = []
    current_start = df.iloc[0]['initial_point']
    current_end = df.iloc[0]['finish_point']
    
    for i in range(1, len(df)):
        next_start = df.iloc[i]['initial_point']
        next_end = df.iloc[i]['finish_point']
        
        # If gap is larger than min_gap, end current segment and start new one
        if next_start - current_end > min_gap:
            segments.append((current_start, current_end))
            current_start = next_start
            current_end = next_end
        else:
            # Extend current segment
            current_end = max(current_end, next_end)
    
    # Add the last segment
    segments.append((current_start, current_end))
    
    print(f"Found {len(segments)} whistle segments")
    for i, (start, end) in enumerate(segments):
        print(f"  Segment {i+1}: {start:.3f}s - {end:.3f}s (duration: {end-start:.3f}s)")
    
    return segments


def extract_audio_segments(audio_file, segments, padding=0.1):
    """
    Extract audio segments from the audio file
    
    Args:
        audio_file (str): Path to the audio file
        segments (list): List of (start_time, end_time) tuples
        padding (float): Padding to add around each segment in seconds
    
    Returns:
        tuple: (segments_with_padding, sample_rate)
    """
    print(f"Loading audio file: {audio_file}")
    sig, fs = librosa.load(audio_file, sr=None)
    
    segments_with_padding = []
    for start, end in segments:
        # Add padding, but don't go beyond audio boundaries
        padded_start = max(0, start - padding)
        padded_end = min(len(sig) / fs, end + padding)
        
        # Convert to sample indices
        start_idx = int(padded_start * fs)
        end_idx = int(padded_end * fs)
        
        segments_with_padding.append({
            'start_time': padded_start,
            'end_time': padded_end,
            'start_idx': start_idx,
            'end_idx': end_idx,
            'original_start': start,
            'original_end': end
        })
    
    return segments_with_padding, fs


def estimate_f0_crepe(model, audio_segment, fs, device, batch_size, 
                     step=256/torchcrepe.SAMPLE_RATE, decoder=None,
                     compress=1.0, reduce_noise=False, gain_db=0.0):
    """
    Estimate F0 using CREPE model for a single audio segment
    
    Args:
        model: CREPE model
        audio_segment (np.array): Audio segment
        fs (int): Sample rate
        device (str): Device to use
        batch_size (int): Batch size for processing
        step (float): Step size in seconds
        decoder: Decoder function
        compress (float): Compression factor
        reduce_noise (bool): Whether to apply noise reduction
        gain_db (float): Gain in dB to apply to the signal
    
    Returns:
        tuple: (time, f0, confidence)
    """
    # Use default decoder if none provided
    if decoder is None:
        decoder = torchcrepe.decode.weighted_argmax
    
    # Apply noise reduction if requested
    if reduce_noise:
        audio_segment = nr.reduce_noise(y=audio_segment, sr=fs, stationary=True)
    
    # Apply amplification if gain is not zero
    if gain_db != 0.0:
        audio_segment = amplify_signal(audio_segment, gain_db)
    
    # Apply compression by resampling (exactly like predict.py)
    FS = int(torchcrepe.SAMPLE_RATE * compress)
    if compress != 1.0:
        audio_segment = librosa.resample(audio_segment, orig_sr=fs, target_sr=FS)
        fs = FS
    
    # Prepare for CREPE
    generator = torchcrepe.core.preprocess(
        torch.tensor(audio_segment).unsqueeze(0), 
        torchcrepe.SAMPLE_RATE,
        hop_length=int(step * compress * torchcrepe.SAMPLE_RATE), 
        batch_size=batch_size, 
        device=device
    )
    
    size = int(1 + len(audio_segment) // (step * compress * torchcrepe.SAMPLE_RATE)) // batch_size
    
    # Run inference
    with torch.inference_mode():
        preds = torch.vstack([
            model(frames).cpu() for frames in generator
        ]).T.unsqueeze(0)
        
        f0s = (torchcrepe.core.postprocess(preds, decoder=decoder) * compress).squeeze()
    
    confidence = preds.max(axis=1)[0].squeeze()
    
    # Calculate time array exactly like predict.py
    time = np.arange(0, len(audio_segment), int(step * compress * torchcrepe.SAMPLE_RATE)) / fs
    
    return time, f0s, confidence


def create_spectrogram_with_f0(audio_segment, fs, time, f0, confidence, 
                              threshold=0.1, nfft=1024, output_file=None):
    """
    Create a spectrogram with F0 contour overlaid
    
    Args:
        audio_segment (np.array): Audio segment
        fs (int): Sample rate
        time (np.array): Time points
        f0 (np.array): F0 values
        confidence (np.array): Confidence values
        threshold (float): Confidence threshold
        nfft (int): FFT window size
        output_file (str): Output file path
    
    Returns:
        bool: Success status
    """
    try:
        # Apply confidence threshold
        mask = confidence > threshold
        
        if not mask.any():
            print(f'With the chosen confidence threshold {threshold}, no section was detected as voiced')
            return False
        
        # Create figure
        plt.figure(figsize=(12, 8))
        
        # Create spectrogram
        plt.specgram(audio_segment, Fs=fs, NFFT=nfft, noverlap=nfft-nfft//8, 
                    cmap='Greys', vmin=-150)
        
        # Overlay F0 contour
        plt.scatter(time[mask], f0[mask], c=confidence[mask], s=10, 
                   cmap='Reds', alpha=0.8, zorder=5)
        
        # Set plot limits and labels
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
        print(f"Failed to create the spectrogram figure, but results are still saved in the .csv table")
        return False


def main():
    parser = argparse.ArgumentParser(description='Estimate F0 for whistle segments using CREPE')
    parser.add_argument('whistle_csv', type=str, help='Path to CSV file with whistle detections (must contain initial_point and finish_point columns)')
    parser.add_argument('audio_file', type=str, help='Path to audio file')
    parser.add_argument('--model_path', type=str, 
                       default='paper_experiments/crepe_weights/model_only-0_bottlenose_dolphins.pth',
                       help='Path to CREPE model weights')
    parser.add_argument('--output_dir', type=str, default='whistle_results',
                       help='Output directory for results')
    parser.add_argument('--min_gap', type=float, default=0.1,
                       help='Minimum gap in seconds to consider windows as separate')
    parser.add_argument('--padding', type=float, default=0.1,
                       help='Padding to add around segments in seconds')
    parser.add_argument('--confidence_threshold', type=float, default=0.1,
                       help='Confidence threshold for F0 estimation')
    parser.add_argument('--step', type=float, default=256/torchcrepe.SAMPLE_RATE,
                       help='Step size for F0 estimation in seconds')
    parser.add_argument('--decoder', choices=['argmax', 'weighted_argmax', 'viterbi'], 
                       default='weighted_argmax', help='CREPE decoder type')
    parser.add_argument('--compress', type=float, default=1.0,
                       help='Compression factor for frequency scaling')
    parser.add_argument('--nfft', type=int, default=1024,
                       help='FFT window size for spectrograms')
    parser.add_argument('--no_spectrograms', action='store_true',
                       help='Skip creating spectrograms')
    parser.add_argument('--reduce_noise', action='store_true',
                       help='Apply noise reduction to audio segments')
    parser.add_argument('--gain_db', type=float, default=0.0,
                       help='Gain in dB to apply to audio segments (positive for amplification, negative for attenuation)')
    
    args = parser.parse_args()
    
    # Check input files
    if not os.path.exists(args.whistle_csv):
        print(f"Error: Whistle CSV file not found: {args.whistle_csv}")
        return
    
    if not os.path.exists(args.audio_file):
        print(f"Error: Audio file not found: {args.audio_file}")
        return
    
    if not os.path.exists(args.model_path):
        print(f"Error: CREPE model not found: {args.model_path}")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load CREPE model
    model, device, batch_size = load_crepe_model(args.model_path)
    
    # Get the decoder function
    decoder_func = torchcrepe.decode.__dict__[args.decoder]
    
    # Print compression info (exactly like predict.py)
    print(f'With the current compression factor of {args.compress}, the model\'s F0 estimations range from {32*args.compress}Hz to {2000*args.compress}Hz')
    
    # Load whistle detection CSV
    print(f"Loading whistle detections from: {args.whistle_csv}")
    df = pd.read_csv(args.whistle_csv)
    
    # Check if required columns exist
    if 'initial_point' not in df.columns or 'finish_point' not in df.columns:
        print("Error: CSV must contain 'initial_point' and 'finish_point' columns")
        return
    
    print(f"Found {len(df)} whistle detection segments")
    
    # Process whistle segments
    segments = process_whistle_segments(df, min_gap=args.min_gap)
    
    if not segments:
        print("No whistle segments found")
        return
    
    # Extract audio segments
    segments_with_padding, fs = extract_audio_segments(args.audio_file, segments, args.padding)
    
    # Process each segment
    all_results = []
    
    for i, segment_info in enumerate(tqdm(segments_with_padding, desc="Processing segments")):
        print(f"\nProcessing segment {i+1}/{len(segments_with_padding)}")
        
        # Extract audio segment
        audio_segment = librosa.load(args.audio_file, sr=None, 
                                   offset=segment_info['start_time'], 
                                   duration=segment_info['end_time'] - segment_info['start_time'])[0]
        
        # Estimate F0
        time, f0, confidence = estimate_f0_crepe(
            model, audio_segment, fs, device, batch_size,
            step=args.step, decoder=decoder_func, compress=args.compress,
            reduce_noise=args.reduce_noise, gain_db=args.gain_db
        )
        
        # Ensure all arrays have the same length
        min_length = min(len(time), len(f0), len(confidence))
        time = time[:min_length]
        f0 = f0[:min_length]
        confidence = confidence[:min_length]
        
        # Adjust time to absolute time
        absolute_time = time + segment_info['start_time']
        
        # Create results DataFrame for this segment
        segment_df = pd.DataFrame({
            'time': absolute_time,
            'f0': f0,
            'confidence': confidence,
            'segment_id': i + 1,
            'original_start': segment_info['original_start'],
            'original_end': segment_info['original_end']
        })
        
        all_results.append(segment_df)
        
        # Create spectrogram if requested
        if not args.no_spectrograms:
            spectrogram_file = os.path.join(args.output_dir, f'segment_{i+1:03d}_spectrogram.png')
            create_spectrogram_with_f0(
                audio_segment, fs, time, f0, confidence,
                threshold=args.confidence_threshold, nfft=args.nfft,
                output_file=spectrogram_file
            )
    
    # Combine all results
    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)
        
        # Save combined results
        output_csv = os.path.join(args.output_dir, 'whistle_f0_results.csv')
        combined_df.to_csv(output_csv, index=False)
        print(f"\nF0 results saved to: {output_csv}")
        
        # Print summary statistics
        print("\nSummary Statistics:")
        print(f"Total F0 estimates: {len(combined_df)}")
        print(f"Voiced frames (confidence > {args.confidence_threshold}): {(combined_df['confidence'] > args.confidence_threshold).sum()}")
        if (combined_df['confidence'] > args.confidence_threshold).any():
            voiced_df = combined_df[combined_df['confidence'] > args.confidence_threshold]
            print(f"F0 range: {voiced_df['f0'].min():.1f} - {voiced_df['f0'].max():.1f} Hz")
            print(f"Mean F0: {voiced_df['f0'].mean():.1f} Hz")
            print(f"Mean confidence: {voiced_df['confidence'].mean():.3f}")
        
        # Save segment summary
        segment_summary = []
        for i, segment_info in enumerate(segments_with_padding):
            segment_df = combined_df[combined_df['segment_id'] == i + 1]
            if len(segment_df) > 0:
                voiced_segment = segment_df[segment_df['confidence'] > args.confidence_threshold]
                summary = {
                    'segment_id': i + 1,
                    'start_time': segment_info['original_start'],
                    'end_time': segment_info['original_end'],
                    'duration': segment_info['original_end'] - segment_info['original_start'],
                    'total_frames': len(segment_df),
                    'voiced_frames': len(voiced_segment),
                    'mean_f0': voiced_segment['f0'].mean() if len(voiced_segment) > 0 else np.nan,
                    'f0_range': f"{voiced_segment['f0'].min():.1f}-{voiced_segment['f0'].max():.1f}" if len(voiced_segment) > 0 else "N/A",
                    'mean_confidence': voiced_segment['confidence'].mean() if len(voiced_segment) > 0 else np.nan
                }
                segment_summary.append(summary)
        
        summary_df = pd.DataFrame(segment_summary)
        summary_csv = os.path.join(args.output_dir, 'segment_summary.csv')
        summary_df.to_csv(summary_csv, index=False)
        print(f"Segment summary saved to: {summary_csv}")
        
        print(f"\nAll results saved to: {args.output_dir}")
    else:
        print("No results to save")


if __name__ == "__main__":
    main() 