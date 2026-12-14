#!/usr/bin/env python3
"""
Estimate F0 for a single audio file that is already a whistle clip (no detection CSV).

Uses the same CREPE pipeline as whistle_f0_estimation.py with settings aligned to
batch_whistle_f0_processing defaults (no segment padding/gap logic, no spectrograms).

Usage:
    python whistle_f0_from_audio.py <audio_file> [--output_csv PATH] [options]
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import librosa
import torchcrepe

# Allow importing sibling module when run as a script
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from whistle_f0_estimation import load_crepe_model, estimate_f0_crepe


def main():
    parser = argparse.ArgumentParser(
        description="Estimate F0 for a full whistle audio file using CREPE (no CSV input)"
    )
    parser.add_argument("audio_file", type=str, help="Path to audio file (whistle clip)")
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Output CSV path (default: <audio_stem>_f0.csv next to the audio file)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="paper_experiments/crepe_weights/model_only-0_bottlenose_dolphins.pth",
        help="Path to CREPE model weights",
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.05,
        help="Confidence threshold for summary statistics (all frames are still saved)",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.005,
        help="Step size for F0 estimation in seconds",
    )
    parser.add_argument(
        "--decoder",
        choices=["argmax", "weighted_argmax", "viterbi"],
        default="weighted_argmax",
        help="CREPE decoder type",
    )
    parser.add_argument(
        "--compress",
        type=float,
        default=20.0,
        help="Compression factor for frequency scaling",
    )
    parser.add_argument(
        "--no_reduce_noise",
        action="store_true",
        help="Disable noise reduction (default: noise reduction on, as in batch pipeline)",
    )
    parser.add_argument(
        "--gain_db",
        type=float,
        default=0.0,
        help="Gain in dB applied before CREPE (0 = no change)",
    )

    args = parser.parse_args()

    reduce_noise = not args.no_reduce_noise

    if not os.path.isfile(args.audio_file):
        print(f"Error: Audio file not found: {args.audio_file}")
        return 1

    if not os.path.isfile(args.model_path):
        print(f"Error: CREPE model not found: {args.model_path}")
        return 1

    audio_path = Path(args.audio_file).resolve()
    if args.output_csv:
        output_csv = Path(args.output_csv).resolve()
    else:
        output_csv = audio_path.with_name(f"{audio_path.stem}_f0.csv")

    print(f"Loading audio: {audio_path}")
    audio_segment, fs = librosa.load(str(audio_path), sr=None)

    model, device, batch_size = load_crepe_model(args.model_path)
    decoder_func = torchcrepe.decode.__dict__[args.decoder]

    print(
        f"With compression {args.compress}, effective F0 range is "
        f"{32 * args.compress:.0f} Hz to {2000 * args.compress:.0f} Hz"
    )

    time, f0, confidence = estimate_f0_crepe(
        model,
        audio_segment,
        fs,
        device,
        batch_size,
        step=args.step,
        decoder=decoder_func,
        compress=args.compress,
        reduce_noise=reduce_noise,
        gain_db=args.gain_db,
    )

    min_length = min(len(time), len(f0), len(confidence))
    time = time[:min_length]
    f0 = f0[:min_length]
    confidence = confidence[:min_length]

    out_df = pd.DataFrame({"time": time, "f0": f0, "confidence": confidence})
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"F0 results saved to: {output_csv}")

    thr = args.confidence_threshold
    voiced = out_df["confidence"] > thr
    print("\nSummary:")
    print(f"  Duration: {len(audio_segment) / fs:.3f} s, frames: {len(out_df)}")
    print(f"  Voiced frames (confidence > {thr}): {voiced.sum()}")
    if voiced.any():
        v = out_df[voiced]
        print(f"  F0 range: {v['f0'].min():.1f} – {v['f0'].max():.1f} Hz")
        print(f"  Mean F0: {v['f0'].mean():.1f} Hz")
        print(f"  Mean confidence: {v['confidence'].mean():.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
