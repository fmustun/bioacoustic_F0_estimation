# Whistle F0 Estimation Script

This script processes whistle detection CSVs, concatenates adjacent windows, uses the CREPE model to estimate F0, and saves results with spectrograms.

## Features

- **Whistle Segment Detection**: Automatically concatenates adjacent time windows to identify continuous whistle segments
- **F0 Estimation**: Uses the CREPE (Convolutional Representation for Pitch Estimation) model to estimate fundamental frequency
- **Multiple Output Formats**: Saves results as CSV files and creates spectrograms with F0 contours
- **Configurable Parameters**: Adjustable confidence thresholds, gap detection, and processing parameters
- **Summary Statistics**: Provides detailed statistics for each whistle segment

## Requirements

Install the required dependencies:

```bash
pip install torch torchcrepe librosa soundfile pandas numpy matplotlib tqdm
```

## Usage

### Basic Usage

```bash
python whistle_f0_estimation.py <whistle_csv> <audio_file>
```

### Example

```bash
python whistle_f0_estimation.py example_whistle_detection.csv example_audio_1.wav
```

### Advanced Usage

```bash
python whistle_f0_estimation.py example_whistle_detection.csv example_audio_1.wav \
    --model_path paper_experiments/crepe_weights/model_only-0_bottlenose_dolphins.pth \
    --output_dir my_results \
    --min_gap 0.2 \
    --confidence_threshold 0.15 \
    --padding 0.1
```

## Input Format

### Whistle Detection CSV

The CSV file should contain two columns with whistle segment boundaries:
- `initial_point`: Start time of each whistle segment (in seconds)
- `finish_point`: End time of each whistle segment (in seconds)

```csv
initial_point,finish_point
0.5,1.5
2.0,2.5
3.1,3.8
4.2,4.9
...
```

### Audio File

Supported audio formats: WAV, FLAC, MP3, OGG, and other formats supported by `librosa`.

## Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `whistle_csv` | str | - | Path to CSV file with whistle detections |
| `audio_file` | str | - | Path to audio file |
| `--model_path` | str | `paper_experiments/crepe_weights/model_only-0_bottlenose_dolphins.pth` | Path to CREPE model weights |
| `--output_dir` | str | `whistle_results` | Output directory for results |
| `--min_gap` | float | `0.1` | Minimum gap in seconds to consider windows as separate |
| `--padding` | float | `0.1` | Padding to add around segments in seconds |
| `--confidence_threshold` | float | `0.1` | Confidence threshold for F0 estimation |
| `--step` | float | `256/torchcrepe.SAMPLE_RATE` | Step size for F0 estimation in seconds |
| `--decoder` | str | `weighted_argmax` | CREPE decoder type (`argmax`, `weighted_argmax`, `viterbi`) |
| `--compress` | float | `1.0` | Compression factor for frequency scaling |
| `--nfft` | int | `1024` | FFT window size for spectrograms |
| `--no_spectrograms` | flag | - | Skip creating spectrograms |

## Output Files

The script creates the following files in the output directory:

### 1. `whistle_f0_results.csv`
Main results file containing:
- `time`: Timestamp (seconds)
- `f0`: Estimated fundamental frequency (Hz)
- `confidence`: CREPE confidence score
- `segment_id`: Identifier for the whistle segment
- `original_start`: Original segment start time
- `original_end`: Original segment end time

### 2. `segment_summary.csv`
Summary statistics for each whistle segment:
- `segment_id`: Segment identifier
- `start_time`: Segment start time
- `end_time`: Segment end time
- `duration`: Segment duration
- `total_frames`: Total number of F0 estimates
- `voiced_frames`: Number of frames above confidence threshold
- `mean_f0`: Average F0 for voiced frames
- `f0_range`: F0 range (min-max)
- `mean_confidence`: Average confidence score

### 3. `segment_XXX_spectrogram.png`
Spectrogram images for each whistle segment showing:
- Audio spectrogram (background)
- F0 contour overlaid (colored by confidence)
- Time and frequency axes
- Color bar showing confidence levels

## How It Works

1. **Segment Detection**: The script reads the whistle detection CSV and groups adjacent time points into continuous segments based on the `min_gap` parameter.

2. **Audio Extraction**: For each segment, it extracts the corresponding audio with optional padding.

3. **F0 Estimation**: Uses the CREPE model to estimate fundamental frequency at regular intervals within each segment.

4. **Post-processing**: Applies confidence thresholds and creates visualizations.

5. **Output Generation**: Saves results in CSV format and creates spectrograms with F0 contours.

## Example Output

```
Loading CREPE model from: paper_experiments/crepe_weights/model_only-0_bottlenose_dolphins.pth
With the current compression factor of 11.0, the model's F0 estimations range from 352.0Hz to 22000.0Hz
Loading whistle detections from: example_whistle_detection.csv
Found 15 whistle detection segments
Found 3 whistle segments
  Segment 1: 0.500s - 1.500s (duration: 1.000s)
  Segment 2: 2.000s - 2.500s (duration: 0.500s)
  Segment 3: 3.100s - 4.900s (duration: 1.800s)
Loading audio file: example_audio_1.wav
Processing segments: 100%|██████████| 3/3 [00:45<00:00, 15.2s/it]

F0 results saved to: whistle_results/whistle_f0_results.csv
Segment summary saved to: whistle_results/segment_summary.csv

Summary Statistics:
Total F0 estimates: 1250
Voiced frames (confidence > 0.1): 892
F0 range: 1200.5 - 8500.2 Hz
Mean F0: 3200.1 Hz
Mean confidence: 0.234

All results saved to: whistle_results
```

## Tips

1. **Model Selection**: Choose the appropriate CREPE model for your species:
   - `model_only-0_bottlenose_dolphins.pth` for bottlenose dolphins
   - `model_all.pth` for general use
   - Other species-specific models available in `paper_experiments/crepe_weights/`

2. **Gap Detection**: Adjust `min_gap` based on your whistle characteristics:
   - Smaller values (0.05-0.1s) for continuous whistles
   - Larger values (0.2-0.5s) for whistles with gaps

3. **Confidence Threshold**: Start with 0.1 and adjust based on results:
   - Lower values (0.05-0.1) for more sensitive detection
   - Higher values (0.2-0.3) for more reliable estimates

4. **Compression**: Use compression factors for frequency scaling:
   - `compress=0.5` to shift frequencies down by 2x
   - `compress=2.0` to shift frequencies up by 2x

## Troubleshooting

- **No segments found**: Check that your CSV file has the correct format and contains valid timestamps
- **Low confidence scores**: Try adjusting the confidence threshold or using a different CREPE model
- **Memory issues**: Reduce batch size or process shorter audio segments
- **Poor F0 estimates**: Check audio quality and consider using frequency compression

## Citation

If you use this script in your research, please cite the original CREPE paper:

```
Kim, J. W., Salamon, J., Li, P., & Bello, J. P. (2018). CREPE: A Convolutional Representation for Pitch Estimation. arXiv preprint arXiv:1802.06182.
``` 