# DTW Whistle Extraction from F0 Predictions

This module provides a script to process F0 prediction CSV files and extract whistles using Dynamic Time Warping (DTW) comparison with template annotations.

## Overview

The `process_f0_with_dtw.py` script takes F0 prediction data (time, frequency, confidence) and compares it against template whistle annotations using DTW to identify and extract whistle segments.

## Features

- **Confidence Filtering**: Filters out low-confidence F0 predictions
- **Automatic Segmentation**: Groups F0 points into segments based on time gaps or segment IDs
- **DTW Comparison**: Uses Dynamic Time Warping to compare segments with template annotations
- **Whistle Extraction**: Extracts whistle boundaries and characteristics
- **Optional Visualization**: Creates spectrogram plots with F0 points overlaid
- **Comprehensive Output**: Generates summary statistics and detailed results

## Requirements

- Python 3.7+
- Required packages: `pandas`, `numpy`, `matplotlib`, `librosa`, `scipy`, `tqdm`, `fastdtw`, `joblib`
- Template annotation files (.mat format)

## Usage

### Basic Usage

```bash
python process_f0_with_dtw.py <f0_csv> <template_annotation>
```

### Example

```bash
python process_f0_with_dtw.py example_audio_1_f0.csv \
     Template_annotations/NSW_9.mat \
     --audio_file example_audio_1.wav --plot_spectrograms \
     --distance_threshold 0.1e6
```

### Command Line Arguments

#### Required Arguments
- `f0_csv`: Path to CSV file with F0 predictions (must contain: `time`, `f0`, `confidence` columns)
- `template_annotation`: Path to .mat file with template annotation

#### Optional Arguments
- `--audio_file FILE`: Path to audio file (only needed for spectrograms)
- `--output_dir DIR`: Output directory (default: `dtw_results`)
- `--confidence_threshold FLOAT`: Confidence threshold for filtering (default: 0.05)
- `--distance_threshold FLOAT`: Distance threshold for whistle detection (default: 0.2e6)
- `--min_points INT`: Minimum points per segment (default: 10)
- `--min_gap FLOAT`: Minimum time gap for segment separation (default: 0.1s)
- `--plot_spectrograms`: Create spectrogram plots with F0 points (requires audio_file)
- `--nfft INT`: FFT window size for spectrograms (default: 1024)

## Input Format

### F0 CSV File
The CSV file should contain the following columns:
- `time`: Time in seconds
- `f0`: Fundamental frequency in Hz
- `confidence`: Confidence score (0-1)
- `segment_id`: (Optional) Segment identifier for grouping

Example:
```csv
time,f0,confidence,segment_id
0.0,5452.19,0.00265,1
0.016,5706.82,0.00528,1
0.032,3771.78,0.05523,1
...
```

### Template Annotation
Template annotations should be in .mat format with frequency and time data. The script looks for common variable names:
- Frequency data: `freqs`, `frequencies`, `f0`, `whistle_freqs`, `annotation_freqs`
- Time data: `times`, `time`, `whistle_times`, `annotation_times`

## Output Files

### segment_summary.csv
Summary statistics for each processed segment:
- `segment_id`: Segment identifier
- `num_points`: Number of F0 points in segment
- `start_time`, `end_time`: Time range of segment
- `duration`: Segment duration
- `freq_min`, `freq_max`: Frequency range
- `mean_confidence`: Average confidence score
- `num_whistles`: Number of whistles detected
- `annotation_name`: Name of template annotation used

### whistle_detections.csv
Detailed results for each detected whistle:
- `segment_id`: Segment identifier
- `whistle_id`: Whistle identifier within segment
- `onset`, `offset`: Start and end times of whistle
- `duration`: Whistle duration
- `distance`: DTW distance to template
- `normalized_distance`: Distance normalized by length
- `annotation`: Template annotation name

### Spectrogram Plots (optional)
If `--plot_spectrograms` is used, creates PNG files:
- `segment_XXX_spectrogram.png`: Spectrogram with F0 points overlaid

## Processing Pipeline

1. **Load Data**: Load F0 CSV and template annotation
2. **Filter**: Remove points with confidence below threshold
3. **Segment**: Group points into segments based on time gaps or segment IDs
4. **DTW Analysis**: For each segment with sufficient points:
   - Compute DTW distances between segment and template
   - Extract whistle boundaries using peak detection
   - Calculate similarity metrics
5. **Output**: Save results and optionally create visualizations

## Example Workflow

```python
# Run the script without spectrograms
python process_f0_with_dtw.py \
    my_recording_f0.csv \
    Template_annotations/NSW_9.mat \
    --distance_threshold 0.1e6 \
    --output_dir my_results

# Run with spectrograms
python process_f0_with_dtw.py \
    my_recording_f0.csv \
    Template_annotations/NSW_9.mat \
    --audio_file my_recording.wav \
    --plot_spectrograms \
    --distance_threshold 0.1e6 \
    --output_dir my_results

# Check results
import pandas as pd
summary = pd.read_csv("my_results/segment_summary.csv")
detections = pd.read_csv("my_results/whistle_detections.csv")

print(f"Processed {len(summary)} segments")
print(f"Detected {len(detections)} whistles")
```

## Troubleshooting

### Common Issues

1. **"No points with confidence >= threshold"**
   - Lower the confidence threshold or check your F0 prediction quality

2. **"Could not find frequency/time data in template"**
   - Check that your .mat file contains the expected variable names
   - Use `scipy.io.loadmat()` to inspect the file structure

3. **"No valid segments found"**
   - Increase `--min_points` or lower `--min_gap`
   - Check that your F0 data has sufficient temporal continuity

4. **Import errors**
   - Ensure all required packages are installed
   - Check that you're running from the correct directory

### Performance Tips

- Use `--nfft 512` for faster spectrogram generation
- Process long recordings in smaller chunks
- Consider using parallel processing for large datasets

## Integration with Existing Workflow

This script can be integrated with the existing whistle detection pipeline:

1. Use `whistle_f0_estimation.py` to generate F0 predictions
2. Use `process_f0_with_dtw.py` to extract whistles using DTW
3. Compare results with manual annotations or other detection methods

## References

- Dynamic Time Warping (DTW) algorithm for time series comparison
- FastDTW implementation for efficient computation
- Template-based whistle detection for bioacoustic analysis 