"""
Performance Metrics for Voice Cloning System
Evaluates audio quality, voice similarity, and system performance
"""

import os
import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine
import time
import json

ORIGINAL_DIR = "D://voice cloning//wavs"  
GENERATED_DIR = "D://voice cloning//generated"  
METRICS_DIR = "D://voice cloning//metrics"
os.makedirs(METRICS_DIR, exist_ok=True)

print("Voice Cloning Performance Metrics \n")

def calculate_snr(audio):
    """Signal-to-Noise Ratio (dB)"""
    # Remove DC offset
    audio = audio - np.mean(audio)
    
    # Signal power (energy of the signal)
    signal_power = np.sum(audio ** 2) / len(audio)
    
    # Estimate noise from quieter portions (bottom 10% of energy)
    frame_length = 512
    hop_length = 256
    frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
    frame_energy = np.sum(frames ** 2, axis=0)
    noise_threshold = np.percentile(frame_energy, 10)
    noise_frames = frames[:, frame_energy <= noise_threshold]
    
    if noise_frames.size == 0:
        noise_power = signal_power * 0.01  # Assume 1% noise if can't detect
    else:
        noise_power = np.sum(noise_frames ** 2) / noise_frames.size
    
    if noise_power < 1e-10:
        return float(40.0)  # Very clean signal
    
    snr = 10 * np.log10(signal_power / noise_power)
    return float(max(0.0, min(60.0, snr)))  # Clamp between 0-60 dB

def calculate_spectral_similarity(audio1, audio2):
    """Compare spectral features (0-1, higher is better)"""
    # Extract MFCC features
    mfcc1 = librosa.feature.mfcc(y=audio1, sr=16000, n_mfcc=20)
    mfcc2 = librosa.feature.mfcc(y=audio2, sr=16000, n_mfcc=20)
    
    # Average across time
    mfcc1_avg = np.mean(mfcc1, axis=1)
    mfcc2_avg = np.mean(mfcc2, axis=1)
    
    # Calculate cosine similarity
    similarity = 1 - cosine(mfcc1_avg, mfcc2_avg)
    return max(0, min(1, similarity))

def calculate_pitch_similarity(audio1, audio2, sr=16000):
    """Compare pitch characteristics"""
    pitch1, mag1 = librosa.piptrack(y=audio1, sr=sr)
    pitch2, mag2 = librosa.piptrack(y=audio2, sr=sr)
    
    # Get average pitch
    pitch1_values = pitch1[pitch1 > 0]
    pitch2_values = pitch2[pitch2 > 0]
    
    if len(pitch1_values) == 0 or len(pitch2_values) == 0:
        return 0.0, 0.0, 0.0
    
    avg_pitch1 = np.mean(pitch1_values)
    avg_pitch2 = np.mean(pitch2_values)
    
    # Calculate similarity
    pitch_diff = abs(avg_pitch1 - avg_pitch2) / max(avg_pitch1, avg_pitch2) * 100
    similarity = max(0, 100 - pitch_diff) / 100
    
    return similarity, avg_pitch1, avg_pitch2

def calculate_mos_estimate(audio):
    """
    Estimate Mean Opinion Score (MOS)
    Scale: 1 (bad) to 5 (excellent)
    """
    snr = calculate_snr(audio)
    dynamic_range = np.max(np.abs(audio)) - np.min(np.abs(audio))
    
    # Clipping detection
    clipping = np.sum(np.abs(audio) > 0.99) / len(audio) * 100
    
    # Energy
    energy = np.mean(audio ** 2)
    
    # Estimate MOS
    mos = 5.0
    
    # Penalize low SNR
    if snr < 20:
        mos -= (20 - snr) / 10
    
    # Penalize low dynamic range
    if dynamic_range < 0.1:
        mos -= 0.5
    
    # Penalize clipping
    if clipping > 1:
        mos -= clipping / 10
    
    # Penalize very low energy
    if energy < 0.001:
        mos -= 1.0
    
    return max(1.0, min(5.0, mos))

def analyze_single_audio(file_path, file_type="original"):
    """Analyze a single audio file"""
    try:
        audio, sr = librosa.load(file_path, sr=16000)
        
        metrics = {
            'file': os.path.basename(file_path),
            'type': file_type,
            'duration': float(len(audio) / sr),
            'sample_rate': int(sr),
            'snr': float(calculate_snr(audio)),
            'mos_estimate': float(calculate_mos_estimate(audio)),
            'energy': float(np.mean(audio ** 2)),
            'dynamic_range': float(np.max(np.abs(audio)) - np.min(np.abs(audio))),
            'zero_crossing_rate': float(np.mean(librosa.feature.zero_crossing_rate(audio)))
        }
        
        return metrics, audio
    
    except Exception as e:
        print(f"Error analyzing {file_path}: {e}")
        return None, None

def compare_voice_similarity(original_files, generated_files):
    """Compare similarity between original and generated voices"""
    
    print("\nCalculating Voice Similarity Metrics...")
    
    similarities = []
    pitch_similarities = []
    
    original_audios = []
    for i in range(1, min(6, 26)):  # Use first 5 originals
        file_path = os.path.join(original_files, f"{i}.wav")
        if os.path.exists(file_path):
            audio, _ = librosa.load(file_path, sr=16000)
            original_audios.append(audio)
    
    for gen_file in os.listdir(generated_files):
        if gen_file.endswith('.wav'):
            gen_path = os.path.join(generated_files, gen_file)
            gen_audio, _ = librosa.load(gen_path, sr=16000)
            
            for orig_audio in original_audios:
                spectral_sim = calculate_spectral_similarity(orig_audio, gen_audio)
                similarities.append(spectral_sim)
                
                pitch_sim, _, _ = calculate_pitch_similarity(orig_audio, gen_audio)
                pitch_similarities.append(pitch_sim)
    
    if len(similarities) > 0:
        avg_spectral = np.mean(similarities)
        avg_pitch = np.mean(pitch_similarities)
    else:
        avg_spectral = 0.0
        avg_pitch = 0.0
    
    return avg_spectral, avg_pitch

def generate_visualizations(original_dir, generated_dir):
    """Generate comparison visualizations"""
    
    print("\nGenerating Visualizations...")
    
    orig_file = os.path.join(original_dir, "1.wav")
    gen_files = [f for f in os.listdir(generated_dir) if f.endswith('.wav')]
    
    if not os.path.exists(orig_file) or len(gen_files) == 0:
        print("No files to visualize")
        return
    
    gen_file = os.path.join(generated_dir, gen_files[0])
    
    orig_audio, sr1 = librosa.load(orig_file, sr=16000)
    gen_audio, sr2 = librosa.load(gen_file, sr=16000)
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Waveform comparison
    axes[0, 0].plot(orig_audio[:sr1*2], alpha=0.7, label='Original')
    axes[0, 0].set_title('Original Waveform')
    axes[0, 0].set_xlabel('Samples')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(gen_audio[:sr2*2], alpha=0.7, label='Generated', color='orange')
    axes[0, 1].set_title('Generated Waveform')
    axes[0, 1].set_xlabel('Samples')
    axes[0, 1].set_ylabel('Amplitude')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Spectrogram comparison
    D_orig = librosa.amplitude_to_db(np.abs(librosa.stft(orig_audio)), ref=np.max)
    D_gen = librosa.amplitude_to_db(np.abs(librosa.stft(gen_audio)), ref=np.max)
    
    img1 = librosa.display.specshow(D_orig, sr=sr1, x_axis='time', y_axis='hz', ax=axes[1, 0])
    axes[1, 0].set_title('Original Spectrogram')
    plt.colorbar(img1, ax=axes[1, 0], format='%+2.0f dB')
    
    img2 = librosa.display.specshow(D_gen, sr=sr2, x_axis='time', y_axis='hz', ax=axes[1, 1])
    axes[1, 1].set_title('Generated Spectrogram')
    plt.colorbar(img2, ax=axes[1, 1], format='%+2.0f dB')
    
    plt.tight_layout()
    
    output_path = os.path.join(METRICS_DIR, "comparison_visualization.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization: {output_path}")
    plt.close()

def create_metrics_report(metrics_data):
    
    report_path = os.path.join(METRICS_DIR, "performance_report.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("VOICE CLONING SYSTEM - PERFORMANCE METRICS REPORT\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("SYSTEM PERFORMANCE\n")
        f.write("-" * 70 + "\n")
        f.write(f"Total Processing Time: {metrics_data['total_time']:.2f} seconds\n")
        f.write(f"Average Processing per File: {metrics_data['avg_time_per_file']:.2f} seconds\n")
        f.write(f"Files Processed: {metrics_data['files_processed']}\n\n")
        
        f.write("AUDIO QUALITY METRICS\n")
        f.write("-" * 70 + "\n")
        f.write(f"Average SNR (Signal-to-Noise Ratio): {metrics_data['avg_snr']:.2f} dB\n")
        f.write(f"Average MOS (Mean Opinion Score): {metrics_data['avg_mos']:.2f} / 5.0\n")
        f.write(f"Average Dynamic Range: {metrics_data['avg_dynamic_range']:.4f}\n")
        f.write(f"Average Energy: {metrics_data['avg_energy']:.6f}\n\n")
        
        f.write("VOICE SIMILARITY METRICS\n")
        f.write("-" * 70 + "\n")
        f.write(f"Spectral Similarity: {metrics_data['spectral_similarity']*100:.2f}%\n")
        f.write(f"Pitch Similarity: {metrics_data['pitch_similarity']*100:.2f}%\n")
        f.write(f"Overall Voice Match Score: {metrics_data['overall_score']*100:.2f}%\n\n")
        
        f.write("QUALITY ASSESSMENT\n")
        f.write("-" * 70 + "\n")
        if metrics_data['avg_mos'] >= 4.0:
            f.write("Status: EXCELLENT - High quality speech synthesis\n")
        elif metrics_data['avg_mos'] >= 3.5:
            f.write("Status: GOOD - Acceptable quality for most applications\n")
        elif metrics_data['avg_mos'] >= 3.0:
            f.write("Status: FAIR - Usable but may need improvement\n")
        else:
            f.write("Status: NEEDS IMPROVEMENT - Consider model fine-tuning\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("Report generated: " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        f.write("=" * 70 + "\n")
    
    print(f"Saved report: {report_path}")

if __name__ == "__main__":
    
    start_time = time.time()
    
    all_metrics = []
    
    print("\nAnalyzing Original Audio Files...")
    original_metrics = []
    for i in range(1, 26):
        file_path = os.path.join(ORIGINAL_DIR, f"{i}.wav")
        if os.path.exists(file_path):
            metrics, _ = analyze_single_audio(file_path, "original")
            if metrics:
                original_metrics.append(metrics)
                print(f"  ✅ {i}.wav - SNR: {metrics['snr']:.2f} dB, MOS: {metrics['mos_estimate']:.2f}")
    
    print("\nAnalyzing Generated Audio Files...")
    generated_metrics = []
    for file in os.listdir(GENERATED_DIR):
        if file.endswith('.wav'):
            file_path = os.path.join(GENERATED_DIR, file)
            metrics, _ = analyze_single_audio(file_path, "generated")
            if metrics:
                generated_metrics.append(metrics)
                print(f"  ✅ {file} - SNR: {metrics['snr']:.2f} dB, MOS: {metrics['mos_estimate']:.2f}")
    
    if len(generated_metrics) > 0:
        avg_snr = np.mean([m['snr'] for m in generated_metrics])
        avg_mos = np.mean([m['mos_estimate'] for m in generated_metrics])
        avg_energy = np.mean([m['energy'] for m in generated_metrics])
        avg_dynamic_range = np.mean([m['dynamic_range'] for m in generated_metrics])
    else:
        avg_snr = avg_mos = avg_energy = avg_dynamic_range = 0.0
    
    spectral_sim, pitch_sim = compare_voice_similarity(ORIGINAL_DIR, GENERATED_DIR)
    overall_score = (spectral_sim + pitch_sim) / 2
    
    generate_visualizations(ORIGINAL_DIR, GENERATED_DIR)
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / max(len(generated_metrics), 1)
    
    final_metrics = {
        'total_time': float(total_time),
        'avg_time_per_file': float(avg_time),
        'files_processed': int(len(generated_metrics)),
        'avg_snr': float(avg_snr),
        'avg_mos': float(avg_mos),
        'avg_energy': float(avg_energy),
        'avg_dynamic_range': float(avg_dynamic_range),
        'spectral_similarity': float(spectral_sim),
        'pitch_similarity': float(pitch_sim),
        'overall_score': float(overall_score)
    }
    
    json_path = os.path.join(METRICS_DIR, "metrics.json")
    with open(json_path, 'w') as f:
        json.dump(final_metrics, f, indent=4)
    print(f"\nSaved JSON metrics: {json_path}")
    
    create_metrics_report(final_metrics)
    
    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)
    print(f"Audio Quality (MOS): {avg_mos:.2f} / 5.0")
    print(f"Voice Similarity: {overall_score*100:.2f}%")
    print(f"Processing Speed: {avg_time:.2f}s per file")
    print(f"Files Analyzed: {len(original_metrics)} original, {len(generated_metrics)} generated")
    print("\nAll metrics saved to:", METRICS_DIR)
    print("=" * 60)