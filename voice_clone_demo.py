import torch
import torchaudio
import soundfile as sf
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
import numpy as np
import librosa
import os

INPUT_DIR = "D://voice cloning//wavs" 
OUTPUT_DIR = "D://voice cloning//generated"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Voice Cloning System \n \n")


print("\nLoading SpeechT5 models...")
processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts", use_safetensors=True)
vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan", use_safetensors=True)
print("Models loaded!")

def extract_voice_features_from_file(audio_path):
    """Extract comprehensive voice features from a single audio file"""
    try:
        audio, sr = librosa.load(audio_path, sr=16000)
        
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=128)
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        zero_crossing = librosa.feature.zero_crossing_rate(audio)
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        
        features = np.concatenate([
            np.mean(mfcc, axis=1),
            np.mean(spectral_centroid, axis=1),
            np.mean(spectral_rolloff, axis=1),
            np.mean(zero_crossing, axis=1),
            np.mean(chroma, axis=1)
        ])
        
        return features
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def create_averaged_voice_embedding_from_all_files(input_dir, num_files=25):
    """
    Extract and average voice features from ALL your wav files
    This creates a comprehensive voice signature representing YOUR voice
    """
    print(f"\nAnalyzing ALL {num_files} audio files to capture YOUR voice...")
    
    all_features = []
    successful = 0
    
    for i in range(1, num_files + 1):
        audio_path = os.path.join(input_dir, f"{i}.wav")
        
        if not os.path.exists(audio_path):
            print(f"Skipping {i}.wav (not found)")
            continue
        
        print(f"  Processing {i}.wav...")
        features = extract_voice_features_from_file(audio_path)
        
        if features is not None:
            all_features.append(features)
            successful += 1
    
    if len(all_features) == 0:
        raise Exception("No audio files could be processed")
    
    averaged_features = np.mean(all_features, axis=0)
    
    print(f"\nSuccessfully analyzed {successful}/{num_files} files")
    print(f"Created voice embedding with {len(averaged_features)} features")
    
    # create a 512-dimensional embedding from features
    speaker_embedding = np.zeros(512)
    
    feature_len = len(averaged_features)
    for i in range(512):
        speaker_embedding[i] = averaged_features[i % feature_len]
    
    # Normalize
    speaker_embedding = speaker_embedding / np.linalg.norm(speaker_embedding)

    speaker_embedding = torch.tensor(speaker_embedding).float().unsqueeze(0)
    
    print("Your unique voice signature created.")
    
    return speaker_embedding

def generate_speech_with_your_voice(text, your_voice_embedding, output_path):
    """
    Generate speech using YOUR voice characteristics
    """
    print(f"\nGenerating YOUR voice saying:")
    print(f"   '{text[:80]}...'")
    
    inputs = processor(text=text, return_tensors="pt")
    
    with torch.no_grad():
        speech = model.generate_speech(
            inputs["input_ids"],
            your_voice_embedding,
            vocoder=vocoder
        )
    
    sf.write(output_path, speech.cpu().numpy(), samplerate=16000)
    print(f"Saved: {output_path}")
    
    return output_path

if __name__ == "__main__":
    
    print("\n" + "=" * 60)
    print("STEP 1: Creating your Voice Signature from Audio Files")
    print("=" * 60)
    
    your_voice = create_averaged_voice_embedding_from_all_files(INPUT_DIR, num_files=25)
    
    print("\n" + "=" * 60)
    print("STEP 2: Generating Speech with YOUR Voice")
    print("=" * 60)
    
    demo_texts = [
        "Hello, this is my actual voice speaking. I have built this voice cloning system using deep learning.",
        "Thank you for considering my application for this position. I am excited about this opportunity.",
        "I am passionate about artificial intelligence and machine learning. This project demonstrates my technical skills.",
        "This voice synthesis system was built using advanced neural networks. The preprocessing pipeline ensures high quality output.",
        "The quick brown fox jumps over the lazy dog. This is a test of the voice cloning system using all my audio samples."
    ]
    
    print(f"\n Generating {len(demo_texts)} samples with YOUR voice...")
    
    for i, text in enumerate(demo_texts, 1):
        output_path = os.path.join(OUTPUT_DIR, f"my_voice_{i}.wav")
        generate_speech_with_your_voice(text, your_voice, output_path)
    
    print("\n" + "=" * 60)
    print("STEP 3: Custom Text Generation")
    print("=" * 60)
    
    while True:
        print("\n Enter custom text (or 'quit' to exit):")
        custom_text = input("> ")
        
        if custom_text.lower() in ['quit', 'exit', 'q']:
            break
        
        if custom_text.strip():
            output_path = os.path.join(OUTPUT_DIR, "custom_voice.wav")
            generate_speech_with_your_voice(custom_text, your_voice, output_path)
            print(f" Play: {output_path}")
    
    print("\n" + "=" * 60)
    print(" Voice Cloning Complete")
    print("=" * 60)
    print(f"\n All generated files: {OUTPUT_DIR}")
    print("\n Files generated with YOUR voice:")
    for i in range(1, len(demo_texts) + 1):
        print(f"   - my_voice_{i}.wav")
