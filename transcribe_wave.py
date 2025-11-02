import os
import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

# choose model: smaller for CPU
MODEL_NAME = "facebook/wav2vec2-base-960h"

# set torchaudio backend (requires pysoundfile + libsndfile)
torchaudio.set_audio_backend("soundfile")

wav_directory = r"D:/voice cloning/wavs"
output_file = os.path.join(wav_directory, "list.txt")
wav_files_range = range(1, 26)  # change end as needed

# load processor + model to CPU
print("Loading model (this downloads the model to TRANSFORMERS_CACHE)...")
processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)
model.to("cpu")
model.eval()

file_and_transcripts = []

for i in wav_files_range:
    wav_file = os.path.join(wav_directory, f"{i}.wav")
    if not os.path.exists(wav_file):
        print(f"[skip] File not found: {wav_file}")
        continue

    try:
        waveform, sr = torchaudio.load(wav_file)  # waveform shape: (channels, samples)
        # Convert to mono if multiple channels
        if waveform.ndim > 1 and waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        waveform = waveform.squeeze()  # shape: (samples,)
        # Resample only if needed
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
            waveform = resampler(waveform)
        # Prepare input
        input_values = processor(waveform.numpy(), sampling_rate=16000, return_tensors="pt").input_values  # (1, seq)
        with torch.no_grad():
            logits = model(input_values).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            transcript = processor.decode(predicted_ids[0])
        file_and_transcripts.append(f"/content/TTS-TT2/wavs/{i}.wav|{transcript}")
        print(f"[ok] {i}.wav -> {transcript[:80]}")
    except Exception as e:
        print(f"[error] processing {wav_file}: {repr(e)}")
        continue

# write results
with open(output_file, "w", encoding="utf-8") as f:
    for line in file_and_transcripts:
        f.write(f"{line}\n")

print(f"Done. Wrote {len(file_and_transcripts)} lines to {output_file}")
