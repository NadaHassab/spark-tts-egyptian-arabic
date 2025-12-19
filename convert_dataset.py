import os
import json
from datasets import load_dataset
import soundfile as sf
import pandas as pd
from tqdm import tqdm

def convert_to_ljspeech_format():
    # Load the dataset
    ds = load_dataset("MightyStudent/Egyptian-ASR-MGB-3")
    
    # Create output directories
    os.makedirs("LJSpeech-1.1/wavs", exist_ok=True)
    
    # Prepare metadata
    metadata = []
    
    # Process each example
    for idx, example in enumerate(tqdm(ds['train'])):
        # Save audio file
        audio_path = f"LJSpeech-1.1/wavs/{idx:06d}.wav"
        sf.write(audio_path, example['audio']['array'], example['audio']['sampling_rate'])
        
        # Add to metadata
        metadata.append({
            'ID': f"{idx:06d}",
            'Transcription': example['sentence'],
            'Normalized_Transcription': example['sentence'],  # You might want to add normalization here
            'WAV_Length': len(example['audio']['array']) / example['audio']['sampling_rate']
        })
    
    # Create metadata.csv
    df = pd.DataFrame(metadata)
    df.to_csv("LJSpeech-1.1/metadata.csv", index=False, sep='|')
    
    print("Conversion completed!")

if __name__ == "__main__":
    convert_to_ljspeech_format() 