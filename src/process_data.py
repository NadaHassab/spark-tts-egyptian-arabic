import os
import json
import argparse
from datasets import load_dataset
import soundfile as sf
import pandas as pd
from tqdm import tqdm

def create_prompt(transcription, audio_path):
    return {
        "system": "You are a helpful assistant that generates speech from text.",
        "instruction": f"Generate speech for the following text: {transcription}",
        "output": f"<audio>{audio_path}</audio>"
    }

def process_dataset(data_dir, output_dir):
    # Load the dataset
    ds = load_dataset("MightyStudent/Egyptian-ASR-MGB-3")
    
    # Create output directories
    os.makedirs(os.path.join(output_dir, "wavs"), exist_ok=True)
    
    # Process each example
    prompts = []
    
    for idx, example in enumerate(tqdm(ds['train'])):
        # Save audio file
        audio_path = f"wavs/{idx:06d}.wav"
        full_audio_path = os.path.join(output_dir, audio_path)
        sf.write(full_audio_path, example['audio']['array'], example['audio']['sampling_rate'])
        
        # Create prompt
        prompt = create_prompt(example['sentence'], audio_path)
        prompts.append(prompt)
    
    # Save prompts
    with open(os.path.join(output_dir, "prompts.json"), "w", encoding="utf-8") as f:
        json.dump(prompts, f, ensure_ascii=False, indent=2)
    
    print(f"Processed {len(prompts)} examples")
    print(f"Output saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the dataset directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save processed data")
    args = parser.parse_args()
    
    process_dataset(args.data_dir, args.output_dir) 