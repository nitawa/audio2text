#!/usr/bin/env python3

import os
import torch
from transformers import pipeline

def transcribe_audio_hf(audio_file_path, model_name, language):
    """
    Transcribes an audio file to text using a Hugging Face Whisper model.

    Args:
        audio_file_path (str): The path to the audio file.
        model_name (str): The Hugging Face Whisper model name to use (e.g., "openai/whisper-small", "openai/whisper-large-v2").
        language (str): The language of the audio (e.g., "en", "fr", "es").

    Returns:
        str: The transcribed text.
    """
    # Automatically detect if a GPU is available and use it
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device for transcription: {device}")

    print(f"Loading Whisper model '{model_name}'...")
    # Load the model using Hugging Face's pipeline for simplified usage.
    # You can add 'device_map="auto"' for multi-GPU setups
    # or 'load_in_8bit=True' to load larger models with limited memory (requires bitsandbytes).
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model_name,
        chunk_length_s=30, # Process audio in 30-second chunks for memory efficiency
        device=device,
        # torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32 # Optional for GPU performance
    )
    print("Model loaded. Starting transcription...")

    try:
        # The pipeline function returns a dictionary with the 'text' key
        transcription_result = pipe(
            audio_file_path,
            generate_kwargs={"language": language, "task": "transcribe"}
        )
        transcribed_text = transcription_result['text']
        # Print a preview of the transcription
        print(f"Transcription complete. Preview: {transcribed_text[:200]}...") 
        return transcribed_text
    except Exception as e:
        print(f"Error during transcription: {e}")
        return None

def write_text_to_file(text, output_file_path="transcription.txt"):
    """
    Writes the given text to a file.

    Args:
        text (str): The text to write.
        output_file_path (str): The path to the output file.
    """
    try:
        with open(output_file_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Transcription saved to: {output_file_path}")
    except Exception as e:
        print(f"Error writing to file: {e}")

if __name__ == "__main__":
    audio_file = './zina.mp3'
    output_transcription_file='zina.txt'
    if  os.path.isfile(audio_file):
        transcription = transcribe_audio_hf(audio_file, model_name="openai/whisper-base", language="ar")
        if transcription:
            # Step 4: Write the transcribed text to a file
            write_text_to_file(transcription, output_transcription_file)
        else:
            print("No transcription was generated.")
    else:
        print("Audio file {} does not exist".format(audio_file))

