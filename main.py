import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

# Load the pre-trained Chatterbox model
# Use "cpu" if you don't have a CUDA-enabled GPU, "cuda" for GPU acceleration
model = ChatterboxTTS.from_pretrained(device="cpu")

# Define the text you want the model to read
text = "minecraft and terraria is the best game to ever exist"

# Set the path to your recorded voice file
AUDIO_PROMPT_PATH = "my_voice.wav" # Replace with your file name

# Generate the audio with your cloned voice and advanced parameters
wav = model.generate(
    text,
    audio_prompt_path=AUDIO_PROMPT_PATH,
    # Available parameters (with their defaults):
    repetition_penalty=1.2,     # Controls repetition (higher = less repetitive)
    min_p=0.05,                 # Minimum probability threshold
    top_p=1.0,                  # Nucleus sampling (0.0-1.0, lower = more focused)
    exaggeration=0.5,           # Controls expressiveness (0.0-2.0)
    cfg_weight=0.5,             # Classifier-Free Guidance (0.0-2.0)
    temperature=0.8,            # Controls randomness (0.0-1.5, lower = more deterministic)
)

# Save the generated audio to a new file
ta.save("cloned_audio.wav", wav, model.sr)

print(f"Audio generated successfully!")
print(f"Sample rate: {model.sr} Hz")
print(f"Audio duration: {wav.shape[-1] / model.sr:.2f} seconds")