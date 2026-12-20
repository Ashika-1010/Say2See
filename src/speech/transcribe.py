from faster_whisper import WhisperModel

# Load the pretrained Whisper Base model
model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

# Transcribe audio
# segments, info = model.transcribe(
#     "hindi_sample.wav",
#     beam_size=5
# )

# segments, info = model.transcribe(
#     "hindi_sample.wav",
#     language="hi",
#     task="transcribe",
#     beam_size=5
# )

# print("Detected language:", info.language)
# print("Transcription:")

# for segment in segments:
#     print(segment.text)

segments, info = model.transcribe(
    "hindi_pure.wav",
    language="hi",
    task="transcribe",
    beam_size=5
)

print("Language:", info.language)

for segment in segments:
    print(segment.text)

# for segment in segments:
#     print("Start:", segment.start)
#     print("End:", segment.end)
#     print("Text:", segment.text)