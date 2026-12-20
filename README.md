
# Say2See 🤖

**From words to visuals — bring your imagination to life.**

Say2See is a multimodal AI application that transforms text and speech into images. It combines speech recognition, rule-based prompt enhancement, and text-to-image generation in one interactive interface.

Users can enter a prompt directly or upload an audio recording. Say2See transcribes speech, enhances the prompt using a selected artistic style, and generates an image using Stable Diffusion 1.5.

## ✨ Features

- **Text Input:** Describe the image you want to generate.
- **Speech Input:** Upload audio and convert speech into text using Faster-Whisper.
- **Prompt Enhancement:** Enhance prompts using five artistic styles:
  - Photorealistic
  - Anime
  - 3D Render
  - Watercolor
  - Digital Art
- **Image Generation:** Generate images using Stable Diffusion 1.5.
- **Editable Prompts:** Modify enhanced prompts before image generation.
- **Image Download:** Download generated images in PNG format.
- **Dual Backend Support:**
  - MockBackend for lightweight local testing.
  - DiffusersBackend for real image generation using a compatible GPU.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Speech Recognition | Faster-Whisper |
| Image Generation | Stable Diffusion 1.5 |
| Model Framework | Hugging Face Diffusers |
| Text Processing | Transformers |
| Image Processing | Pillow |
| User Interface | Gradio |
| Testing | Pytest |
| GPU Environment | Google Colab (NVIDIA T4) |

## 🏗️ Architecture

```mermaid
flowchart TD
    A[User Input] --> B{Input Type}
    B -->|Text| C[Text Prompt]
    B -->|Audio| D[Faster-Whisper]
    D --> C
    C --> E[Prompt Enhancement]
    E --> F[Select Artistic Style]
    F --> G[Editable Enhanced Prompt]
    G --> H[Image Generation Backend]
    H --> I[Generated Image]
    I --> J[PNG Download]
    H --> K[MockBackend]
    H --> L[DiffusersBackend]
    L --> M[Stable Diffusion 1.5]
```

## 🧠 How It Works

### 1. Input Processing
The user provides a text prompt or uploads an audio recording. Audio is transcribed using Faster-Whisper.

### 2. Prompt Enhancement
The original prompt is enhanced using rule-based style presets. Users can select an artistic style and edit the resulting prompt.

### 3. Image Generation
The selected backend processes the final prompt:

- **MockBackend:** Generates a deterministic placeholder image for local testing without downloading a large model.
- **DiffusersBackend:** Uses Stable Diffusion 1.5 through Hugging Face Diffusers to generate actual images.

### 4. Output
The generated image is displayed in the Gradio interface and can be downloaded as a PNG.

## 📁 Project Structure

```text
Say2See/
│
├── app/
│   ├── assets/
│   │   └── Say2See Robot Mascot Logo.png
│   ├── __init__.py
│   ├── app.py
│   └── backend_config.py
│
├── src/
│   ├── image_generation/
│   │   ├── __init__.py
│   │   ├── base_backend.py
│   │   ├── clip_similarity.py
│   │   ├── diffusers_backend.py
│   │   └── mock_backend.py
│   │
│   ├── prompt_enhancement/
│   │   ├── __init__.py
│   │   └── enhancer.py
│   │
│   └── speech/
│       ├── __init__.py
│       ├── transcribe.py
│       └── transcriber.py
│
├── tests/
│   ├── test_app_logic.py
│   ├── test_diffusers_backend.py
│   ├── test_image_generation.py
│   ├── test_prompt_enhancement.py
│   └── test_transcriber.py
│
├── requirements.txt
└── pytest.ini
```

## 🚀 Getting Started

### Prerequisites

- Python 3.11
- Git
- Anaconda or a Python virtual environment

### 1. Clone the repository

```bash
git clone https://github.com/Ashika-1010/Say2See.git
cd Say2See
```

### 2. Create and activate the environment

```bash
conda create -n say2see python=3.11
conda activate say2see
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install gradio pillow
```

For real image generation, install compatible versions of PyTorch, Diffusers, Transformers, Accelerate, and Safetensors. GPU execution is recommended.

### 4. Run locally with MockBackend

MockBackend is the default backend.

```bash
python -m app.app
```

Open the local Gradio URL displayed in the terminal.

### 5. Run with Stable Diffusion

Set the backend environment variable to `sd`.

**Windows PowerShell:**

```powershell
$env:SAY2SEE_BACKEND="sd"
python -m app.app
```

A compatible PyTorch and GPU environment is recommended.

## ☁️ Google Colab Deployment

Say2See has been tested using an NVIDIA T4 GPU in Google Colab.

1. Open a Colab notebook and select a GPU runtime.
2. Clone the repository:

```python
!git clone -b main https://github.com/Ashika-1010/Say2See.git
%cd Say2See
```

3. Install the pinned speech dependencies:

```python
%pip install -r requirements.txt
```

4. Install the remaining application dependencies if they are not already available.

5. Configure the backend and launch Gradio:

```python
import os

os.environ["SAY2SEE_BACKEND"] = "sd"
os.environ["GRADIO_SHARE"] = "true"

!python -m app.app
```

6. Open the public Gradio URL generated by the notebook.

**Note:** Google Colab GPU availability and runtime sessions are temporary. The public Gradio URL is available only while the runtime and application remain active.

## 🧪 Testing

Run the automated test suite using Pytest:

```bash
python -m pytest -m "not slow"
```

The completed local test run reported:

- 213 tests passed
- 3 tests deselected

Tests cover prompt enhancement, speech transcription, image-generation backends, and application logic. Actual GPU image generation is tested separately from the lightweight automated test suite.

## 🔬 Learning and Experiments

Say2See also served as a hands-on deep learning learning project. Its development involved exploring:

- PyTorch tensors, autograd, neural networks, and training loops.
- CLIP and shared text-image embedding spaces.
- Denoising Diffusion Probabilistic Models (DDPMs).
- Stable Diffusion architecture, including the VAE, text encoder, U-Net, and noise scheduler.
- GPU-based inference using Google Colab.

## 🔮 Future Improvements

- Improve speech transcription accuracy for multilingual and mixed-language input.
- Explore advanced prompt enhancement using language models.
- Add more image-generation models and artistic styles.
- Improve image quality and generation controls.
- Explore more efficient inference and deployment options.

## 👩‍💻 Author

**Ashika Shetty**

- GitHub: [Ashika-1010](https://github.com/Ashika-1010)
- LinkedIn: [Ashika Shetty](https://www.linkedin.com/in/ashika-shetty-737a71316/)

---

*Say2See — turning imagination into images, one prompt at a time.*
