# Vision-Language Intelligence

### Image Captioning and Visual Question Answering using BLIP and BLIP-2

## Overview

An interactive vision-language application using pretrained BLIP and BLIP-2 models for image captioning and visual question answering (VQA).

The project compares model outputs, inference time, VQA performance and prediction errors.

## Models

- BLIP: Salesforce/blip-image-captioning-base
- BLIP VQA: Salesforce/blip-vqa-base
- BLIP-2: Salesforce/blip2-opt-2.7b

## Features

- Image caption generation
- Visual question answering
- BLIP and BLIP-2 model selection
- Inference time measurement
- Multi-image evaluation
- Model comparison and error analysis
- Interactive Gradio application

## Project Structure

- `app.py` - Gradio application
- `requirements.txt` - Dependencies
- `dataset/images/` - Evaluation images
- `notebooks/` - Experiment notebooks
- `documentation/` - Project documentation
- `results/` - Evaluation CSV files and graphs

## Installation

Create a virtual environment:

    python -m venv .venv

Activate it on Windows:

    .venv\Scripts\activate

Install dependencies:

    pip install -r requirements.txt

## Run

    python app.py

Open the local Gradio URL displayed in the terminal.

## Evaluation Results

The models were evaluated using six custom AI-generated images and 18 manually designed VQA questions.

| Metric | BLIP | BLIP-2 |
|---|---:|---:|
| Images evaluated | 6 | 6 |
| VQA questions | 18 | 18 |
| VQA accuracy | 100.00% | 77.78% |
| Average captioning time | 0.1725 s | 0.3779 s |
| Average VQA time | 0.0947 s | 0.1733 s |

The VQA accuracy uses manually curated acceptable answers and substring matching. These are preliminary results on a small synthetic dataset, not general benchmark scores.

Captioning averages exclude the first inference call to reduce warm-up overhead. Inference times depend on hardware and runtime conditions.

## Technologies

Python, PyTorch, Hugging Face Transformers, BLIP, BLIP-2, Gradio, Pandas, Matplotlib and Google Colab.

## Limitations

- Small evaluation dataset.
- Manually designed questions.
- Simple answer-matching methodology.
- Potential hallucinations and inconsistent model responses.
- BLIP-2 requires substantial GPU memory.

## Future Work

- Larger public benchmark datasets.
- Improved semantic evaluation.
- Hallucination analysis.
- Quantization and optimized inference.
- Edge-device deployment.

## License

MIT License.
