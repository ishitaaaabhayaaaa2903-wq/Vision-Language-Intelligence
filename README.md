# Vision-Language Intelligence: Image Captioning and Visual Question Answering using BLIP and BLIP-2

## 1. Project Overview

Vision-Language Intelligence is a deep learning project that explores the integration of computer vision and natural language processing through pretrained vision-language models.

The project implements and compares two models, **BLIP (Bootstrapping Language-Image Pre-training)** and **BLIP-2**, for two vision-language tasks:

- Image Captioning: Automatically generating natural-language descriptions of images.
- Visual Question Answering (VQA): Answering natural-language questions based on the visual content of an image.

The project includes an interactive Gradio application, experiments using pretrained models, comparative evaluation, inference-time analysis and qualitative error analysis.

## 2. Key Features

- Image caption generation using BLIP and BLIP-2.
- Visual Question Answering using both models.
- Interactive Gradio-based application.
- Comparison of model outputs and inference time.
- Evaluation using a custom collection of six images and 18 manually designed questions.
- Analysis of incorrect and uncertain model responses.
- Visualization of evaluation results.

## 3. Models Used

### BLIP

BLIP (Bootstrapping Language-Image Pre-training) is a vision-language model designed for tasks such as image captioning and visual question answering.

In this project, the following pretrained checkpoints are used:

- Image Captioning: `Salesforce/blip-image-captioning-base`
- Visual Question Answering: `Salesforce/blip-vqa-base`

### BLIP-2

BLIP-2 connects a frozen image encoder with a large language model using a lightweight Querying Transformer (Q-Former).

The Q-Former acts as a bridge between visual representations and the language model, allowing visual information to be used for language generation.

Pretrained checkpoint:

- `Salesforce/blip2-opt-2.7b`

## 4. System Architecture and Technical Implementation

### Overall Workflow


### Overall Workflow

```mermaid
flowchart TD
    A["Input Image"] --> B["Image Preprocessing"]
    B --> C{"Model Selection"}

    C --> D["BLIP"]
    C --> E["BLIP-2"]

    D --> F["BLIP Vision-Language Processing"]
    E --> G["Frozen Image Encoder"]
    G --> H["Q-Former"]
    H --> I["OPT-2.7B Language Model"]

    F --> J{"Task Selection"}
    I --> K{"Task Selection"}

    J --> L["Image Captioning"]
    J --> M["Visual Question Answering"]
    K --> N["Image Captioning"]
    K --> O["Visual Question Answering"]

    L --> P["Generated Caption"]
    M --> Q["Generated Answer"]
    N --> P
    O --> Q

    P --> R["Gradio Interface"]
    Q --> R
```


### BLIP Architecture

BLIP uses image and text representations to support vision-language understanding and generation.

- A visual encoder extracts image features.
- Text-related components process language information.
- For captioning, the model generates a textual description.
- For VQA, the model uses the image and question to generate an answer.

### BLIP-2 Architecture

BLIP-2 uses a more modular architecture consisting of:

- Frozen image encoder for visual feature extraction.
- Querying Transformer (Q-Former) for extracting relevant visual information.
- Large language model (OPT-2.7B in this implementation) for language generation.

This architecture connects visual representations with a pretrained language model without requiring the entire model to be trained from scratch.

### Application Interface

The Gradio application provides an interface for selecting a model, uploading an image and performing captioning or visual question answering.

The local Windows application supports BLIP inference on CPU. BLIP-2 experiments are performed separately in Google Colab using a GPU runtime.

## 5. Project Structure

```text
Vision-Language-Intelligence/
│
├── app.py
├── README.md
├── requirements.txt
├── LICENSE
│
├── dataset/
│   └── images/
│
├── notebooks/
│   └── Vision_Language_Intelligence_BLIP_BLIP2.ipynb
│
├── results/
│   ├── caption_results.csv
│   ├── vqa_results.csv
│   ├── blip_blip2_comparison.csv
│   ├── average_inference_time.csv
│   ├── final_results_summary.csv
│   ├── error_analysis.csv
│   └── visualizations/
│
└── screenshots/
    └── Application screenshots
```

## 6. Installation and Setup

### Requirements

- Python 3.10 or later
- PyTorch
- Hugging Face Transformers
- Gradio
- Accelerate
- SentencePiece
- Pillow
- Pandas
- Matplotlib

### Clone the Repository

```bash
git clone https://github.com/ishitaaaabhayaaaa2903-wq/Vision-Language-Intelligence.git
cd Vision-Language-Intelligence
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 7. How to Run

Launch the Gradio application:

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:7860
```

Upload an image, select the available model and choose the desired task.

**Hardware note:** The local application runs BLIP using CPU inference. BLIP-2 OPT-2.7B requires substantial GPU memory and is demonstrated through the Google Colab notebook using a GPU runtime.

## 8. Experimental Results

Experiments were conducted using six images and 18 manually designed VQA questions.

### Comparative Results

| Evaluation Metric | BLIP | BLIP-2 |
|---|---:|---:|
| Images Evaluated | 6 | 6 |
| VQA Questions | 18 | 18 |
| VQA Accuracy | 100.00% | 77.78% |
| Average Captioning Time (s) | 0.1725 | 0.3779 |
| Average VQA Time (s) | 0.0947 | 0.1733 |

*Note: Inference-time averages exclude the initial warm-up call and are specific to the experimental environment. They should not be interpreted as universal model performance.*

### Evaluation Methodology

- Six images were used for qualitative captioning and VQA experiments.
- Three manually designed questions were prepared for each image.
- VQA predictions were evaluated against manually curated acceptable answers.
- A substring-based matching approach was used for calculating accuracy.
- Incorrect and uncertain responses were manually categorized for error analysis.

### Error Analysis

The BLIP-2 experiment identified four mismatches:

- Spatial and contextual error: 1
- Visual attribute errors: 2
- Non-answer or uncertain response: 1

These observations highlight challenges involving visual attributes, contextual understanding and answering specific questions.

### Result Visualizations

The `results/visualizations/` directory contains:

- VQA accuracy comparison.
- Inference-time comparison.
- BLIP-2 error distribution.
- Error-category distribution.

## 9. Application Screenshots

The following screenshots demonstrate the interactive application and its outputs.

![Application Screenshot 1](screenshots/Screenshot%202026-12-31%20022959.png)

![Application Screenshot 2](screenshots/Screenshot%202026-12-31%20023048.png)

![Application Screenshot 3](screenshots/Screenshot%202026-12-31%20023132.png)

![Application Screenshot 4](screenshots/Screenshot%202026-12-31%20023218.png)

![Application Screenshot 5](screenshots/Screenshot%202026-12-31%20023300.png)

![Application Screenshot 6](screenshots/Screenshot%202026-12-31%20023324.png)

## 10. Limitations

- Evaluation is based on a small collection of six images.
- The VQA evaluation uses manually designed questions and curated acceptable answers.
- Substring-based answer matching does not fully capture semantic equivalence.
- Both models may produce inaccurate descriptions or hallucinated visual details.
- BLIP-2 OPT-2.7B requires substantial computational resources for inference.

## 11. Future Improvements

- Evaluate on larger public datasets such as COCO and VQAv2.
- Incorporate semantic evaluation metrics for captioning and VQA.
- Explore model quantization and inference optimization.
- Investigate hallucination detection and reliability.
- Explore deployment on resource-constrained and edge devices.
- Extend the system towards more advanced multimodal applications.

## 12. Technologies Used

- Programming Language: Python
- Deep Learning: PyTorch
- Vision-Language Models: BLIP, BLIP-2
- Model Framework: Hugging Face Transformers
- Application Interface: Gradio
- Data Analysis: Pandas, Matplotlib
- Development Environment: VS Code, Google Colab
- Version Control: Git and GitHub

## 13. Author

**Ishita Bhaya**

M.Tech – Signal Processing and Machine Learning  
Indian Institute of Technology Kharagpur

---

*This project uses pretrained vision-language models for experimentation and comparative analysis. The models were not trained from scratch as part of this implementation.*