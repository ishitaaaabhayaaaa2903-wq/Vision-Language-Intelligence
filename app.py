
import gradio as gr
import torch
import time
from PIL import Image
from functools import lru_cache

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
    Blip2Processor,
    Blip2ForConditionalGeneration
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def load_model(model_name):

    if model_name == "BLIP":

        processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

        caption_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(DEVICE)

        vqa_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-vqa-base"
        )

        vqa_model = BlipForQuestionAnswering.from_pretrained(
            "Salesforce/blip-vqa-base"
        ).to(DEVICE)

        return processor, caption_model, vqa_processor, vqa_model

    if model_name == "BLIP-2":

        if not torch.cuda.is_available():
            raise gr.Error(
                "BLIP-2 requires a CUDA GPU for this application. "
                "Please use the Colab GPU runtime."
            )

        processor = Blip2Processor.from_pretrained(
            "Salesforce/blip2-opt-2.7b"
        )

        model = Blip2ForConditionalGeneration.from_pretrained(
            "Salesforce/blip2-opt-2.7b",
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True
        )

        return processor, model, None, None


def run_task(image, question, model_name, task):

    if image is None:
        raise gr.Error("Please upload an image first.")

    processor, model, vqa_processor, vqa_model = load_model(model_name)

    start = time.time()

    if model_name == "BLIP":

        if task == "Image Captioning":

            inputs = processor(
                images=image,
                return_tensors="pt"
            ).to(DEVICE)

            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=50
                )

            result = processor.decode(
                output[0],
                skip_special_tokens=True
            )

        else:

            if not question.strip():
                raise gr.Error("Please enter a question.")

            inputs = vqa_processor(
                images=image,
                text=question,
                return_tensors="pt"
            ).to(DEVICE)

            with torch.inference_mode():
                output = vqa_model.generate(
                    **inputs,
                    max_new_tokens=30
                )

            result = vqa_processor.decode(
                output[0],
                skip_special_tokens=True
            )

    else:

        if task == "Image Captioning":
            inputs = processor(
                images=image,
                return_tensors="pt"
            ).to(DEVICE)

        else:
            if not question.strip():
                raise gr.Error("Please enter a question.")

            inputs = processor(
                images=image,
                text=f"Question: {question} Answer:",
                return_tensors="pt"
            ).to(DEVICE)

        inputs["pixel_values"] = inputs["pixel_values"].to(
            dtype=model.vision_model.dtype
        )

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=50 if task == "Image Captioning" else 30
            )

        result = processor.batch_decode(
            output,
            skip_special_tokens=True
        )[0].strip()

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    elapsed = time.time() - start

    return result, f"{elapsed:.3f} seconds"


with gr.Blocks(title="Vision-Language Intelligence") as demo:

    gr.Markdown(
        """
        # Vision-Language Intelligence
        ### Image Captioning and Visual Question Answering using BLIP and BLIP-2

        Upload an image, select a model and explore its visual understanding.
        """
    )

    with gr.Row():

        image_input = gr.Image(
            type="pil",
            label="Upload Image"
        )

        with gr.Column():

            model_choice = gr.Dropdown(
                choices=["BLIP", "BLIP-2"],
                value="BLIP",
                label="Select Model"
            )

            task_choice = gr.Radio(
                choices=["Image Captioning", "Visual Question Answering"],
                value="Image Captioning",
                label="Select Task"
            )

            question_input = gr.Textbox(
                label="Question (for VQA)",
                placeholder="What is happening in the image?"
            )

            run_button = gr.Button(
                "Run Model",
                variant="primary"
            )

    output_text = gr.Textbox(
        label="Model Output",
        lines=3
    )

    time_output = gr.Textbox(
        label="Inference Time"
    )

    run_button.click(
        fn=run_task,
        inputs=[
            image_input,
            question_input,
            model_choice,
            task_choice
        ],
        outputs=[
            output_text,
            time_output
        ]
    )

    gr.Markdown(
        """
        **Models:** Salesforce BLIP and BLIP-2

        **Tasks:** Image Captioning and Visual Question Answering

        **Note:** Inference time depends on hardware and runtime conditions.
        """
    )


if __name__ == "__main__":
    demo.launch()
