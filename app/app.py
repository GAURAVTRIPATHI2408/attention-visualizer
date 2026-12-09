
import os
import gradio as gr

from src.translate import translate_sentence
from src.dataset import tokenize
from app.visualization import plot_attention


def translate_and_visualize(sentence):

    if not sentence or not sentence.strip():
        return "Please enter an English sentence.", None

    # Generate translation and attention weights
    translation, source_tokens, attention = translate_sentence(sentence)

    # Prepare French target tokens
    target_tokens = tokenize(translation)

    # Align target tokens with attention steps
    target_tokens = target_tokens[:len(attention)]

    # Add EOS label if needed
    while len(target_tokens) < len(attention):
        target_tokens.append("<eos>")

    # Generate attention heatmap
    heatmap = plot_attention(
        source_tokens,
        target_tokens,
        attention
    )

    return translation, heatmap


# Create Gradio interface
with gr.Blocks(title="Attention Visualizer") as demo:

    gr.Markdown(
        """
        # English to French Translation
        ### Seq2Seq with Bahdanau Attention

        Enter an English sentence to see its French translation
        and attention heatmap.
        """
    )

    sentence_input = gr.Textbox(
        label="Enter English Sentence",
        placeholder="Example: I love you.",
        lines=2
    )

    translate_button = gr.Button(
        "Translate",
        variant="primary"
    )

    translation_output = gr.Textbox(
        label="French Translation"
    )

    attention_output = gr.Plot(
        label="Attention Heatmap"
    )

    translate_button.click(
        fn=translate_and_visualize,
        inputs=sentence_input,
        outputs=[translation_output, attention_output]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )
