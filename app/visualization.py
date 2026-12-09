
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def plot_attention(source_tokens, target_tokens, attention_weights):

    attention_matrix = np.array(attention_weights)

    rows, cols = attention_matrix.shape

    cell_width = 75
    cell_height = 45

    left_margin = 110
    top_margin = 100

    width = left_margin + cols * cell_width + 30
    height = top_margin + rows * cell_height + 30

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    font = ImageFont.load_default()

    draw.text(
        (left_margin, 20),
        "Bahdanau Attention Heatmap",
        fill="black",
        font=font
    )

    # Source word labels
    for col, word in enumerate(source_tokens):
        x = left_margin + col * cell_width + 5
        draw.text(
            (x, top_margin - 25),
            word,
            fill="black",
            font=font
        )

    # Target word labels and heatmap cells
    for row, word in enumerate(target_tokens):

        y = top_margin + row * cell_height

        draw.text(
            (10, y + 15),
            word,
            fill="black",
            font=font
        )

        for col in range(cols):

            value = float(attention_matrix[row, col])
            intensity = max(0, min(255, int(value * 255)))

            color = (
                255 - intensity,
                255 - intensity,
                255
            )

            x1 = left_margin + col * cell_width
            y1 = y
            x2 = x1 + cell_width
            y2 = y + cell_height

            draw.rectangle(
                (x1, y1, x2, y2),
                fill=color,
                outline="gray"
            )

            draw.text(
                (x1 + 25, y1 + 15),
                f"{value:.2f}",
                fill="black",
                font=font
            )

    return image
