
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_attention(source_tokens, target_tokens, attention_weights):

    # Convert attention weights into a NumPy array
    attention_matrix = np.array(attention_weights)

    # Create heatmap
    plt.figure(figsize=(12, 7))

    sns.heatmap(
        attention_matrix,
        xticklabels=source_tokens,
        yticklabels=target_tokens,
        cmap="viridis",
        annot=True,
        fmt=".2f",
        linewidths=0.5
    )

    plt.xlabel("English Source Words")
    plt.ylabel("French Generated Words")

    plt.title("Bahdanau Attention Heatmap")

    plt.xticks(rotation=45)
    plt.yticks(rotation=0)

    plt.tight_layout()

    return plt.gcf()
