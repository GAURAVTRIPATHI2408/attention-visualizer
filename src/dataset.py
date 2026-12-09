
import re
from collections import Counter


# Special tokens
PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    SOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN
]


def tokenize(sentence):
    """
    Convert a sentence into lowercase word tokens.
    """
    sentence = sentence.lower().strip()

    tokens = re.findall(
        r"\w+|[^\w\s]",
        sentence,
        re.UNICODE
    )

    return tokens


class Vocabulary:

    def __init__(self, max_size=10000):
        self.max_size = max_size

        self.word2idx = {}
        self.idx2word = {}

        self.build_special_tokens()

    def build_special_tokens(self):
        for token in SPECIAL_TOKENS:
            self.add_word(token)

    def add_word(self, word):
        if word not in self.word2idx:
            index = len(self.word2idx)

            self.word2idx[word] = index
            self.idx2word[index] = word

    def build_vocabulary(self, sentences):

        counter = Counter()

        for sentence in sentences:
            tokens = tokenize(sentence)
            counter.update(tokens)

        most_common_words = counter.most_common(
            self.max_size - len(SPECIAL_TOKENS)
        )

        for word, frequency in most_common_words:
            self.add_word(word)

        print(
            f"Vocabulary created with "
            f"{len(self.word2idx)} words."
        )

    def encode(self, sentence):

        tokens = tokenize(sentence)

        encoded = [
            self.word2idx.get(token, self.word2idx[UNK_TOKEN])
            for token in tokens
        ]

        return (
            [self.word2idx[SOS_TOKEN]]
            + encoded
            + [self.word2idx[EOS_TOKEN]]
        )

    def decode(self, token_ids):

        words = []

        for token_id in token_ids:

            word = self.idx2word.get(
                token_id,
                UNK_TOKEN
            )

            if word == EOS_TOKEN:
                break

            if word not in SPECIAL_TOKENS:
                words.append(word)

        return " ".join(words)

    def __len__(self):
        return len(self.word2idx)
