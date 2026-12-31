"""Small CPU text CNN for a controlled comparison with TF-IDF."""

import re
from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

MAX_TOKENS = 32
VOCAB_SIZE = 16000
BATCH = 128
EPOCHS = 3
PAD, UNKNOWN = 0, 1


def tokenize(text):
    return re.findall(r"\w+", text.casefold())[:MAX_TOKENS]


def vocabulary(titles):
    frequency = Counter(term for title in titles for term in tokenize(title))
    terms = frequency.most_common(VOCAB_SIZE - 2)
    return {term: index for index, (term, _) in enumerate(terms, start=2)}


def encode(titles, vocab):
    encoded = []
    for title in titles:
        indices = [vocab.get(word, UNKNOWN) for word in tokenize(title)]
        encoded.append(indices + [PAD] * (MAX_TOKENS - len(indices)))
    return torch.tensor(encoded, dtype=torch.long)


class TextCNN(nn.Module):
    """Max pooling over short word sequences, with all-padding windows masked."""

    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 48, padding_idx=PAD)
        self.filters = nn.ModuleList([nn.Conv1d(48, 32, k) for k in (2, 3, 4)])
        self.output = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, 2))

    def forward(self, tokens):
        features = self.embedding(tokens).transpose(1, 2)
        pooled = []
        for conv in self.filters:
            activation = torch.relu(conv(features))
            # Inputs are right-padded. A window starting with PAD is entirely padding.
            valid = tokens[:, : activation.shape[-1]].ne(PAD).unsqueeze(1)
            pooled.append(activation.masked_fill(~valid, 0).amax(dim=2))
        return self.output(torch.cat(pooled, dim=1))


def predict(train, test_titles, *, seed):
    """Every fold gets a new vocabulary, weights and optimizer."""
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    vocab = vocabulary(train.title)
    labels = torch.tensor(train.real.to_numpy(), dtype=torch.long)
    batches = DataLoader(
        TensorDataset(encode(train.title, vocab), labels),
        batch_size=BATCH,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = TextCNN(len(vocab) + 2)
    loss_fn = nn.CrossEntropyLoss(weight=len(labels) / (2 * torch.bincount(labels)))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    for _ in range(EPOCHS):
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        parts = encode(test_titles, vocab).split(BATCH)
        return torch.cat([model(x).argmax(dim=1) for x in parts]).numpy()
