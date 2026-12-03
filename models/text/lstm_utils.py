"""
Helper classes for LstmForSentimentAnalysis.
List this file as a local dependency in the model config.

The model architecture (SentimentRNN), the text preprocessing and the training
loop are adapted from the Kaggle notebook "Sentiment analysis using LSTM - PyTorch"
by arunmohan003, licensed under the Apache License, Version 2.0:
https://www.kaggle.com/code/arunmohan003/sentiment-analysis-using-lstm-pytorch

Modified for vexeed: restructured into the SentimentRNN and LstmTrain classes,
batched inference, and intermediate activations for coverage measurement.
"""

import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class SentimentRNN(nn.Module):
    """LSTM-based neural network for binary sentiment classification."""

    def __init__(
        self,
        lstm_layers: int,
        vocab_size: int,
        hidden_dim: int,
        output_dim: int,
        embedding_dim: int,
    ) -> None:
        """Initialises the SentimentRNN.

        Args:
            lstm_layers (int): Number of stacked LSTM layers.
            vocab_size (int): Size of the embedding vocabulary.
            hidden_dim (int): LSTM hidden state size.
            output_dim (int): Output dimension of the final linear layer.
            embedding_dim (int): Embedding vector size.
        """
        super().__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers
        self.vocab_size = vocab_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sig = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor],
        activation_flag: bool = False,
    ):
        """Runs a forward pass.

        Args:
            x (torch.Tensor): Token-index batch of shape (N, seq_len).
            hidden (tuple[torch.Tensor, torch.Tensor]): Initial LSTM hidden and cell state.
            activation_flag (bool): Whether to also return intermediate activations.

        Returns:
            tuple: ``(sig_out, hidden)``, plus the activation dict if ``activation_flag``.
        """
        batch_size = x.size(0)
        intermediate_outputs: dict[str, torch.Tensor] = {}

        embeds = self.embedding(x)

        # Fix: ensure hidden state tensors are contiguous before LSTM call
        hidden = tuple(h.contiguous() for h in hidden)

        lstm_out, hidden = self.lstm(embeds, hidden)
        lstm_out = lstm_out.contiguous().view(-1, self.hidden_dim)

        out = self.dropout(lstm_out)
        out = self.fc(out)
        intermediate_outputs["linears"] = out.reshape(batch_size, -1)

        sig_out = self.sig(out).view(batch_size, -1)[:, -1]  # last time step

        if activation_flag:
            return sig_out, hidden, intermediate_outputs
        return sig_out, hidden

    def init_hidden(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Creates zero-initialised LSTM hidden and cell states.

        Args:
            batch_size (int): Batch size of the states.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The ``(h0, c0)`` states.
        """
        h0 = torch.zeros((self.lstm_layers, batch_size, self.hidden_dim)).to(self.device)
        c0 = torch.zeros((self.lstm_layers, batch_size, self.hidden_dim)).to(self.device)
        return (h0, c0)


class LstmTrain:
    """Training and inference wrapper for :class:`SentimentRNN`."""

    def __init__(
        self,
        lstm_layers: int,
        hidden_dim: int,
        output_dim: int,
        embedding_dim: int,
        drop_prob: float = 0.5,
    ) -> None:
        """Initialises the LstmTrain.

        Args:
            lstm_layers (int): Number of stacked LSTM layers.
            hidden_dim (int): LSTM hidden state size.
            output_dim (int): Model output dimension.
            embedding_dim (int): Embedding vector size.
            drop_prob (float): Dropout probability passed to the model.
        """
        self.lstm_layers = lstm_layers
        self.embedding_dim = embedding_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.drop_prob = drop_prob
        self.model: SentimentRNN | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab: dict[str, int] | None = None

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def preprocess_string(self, s: str) -> str:
        """Removes punctuation, whitespace and digits from a token.

        Args:
            s (str): Input token.

        Returns:
            str: The cleaned token.
        """
        s = re.sub(r"[^\w\s]", "", s)
        s = re.sub(r"\s+", "", s)
        s = re.sub(r"\d", "", s)
        return s

    def _tokenize(
        self,
        x_train: list[str],
        y_train: list[str],
        x_val: list[str],
        y_val: list[str],
    ) -> tuple[list, np.ndarray, list, np.ndarray, dict[str, int]]:
        """Builds vocabulary and converts text splits to integer-index sequences."""
        stop_words = set(ENGLISH_STOP_WORDS) | {"br", "_txt"}
        word_list: list[str] = []
        for sent in x_train:
            for word in sent.lower().split():
                word = self.preprocess_string(word)
                if word and word not in stop_words:
                    word_list.append(word)

        corpus = Counter(word_list)
        top_words = sorted(corpus, key=corpus.get, reverse=True)[:1000]
        onehot_dict: dict[str, int] = {w: i + 1 for i, w in enumerate(top_words)}

        def encode(texts: list[str]) -> list[list[int]]:
            return [
                [
                    onehot_dict[self.preprocess_string(w)]
                    for w in sent.lower().split()
                    if self.preprocess_string(w) in onehot_dict
                ]
                for sent in texts
            ]

        return (
            encode(x_train),
            np.array([1 if lbl == "positive" else 0 for lbl in y_train]),
            encode(x_val),
            np.array([1 if lbl == "positive" else 0 for lbl in y_val]),
            onehot_dict,
        )

    def _pad(self, sequences: list[list[int]], seq_len: int = 500) -> np.ndarray:
        """Zero-pads sequences to a fixed length (right-aligned)."""
        features = np.zeros((len(sequences), seq_len), dtype=int)
        for ii, review in enumerate(sequences):
            if review:
                n = min(len(review), seq_len)
                features[ii, -n:] = np.array(review)[:n]
        return features

    def _encode_batch(self, texts: list[str]) -> torch.Tensor:
        """Tokenises and pads a list of texts into a device tensor of shape (N, 500)."""
        assert self.vocab is not None, "Vocabulary not initialized. Call fit() first."
        seqs = [
            [
                self.vocab[self.preprocess_string(w)]
                for w in text.split()
                if self.preprocess_string(w) in self.vocab
            ]
            for text in texts
        ]
        return torch.from_numpy(self._pad(seqs, 500)).to(self.device)

    @staticmethod
    def _safe_squeeze(t: torch.Tensor) -> torch.Tensor:
        """Squeezes a tensor but ensures the result is always at least 1-D.

        Fixes the single-sample crash: ``tensor(0.9).tolist()`` returns a
        scalar float, not a list, so iteration over it fails.
        """
        out = t.squeeze()
        if out.dim() == 0:
            out = out.unsqueeze(0)
        return out

    @staticmethod
    def _trim_hidden(
        h: tuple[torch.Tensor, torch.Tensor], cur_bs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Trims (or re-uses) hidden state when the last batch is smaller.

        Without this, PyTorch raises a size-mismatch error on the final
        DataLoader batch when ``drop_last=False`` (the default).
        """
        return tuple(  # type: ignore[return-value]
            e.data if e.size(1) == cur_bs else e.data[:, :cur_bs, :] for e in h
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: list[str],
        Y_train: list[str],
        batch_size: int,
        num_epochs: int,
        lr: float = 0.001,
    ) -> None:
        """Trains the LSTM model on the provided data."""
        df = pd.DataFrame({"review": X_train, "sentiment": Y_train})
        X, y = df["review"].values, df["sentiment"].values
        x_tr, x_val, y_tr, y_val = train_test_split(X, y, stratify=y)

        x_tr, y_tr, x_val, y_val, self.vocab = self._tokenize(
            list(x_tr), list(y_tr), list(x_val), list(y_val)
        )

        train_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(self._pad(x_tr)),
                torch.from_numpy(y_tr),
            ),
            shuffle=True,
            batch_size=batch_size,
        )
        valid_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(self._pad(x_val)),
                torch.from_numpy(y_val),
            ),
            shuffle=True,
            batch_size=batch_size,
        )

        vocab_size = len(self.vocab) + 1
        self.model = SentimentRNN(
            self.lstm_layers,
            vocab_size,
            self.hidden_dim,
            self.output_dim,
            self.embedding_dim,
            self.drop_prob,
        ).to(self.device)
        print(f"Training LSTM on {self.device}")

        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        clip = 5
        valid_loss_min = np.inf
        best_model: SentimentRNN | None = None

        for epoch in range(num_epochs):
            # ---- train ----
            self.model.train()
            h = self.model.init_hidden(batch_size)
            train_losses: list[float] = []
            train_correct = 0

            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                # Fix: re-initialize hidden state if batch size changed (e.g. first batch or last incomplete batch)
                if h[0].size(1) != inputs.size(0):
                    h = self.model.init_hidden(inputs.size(0))

                h = tuple(e.data.contiguous() for e in h)
                self.model.zero_grad()
                output, h = self.model(inputs, h)
                loss = criterion(output.squeeze(), labels.float())
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                optimizer.step()
                train_losses.append(loss.item())
                train_correct += torch.sum(
                    torch.round(self._safe_squeeze(output)) == labels.squeeze().float()
                ).item()

            # ---- validate ----
            self.model.eval()
            val_h = self.model.init_hidden(batch_size)
            val_losses: list[float] = []
            val_correct = 0

            with torch.no_grad():
                for inputs, labels in valid_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    val_h = self._trim_hidden(val_h, inputs.size(0))
                    output, val_h = self.model(inputs, val_h)
                    val_losses.append(criterion(output.squeeze(), labels.float()).item())
                    val_correct += torch.sum(
                        torch.round(self._safe_squeeze(output)) == labels.squeeze().float()
                    ).item()

            epoch_val_loss = float(np.mean(val_losses))
            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"train_loss: {np.mean(train_losses):.4f} | "
                f"val_loss: {epoch_val_loss:.4f} | "
                f"train_acc: {train_correct / len(train_loader.dataset) * 100:.1f}% | "
                f"val_acc: {val_correct / len(valid_loader.dataset) * 100:.1f}%"
            )
            if epoch_val_loss <= valid_loss_min:
                print(f"  Val loss improved ({valid_loss_min:.6f} → {epoch_val_loss:.6f}). Saving.")
                valid_loss_min = epoch_val_loss
                best_model = self.model

        # Keep the best-performing checkpoint; fall back to the last epoch if
        # no best_model was recorded.
        self.model = best_model if best_model is not None else self.model

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, inputs: list[str], batch_size: int = 64) -> tuple[list[str], list[float]]:
        """Returns (label_list, probability_list) for the given texts."""
        if self.model is None:
            raise RuntimeError("Model not initialized. Call fit() first.")
        if self.vocab is None:
            raise RuntimeError("Vocabulary not initialized. Call fit() first.")
        if isinstance(inputs, str):
            inputs = [inputs]

        self.model = self.model.to(self.device)
        self.model.eval()
        all_preds: list[str] = []
        all_probs: list[float] = []

        with torch.no_grad():
            for batch_start in range(0, len(inputs), batch_size):
                batch = inputs[batch_start : batch_start + batch_size]
                tokens = self._encode_batch(batch)
                n = tokens.size(0)
                h = tuple(e.data for e in self.model.init_hidden(n))
                outputs, _ = self.model(tokens, h)

                probs = self._safe_squeeze(outputs).tolist()  # always a list
                all_preds.extend(["positive" if p >= 0.5 else "negative" for p in probs])
                all_probs.extend([p if p >= 0.5 else 1 - p for p in probs])

        return all_preds, all_probs

    def predict_with_activations(
        self, inputs: list[str], batch_size: int = 64
    ) -> tuple[list[str], list[float], list[torch.Tensor]]:
        """Returns (label_list, probability_list, activation_matrix) for the given texts."""
        if self.model is None:
            raise RuntimeError("Model not initialized. Call fit() first.")
        if self.vocab is None:
            raise RuntimeError("Vocabulary not initialized. Call fit() first.")
        if isinstance(inputs, str):
            inputs = [inputs]

        self.model = self.model.to(self.device)
        self.model.eval()
        all_preds: list[str] = []
        all_probs: list[float] = []
        activation_matrix: list[torch.Tensor] | None = None

        with torch.no_grad():
            for batch_start in range(0, len(inputs), batch_size):
                batch = inputs[batch_start : batch_start + batch_size]
                tokens = self._encode_batch(batch)
                n = tokens.size(0)
                h = tuple(e.data for e in self.model.init_hidden(n))
                outputs, _, intermediate_outputs = self.model(tokens, h, activation_flag=True)

                probs = self._safe_squeeze(outputs).tolist()  # always a list
                all_preds.extend(["positive" if p >= 0.5 else "negative" for p in probs])
                all_probs.extend([p if p >= 0.5 else 1 - p for p in probs])

                # Accumulate per-layer activations across batches.
                # Use `layer_idx` to avoid shadowing the outer `batch_start` variable.
                current_acts = [act.detach().cpu() for act in intermediate_outputs.values()]
                if activation_matrix is None:
                    activation_matrix = current_acts
                else:
                    activation_matrix = [
                        torch.cat([activation_matrix[layer_idx], current_acts[layer_idx]], dim=0)
                        for layer_idx in range(len(activation_matrix))
                    ]

        return all_preds, all_probs, activation_matrix if activation_matrix is not None else []
