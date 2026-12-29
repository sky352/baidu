"""
Process Reward Model (PRM) for search step quality prediction.

Adds a classification head (helpful/redundant/harmful) and a regression head
(continuous contribution score) on top of a pretrained causal LM backbone.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig


class ProcessRewardModel(nn.Module):
    """PRM that predicts search step quality from trajectory prefix.

    Architecture:
        backbone (CausalLM) -> last hidden state -> classifier (3-class) + regressor (scalar)
    """

    NUM_CLASSES = 3  # helpful, redundant, harmful
    LABEL_MAP = {"helpful": 0, "redundant": 1, "harmful": 2}

    def __init__(self, model_path: str, freeze_backbone: bool = False, dropout: float = 0.1):
        super().__init__()
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        hidden_size = config.hidden_size

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, self.NUM_CLASSES)
        self.regressor = nn.Linear(hidden_size, 1)

        # Initialize heads
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        nn.init.xavier_uniform_(self.regressor.weight)
        nn.init.zeros_(self.regressor.bias)

    def forward(self, input_ids, attention_mask=None, labels=None, scores=None):
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            labels: (batch,) int class labels [0=helpful, 1=redundant, 2=harmful]
            scores: (batch,) float contribution scores [-1, 1]

        Returns:
            dict with 'loss', 'class_logits', 'pred_scores'
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        # Get last hidden state at the last non-padding position
        last_hidden = outputs.hidden_states[-1]  # (batch, seq_len, hidden)

        if attention_mask is not None:
            # Find index of last non-padding token for each sample
            seq_lengths = attention_mask.sum(dim=1) - 1  # (batch,)
            batch_indices = torch.arange(last_hidden.size(0), device=last_hidden.device)
            pooled = last_hidden[batch_indices, seq_lengths]  # (batch, hidden)
        else:
            pooled = last_hidden[:, -1, :]  # (batch, hidden)

        pooled = self.dropout(pooled.float())
        class_logits = self.classifier(pooled)  # (batch, 3)
        pred_scores = self.regressor(pooled).squeeze(-1)  # (batch,)

        loss = None
        if labels is not None or scores is not None:
            loss = torch.tensor(0.0, device=class_logits.device)
            if labels is not None:
                ce_loss = nn.functional.cross_entropy(class_logits, labels)
                loss = loss + ce_loss
            if scores is not None:
                mse_loss = nn.functional.mse_loss(pred_scores, scores)
                loss = loss + mse_loss

        return {
            "loss": loss,
            "class_logits": class_logits,
            "pred_scores": pred_scores,
        }

    def predict(self, input_ids, attention_mask=None):
        """Predict class and score for inference."""
        with torch.no_grad():
            out = self.forward(input_ids, attention_mask)
        probs = torch.softmax(out["class_logits"], dim=-1)
        pred_class = probs.argmax(dim=-1)
        return {
            "pred_class": pred_class,
            "class_probs": probs,
            "pred_score": out["pred_scores"],
        }
