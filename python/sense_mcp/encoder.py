"""CPU dense text encoder wrapper for sense_mcp."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL_ID = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class CPUDenseEncoder:
    """Runs small sentence embedding models strictly on CPU."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID):
        self.model_id = model_id
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.dim = int(self.model.config.hidden_size)
        self._is_e5 = "e5-" in model_id.lower()

    @torch.no_grad()
    def encode(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int = 64,
        max_length: int = 192,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if self._is_e5:
            prefix = "query: " if is_query else "passage: "
            proc = [prefix + str(t) for t in texts]
        elif is_query:
            proc = [BGE_QUERY_PREFIX + str(t) for t in texts]
        else:
            proc = [str(t) for t in texts]

        outs = []
        for i in range(0, len(proc), batch_size):
            batch = proc[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            model_out = self.model(**enc)
            if self._is_e5:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (model_out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:
                emb = model_out.last_hidden_state[:, 0]
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            outs.append(emb.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)
