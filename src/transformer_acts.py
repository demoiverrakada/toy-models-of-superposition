"""Phase 3: load a small real transformer and collect residual-stream activations.

Model: roneneldan/TinyStories-1M -- a tiny GPT-Neo trained on simple children's
stories. d_model is small (~64), so SAE training is cheap even on CPU, and the
features are genuinely interpretable (the model writes coherent simple English).

We hook the residual stream at a chosen layer via output_hidden_states, collect
one activation vector per token over a slice of TinyStories text, and return
(activations, token_ids, tokenizer, model) so downstream code can both train an
SAE and later look up which tokens/contexts fire a feature.
"""

import os
import urllib.request

import torch

MODEL_NAME = "roneneldan/TinyStories-1M"
# a slice of the TinyStories validation text (plain-text file in the dataset repo)
CORPUS_URL = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
              "main/TinyStoriesV2-GPT4-valid.txt")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", ".cache")


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def get_corpus(max_chars=400_000):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, "tinystories_valid.txt")
    if not os.path.exists(path):
        print("downloading TinyStories validation text ...")
        req = urllib.request.Request(CORPUS_URL, headers={"User-Agent": "phase3"})
        with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
            f.write(r.read(max_chars * 2))  # bytes; trimmed to chars below
    with open(path, "r", errors="ignore") as f:
        return f.read(max_chars)


def collect_activations(model, tok, layer, text, seq_len=128, max_tokens=200_000,
                        batch_size=16):
    """Run the model over `text`, return (acts [N, d_model], token_ids [N]).

    layer indexes hidden_states: 0 = embeddings, i = residual stream AFTER block i.
    """
    ids = tok(text, return_tensors="pt")["input_ids"][0]
    # chop into seq_len chunks
    n_chunks = ids.shape[0] // seq_len
    ids = ids[: n_chunks * seq_len].reshape(n_chunks, seq_len)

    acts, kept_ids = [], []
    total = 0
    with torch.no_grad():
        for i in range(0, n_chunks, batch_size):
            batch = ids[i : i + batch_size]
            out = model(batch, output_hidden_states=True)
            h = out.hidden_states[layer]              # [b, seq_len, d_model]
            acts.append(h.reshape(-1, h.shape[-1]))
            kept_ids.append(batch.reshape(-1))
            total += batch.numel()
            if total >= max_tokens:
                break
    acts = torch.cat(acts)[:max_tokens]
    kept_ids = torch.cat(kept_ids)[:max_tokens]
    return acts, kept_ids, ids


if __name__ == "__main__":
    model, tok = load_model()
    cfg = model.config
    d_model = getattr(cfg, "hidden_size", getattr(cfg, "n_embd", None))
    n_layers = getattr(cfg, "num_layers", getattr(cfg, "num_hidden_layers", None))
    print(f"loaded {MODEL_NAME}: d_model={d_model}, n_layers={n_layers}, "
          f"vocab={cfg.vocab_size}")
    text = get_corpus()
    print(f"corpus chars: {len(text)}")
    acts, ids, _ = collect_activations(model, tok, layer=n_layers // 2, text=text,
                                       max_tokens=20_000)
    print(f"activations: {tuple(acts.shape)}  mean|h|={acts.norm(dim=-1).mean():.3f}")
