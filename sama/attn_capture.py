"""Keep attention weights from the final language-model layer only.

Returning all 28 layers' [B, heads, S, S] tensors costs ~26 GB at S=4096, while the SAMA
objectives only ever read ``attentions[-1]``. Wrapping the earlier layers so they append
``None`` preserves the tuple shape that callers index into, and changes no numerics.
"""
from __future__ import annotations


def enable_last_layer_attention(model) -> int:
    text_model = _find_text_model(model)
    layers = text_model.layers
    for layer in layers[:-1]:
        layer.forward = _silence(layer.forward)
    return len(layers)


def _silence(original):
    def wrapped(*args, **kwargs):
        kwargs["output_attentions"] = False
        outputs = original(*args, **kwargs)
        if isinstance(outputs, tuple):
            return outputs + (None,)
        return outputs

    return wrapped


def _find_text_model(model):
    candidates = (
        ("model.language_model", lambda m: m.model.language_model),
        ("language_model", lambda m: m.language_model),
        ("model.model", lambda m: m.model.model),
    )
    problems = []
    for name, getter in candidates:
        try:
            candidate = getter(model)
        except AttributeError as exc:
            problems.append(f"{name}: {exc}")
            continue
        if hasattr(candidate, "layers"):
            return candidate
        problems.append(f"{name}: no .layers")
    raise RuntimeError("cannot locate transformer layers: " + "; ".join(problems))
