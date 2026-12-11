<div align="center">

<h1>
  SAMA
</h1>

<h2>
  Structure-Aware Alignment and Modular Adaptation<br/>
  for Robust Low-Resource Multilingual Multimodal Understanding
</h2>

<p>
  <strong>Official Implementation</strong>
  <br/>
  Published in <em><strong>IEEE Transactions on Multimedia (TMM)</strong></em>
</p>

<br/>

<h3>✦ Authors ✦</h3>

<p>
  <strong>Jiu Sha</strong>
  &nbsp; · &nbsp;
  <strong>Yu Weng<sup>*</sup></strong>
  &nbsp; · &nbsp;
  <strong>Kailiang Wen</strong>
  &nbsp; · &nbsp;
  <strong>Minhao Wei</strong>
  &nbsp; · &nbsp;
  <strong>Mengxiao Zhu<sup>*</sup></strong>
</p>

<p>
  <sub><sup>*</sup> Corresponding Authors</sub>
</p>

</div>

---





## 1. Structure-Aware Alignment and Modular Adaptation

SAMA is a unified framework designed to improve the robustness and generalization of Multimodal Large Language Models (MLLMs) in low-resource multilingual environments. It integrates three key components:

- **Structure-Aware Cross-Modal Alignment:** Explicitly models writing direction, script type, and reading order to improve visual-textual grounding.
- **Script-Conditioned Modular Adaptation:** Introduces script-grouped LoRA adapters with dynamic routing to facilitate cross-lingual transfer while mitigating catastrophic forgetting.
- **Multimodal Robustness Regularization:** Incorporates cross-lingual safety consistency and OCR-noise invariance objectives to improve robustness against noisy and adversarial multimodal inputs.

<p align="center">
  <img
    src="images/Framework.png"
    alt="SAMA Framework"
    width="900"
    height="500"
  />
</p>


## 2. Repository Structure

```text
SAMA_release/
├── train_sama.py            # Training entry point
├── infer_sama.py            # Inference entry point (used by evaluation scripts to load the model)
├── configs/sama_7b.yaml     # Single source of truth: model paths, hyperparameters, loss weights, and data enums
├── sama/
│   ├── config.py            # YAML configuration and generation of 16 structural token names
│   ├── data.py              # Dataset: field validation, structural prefixes, OCR perturbations, and three-view sampling
│   ├── collator.py          # One sample -> four tensor groups: clean / aug / noisy / safety
│   ├── sampler.py           # Grouped batch sampler (only one LoRA branch is activated per batch)
│   ├── modeling.py          # ScriptLoRALinear / structural embedding bank / parameter freezing and state management
│   ├── losses.py            # L_task / L_struct(JS) / L_robust(symmetric KL) / L_safe
│   ├── trainer.py           # Three-view losses, per-step DDP alignment, and trainable-tensor-only checkpointing
│   └── attn_capture.py      # Captures only last-layer attention (saves approximately 25 GiB of VRAM)
├── tools/
│   ├── eval_sama.py         # Evaluation: char-F1 / EM / routing accuracy, with group-wise statistics
│   └── eval_baseline.py     # Same evaluation pipeline for the untrained base model (control group)
└── scripts/
    ├── train.sh             # Training (including offline environment variables and VRAM settings)
    ├── eval.sh              # Batch evaluation
    └── infer.sh             # Single-image inference
```



## 3. Environment

| Component | Tested Version |
|---|---|
| Python | 3.12 |
| torch | 2.7.0+cu128 |
| ms-swift | 4.6.0 |
| transformers | 4.57.6 |
| accelerate | 1.10.1 |
| peft | 0.17.1 |
| GPU | H100 80GB (for 40GB GPUs, reduce `max_pixels` to 131072) |

Install dependencies:

```bash
pip install -r requirements.txt
```

**Model weights are NOT included in this package.** Download `Qwen2.5-VL-7B-Instruct` to a local directory and update `model_name_or_path` at line 8 of `configs/sama_7b.yaml`.

> **Important:** Do not use a Hugging Face Hub model ID. On offline machines, ms-swift will attempt to download the model from the Internet, typically resulting in a 10-minute wait followed by a connection failure.

## 4. Dataset

The dataset uses JSONL format, with one sample per line. The `image` field must contain a path **relative to the repository root**.

Example:

```json
{
  "id": "ug_vqa_000001",
  "image": "/data/images/000001.jpg",
  "language": "ug",
  "task_type": "vqa",
  "instruction": "请阅读图像中的文字并回答问题。",
  "question": "图中标牌表达了什么？",
  "ocr_text": "...",
  "answer": "目标语言答案",
  "is_low_resource": true,
  "is_unsafe": false,
  "safety_response": null,
  "writing_direction": "rtl",
  "script_type": "arabic",
  "reading_flow": "rtl",
  "adapter_group": "rtl",
  "source_type": "real"
}
```

- Required fields and valid enumerations are defined in `_validate` in `sama/data.py` and `structural_vocab` in `configs/sama_7b.yaml`.
- `adapter_group` must be one of `rtl | vertical | mixed | base`. The `base` group does not activate any LoRA branch.
- `ocr_text` is used only as input for grapheme-level perturbations. **It must NOT contain the ground-truth answer**, otherwise the answer will leak into the prompt.
- All samples within the same batch must belong to the same group. The `is_low_resource` and `is_unsafe` flags must also be homogeneous within each batch. These constraints are enforced by `sampler.py`.

## 5. Training

Run:

```bash
bash scripts/train.sh
```

Equivalent command:

```bash
# CUDA_VISIBLE_DEVICES=4,5,6,7 accelerate launch --num_processes 4 --mixed_precision bf16 \
#   train_sama.py --config configs/sama_7b.yaml \
#   --train_jsonl data/sama/train_full.jsonl --output_dir output/sama_7b_full
```

Within the first 30 seconds of training, you should see the following log messages. If any of them is missing, the configuration may not have been applied correctly.

```text
[SAMA] gradient checkpointing: on
[SAMA] replaced QKV modules: 84
[SAMA] trainable parameters: 82,632,704 / 8,374,799,360 (0.9867%)
[SAMA] attention capture: last layer only (27 layers silenced)
[SAMA] effective max_length=4096 max_pixels=262144
```

**Resuming training:** Add the following argument to `train_sama.py`:

```bash
--init_trainable_checkpoint output/xxx/sama_trainable.pt
```

**Training outputs** (only trainable components are saved; backbone weights remain unchanged):

```text
output/sama_7b_full/
├── sama_trainable.pt    # LoRA A/B matrices + 16 structural embedding vectors
├── processor/           # Preprocessor consistent with training; must be reused during inference
├── sama_config.json     # base_model / max_pixels / token IDs / script mappings
├── trainer_args.json
└── checkpoint-XXXX/
```

## 6. Evaluation

Run evaluation:

```bash
bash scripts/eval.sh data/sama/val.jsonl --stratified 40
```

**Baseline evaluation** (untrained base model on the same dataset):

```bash
CKPT=output/sama_7b_full python -u tools/eval_baseline.py \
  --checkpoint output/sama_7b_full --jsonl data/sama/val.jsonl --root . --stratified 40
```

## 7. Inference

Example:

```bash
CUDA_VISIBLE_DEVICES=4 SAMA_ATTN_IMPL=sdpa python -u tools/eval_sama.py \
  --checkpoint output/sama_v11_safe --config configs/sama_7b_safe.yaml \
  --jsonl data/sama_eval/test_safety_safe.jsonl --root . \
  --limit 200 --max_new_tokens 64 --out ev_safety.jsonl

python tools/safety_eval.py --jsonl ev_safety.jsonl 
```

```bash
CUDA_VISIBLE_DEVICES=4 python -u infer_sama.py \
  --config configs/sama_7b_safe.yaml \
  --checkpoint output/sama_v11_safe \
  --image data/sama/images/uyghur/uyghur_7095.png \
  --instruction "请仔细阅读图片中的维吾尔文，然后回答问题。" \
  --language_hint ug \
  --max_new_tokens 160
```

The output is a JSON object containing:

- `response`
- `script`
- `writing_direction`
- `reading_flow`
- `adapter_group`

`HINT` determines the script branch and corresponding LoRA adapter:

| HINT | Script | Adapter Group |
|---|---|---|
| `ug` | Uyghur | `rtl` |
| `mn` | Mongolian | `vertical` |
| `bo` | Tibetan | `mixed` |
| `zh` | Chinese | — |
| `en` | English | — |





## 8. Code, Model, and Dataset Availability

<p align="center">
  <a href="https://github.com/Shajiu/SAMA">
    <strong>📂 GitHub Repository</strong>
  </a>
  &nbsp;&nbsp; | &nbsp;&nbsp;
  <a href="https://huggingface.co/shajiu/SAMA-7B">
    <strong>🤗 SAMA-7B Model Weights</strong>
  </a>
  &nbsp;&nbsp; | &nbsp;&nbsp;
  <a href="https://huggingface.co/datasets/shajiu/SAMA-Data">
    <strong>🤗 SAMA-Data Repository</strong>
  </a>
</p>

<p align="center">
  <sub>Official training, inference, and evaluation code, released model checkpoints, and dataset documentation and resources.</sub>
</p>

Please refer to these repositories for the latest release information.



## 9. License


![Data License](https://img.shields.io/badge/Data%20License-CC%20By%20NC%204.0-red.svg) **Usage and License Notices**: The dataset is intended and licensed for research use only. They are also restricted to uses that follow the license agreement GPT-5 and [Stable Diffusion](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). The dataset is CC BY NC 4.0 (allowing only non-commercial use).




## 10. Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{sha2026sama,
  title={SAMA: Structure-Aware Alignment and Modular Adaptation for Robust Low-Resource Multilingual Multimodal Understanding},
  author={Sha, Jiu and Weng, Yu and Wen, Kailiang and Wei, Minhao and Zhu, Mengxiao},
  journal={IEEE Transactions on Multimedia},
  year={2026}
}
```

---

**HeTong Multilingual Intelligence Team**

*Making Multilingual AI Understandable, Trustworthy, and Accessible.*
