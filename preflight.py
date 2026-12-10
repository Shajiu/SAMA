import os, sys, json, glob
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT); sys.path.insert(0, ROOT)
MODEL = os.environ.get("SAMA_MODEL", "models/Qwen2.5-VL-7B-Instruct")
fails = []
def ok(m):   print(f"  [ OK ] {m}")
def bad(m):  print(f"  [FAIL] {m}"); fails.append(m)

print("== 1. 代码与数据 ==")
for rel in ["train_sama.py", "configs/sama_7b.yaml", "data/sama_smoke/smoke.jsonl"]:
    (ok if os.path.exists(rel) else bad)(rel)
n_img = len(glob.glob("data/sama_smoke/images/*.jpg"))
ok(f"images={n_img}") if n_img == 32 else bad(f"images={n_img}, 期望 32")

print("== 2. torch / CUDA ==")
try:
    import torch
    ok(f"torch {torch.__version__}, cuda {torch.version.cuda}")
    if not torch.cuda.is_available():
        bad("torch.cuda.is_available() == False")
    else:
        ok(f"visible GPUs = {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            print(f"        GPU{i} {torch.cuda.get_device_name(i)}  free={free/2**30:.1f}GiB / {total/2**30:.1f}GiB")
except Exception as e:
    bad(f"import torch: {e!r}")

print("== 3. ms-swift API（关键）==")
try:
    import swift
    ok(f"swift {getattr(swift, '__version__', 'unknown')} @ {os.path.dirname(swift.__file__)}")
    for name in ("get_model_processor", "get_template"):
        (ok if hasattr(swift, name) else bad)(f"swift.{name}")
    import swift.trainers as st
    for name in ("Seq2SeqTrainer", "Seq2SeqTrainingArguments"):
        (ok if hasattr(st, name) else bad)(f"swift.trainers.{name}")
except Exception as e:
    bad(f"import swift: {e!r}")

try:
    import transformers
    v = transformers.__version__
    ok(f"transformers {v}")
    if tuple(int(x) for x in v.split(".")[:2]) < (4, 49):
        bad("transformers < 4.49，没有 qwen2_5_vl")
except Exception as e:
    bad(f"import transformers: {e!r}")

print("== 4. 模型权重 ==")
if not os.path.isdir(MODEL):
    bad(f"模型目录不存在: {MODEL}（可 export SAMA_MODEL=<真实路径> 再跑）")
else:
    cfg = os.path.join(MODEL, "config.json")
    ok(cfg) if os.path.exists(cfg) else bad("缺 config.json")
    shards = glob.glob(os.path.join(MODEL, "*.safetensors"))
    size = sum(os.path.getsize(p) for p in shards) / 2**30
    ok(f"{len(shards)} 个 safetensors, 共 {size:.1f} GiB") if size > 10 else bad(f"权重只有 {size:.2f} GiB，像是没下完")
    for f in ("preprocessor_config.json", "tokenizer_config.json"):
        (ok if os.path.exists(os.path.join(MODEL, f)) else bad)(f)

print("== 5. 数据可用性（走真实校验器）==")
try:
    from sama.config import load_config
    from sama.data import SAMADataset
    cfg = load_config("configs/sama_7b.yaml")
    ds = SAMADataset("data/sama_smoke/smoke.jsonl", cfg)
    ok(f"SAMADataset 载入 {len(ds)} 行")
    from collections import Counter
    c = Counter((r["adapter_group"], r["is_low_resource"]) for r in ds.rows)
    for k in sorted(c): print(f"        {k[0]:9s} low={str(k[1]):5s} {c[k]} 行")
    ok(f"unsafe 行数 = {sum(1 for r in ds.rows if r.get('is_unsafe'))}")
except Exception as e:
    bad(f"数据集校验失败: {e!r}")

print("== 6. 磁盘 ==")
free = os.statvfs(".").f_bavail * os.statvfs(".").f_frsize / 2**30
ok(f"当前目录剩余 {free:.0f} GiB") if free > 20 else bad(f"只剩 {free:.0f} GiB")

print()
print("FAIL 项:", len(fails))
for f in fails: print("  -", f)
