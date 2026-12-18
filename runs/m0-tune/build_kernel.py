"""Regenerate runs/m0-tune/kernel/main.py (embeds the bench + optim sources, flattened). Run from repo root:
  .venv/bin/python runs/m0-tune/build_kernel.py
Re-run after p3-002 merges so the real variants.py (and any helper modules in src/runtime/optim/) are embedded."""
import base64, glob, os, re, json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
files = {os.path.basename(p): p for p in glob.glob(os.path.join(ROOT, "src/runtime/bench/*.py"))}
files.update({os.path.basename(p): p for p in glob.glob(os.path.join(ROOT, "src/runtime/optim/*.py"))})
files.pop("__init__.py", None)
files.pop("__init__.py", None)


def flatten(src):
    src = re.sub(r"from src\.runtime\.(?:bench|optim)\.(\w+) import", r"from \1 import", src)
    src = re.sub(r"from src\.runtime\.(?:bench|optim) import", "import", src)
    src = re.sub(r"^(\s*)from \.(\w+) import", r"\1from \2 import", src, flags=re.M)
    src = re.sub(r"^(\s*)from \. import", r"\1import", src, flags=re.M)
    return src


embed = {n: base64.b64encode(flatten(open(p).read()).encode()).decode() for n, p in sorted(files.items())}
lines = ["import subprocess, sys, os, base64",
         'os.makedirs("/kaggle/working/out", exist_ok=True); os.chdir("/kaggle/working")']
for n, b in embed.items():
    lines.append("open(%r,'wb').write(base64.b64decode(%r))" % (n, b))
lines += [
    'print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)',
    "import torch; print('torch', torch.__version__)",
    "def go(args):",
    "    r = subprocess.run([sys.executable] + args); print('rc', r.returncode, args[:3]); return r.returncode",
    "os.environ['VARIANTS_COMPILE_TIMEOUT_S'] = '240'",
    "O = '/kaggle/working/out/'",
    "go(['tune.py','--device','cuda','--sizes','all','--dtypes','fp32','fp16','--variants','eager','cudnn_benchmark','channels_last','merged_ada','cudagraph','compile_default','compile_ro','--iters','100','--warmup','30','--out',O+'t4_tune_a.json'])",
    "go(['tune.py','--device','cuda','--sizes','s','m','--dtypes','fp32','fp16','--variants','compile_ma','cudagraph+merged_ada','cudagraph+channels_last','gn_fp32','attn_manual','autocast','--iters','100','--warmup','30','--out',O+'t4_tune_b.json'])",
    "go(['step_bench.py','--device','cuda','--sizes','s','m','--dtypes','fp32','fp16','--variants','eager','cudagraph','compile_ro','compile_default','--steps','1','2','3','4','--iters','200','--warmup','30','--out',O+'t4_step.json'])",
]
out = os.path.join(ROOT, "runs/m0-tune/kernel/main.py")
open(out, "w").write("\n".join(lines) + "\n")
json.dump({"id": "mdadnankhalid/m0-tune-t4", "title": "m0-tune-t4", "code_file": "main.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": False,
           "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": []},
          open(os.path.join(ROOT, "runs/m0-tune/kernel/kernel-metadata.json"), "w"))
print("wrote", out, "embedding", sorted(embed))
