# SVG Generation via GRPO Fine-tuning

## What am I doing here?

This project fine-tunes a pretrained LLM (Qwen2.5-3B) to generate SVG code from plain text descriptions like "a goose winning a gold medal". Qwen is already pretrained on a huge amount of text including SVG, so it has the raw knowledge. Fine-tuning here teaches it to reliably produce SVGs in the right format when asked.

The tricky part is that SVGs are structured code, not just text. SFT (Supervised Fine-Tuning) is the standard approach where you show the model (prompt, ideal response) pairs and train it to copy those. The problem with SFT for SVGs is the model just learns to mimic the format without any incentive to produce output that is actually valid or safe. It pattern-matches and moves on.

So instead I used GRPO, which is a reinforcement learning method. The model generates multiple SVGs per prompt, each one gets scored by reward functions I define, and the model is nudged toward whatever scored higher. No human labels needed, just the rules I write.

---

## How to run

### 1. Install dependencies

```bash
pip install pip3-autoremove
pip-autoremove torch torchvision torchaudio -y
pip install torch torchvision torchaudio xformers --index-url https://download.pytorch.org/whl/cu121
pip install unsloth vllm trl datasets defusedxml
```

The torch reinstall before unsloth is intentional, unsloth needs a specific torch build to work correctly.

### 2. Dataset

No manual download needed. The dataset is pulled automatically from HuggingFace when you run training:

```python
load_dataset("thesantatitan/deepseek-svg-dataset", split="train")
```

It gets filtered through `SVGConstraints` automatically before training starts, so only valid SVG examples are used.

If you want to use a different dataset, it needs two columns: `prompt` (the image description) and `completion` (the SVG code that corresponds to it, wrapped in `<generated_svg>` tags).

### 3. Train

```bash
python train.py
```

This loads Qwen2.5-3B, applies LoRA, filters the dataset, and runs GRPO training for 20 steps. The LoRA weights are saved to `grpo_saved_lora` when done. Change `LORA_SAVE_PATH` in `config.py` if needed.

### 4. Infer

```bash
python infer.py
```

This loads the base model, attaches the saved LoRA weights, and generates an SVG.

**Input:** a plain text description of an image. Change this line in `infer.py`:

```python
"a goose winning a gold medal",  # put your description here
```

**Expected output:** the full decoded string including the input prompt echoed back, followed by the model's completion:

```
Below is an instruction... [prompt] ...

### Response:
<generated_svg>
<svg ...> ... </svg>
</generated_svg>
```

The SVG is inside `<generated_svg>` tags. Copy just that part and open it in a browser or any SVG viewer to see the image. Don't expect a `<reasoning>` block, the training data doesn't have it, so 20 steps of GRPO won't teach that behavior. The strict/soft format reward functions are there to nudge toward it over a longer training run.

---

## File structure

```
train.py          -- entry point. model setup, LoRA config, GRPO training loop
infer.py          -- load saved LoRA and run generation
dataset.py        -- data loading, formatting, filtering
rewards.py        -- all reward functions
svg_validator.py  -- SVGConstraints class and validator instance
config.py         -- all constants, paths, and hyperparameters
```

---

## Alpaca prompt format

The model is prompted using the Alpaca template, which structures input consistently:

```
Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Generate svg code for an image that looks like:

### Input:
a goose winning a gold medal

### Response:
```

The model sees `### Response:` and generates from there. This works because Qwen was already trained on instruction formats like this, so it naturally continues with the relevant output. Without a consistent template the model wouldn't reliably know where the prompt ends and its answer begins.

---

## Why GRPO instead of SFT

SFT trains the model to copy (prompt, correct answer) pairs. For SVG generation this is a problem because there is no single correct SVG for a given description. Two completely different SVGs can both be valid representations of the same thing. SFT would just overfit to whatever style the dataset happens to use.

GRPO sidesteps this. Instead of needing a correct answer, it generates 6 completions per prompt, scores each with reward functions, and reinforces the ones that scored above the group average. The reward signal comes from structural validity rules I define, not human labels.

## Why Qwen2.5-3B

Small enough to run on a single GPU with 4-bit quantization. Already instruction-tuned so it follows the Alpaca prompt format well. 3B is the sweet spot between capability and memory budget for this experiment.

## Why LoRA

Full fine-tuning a 3B model is expensive and risks forgetting general capabilities. LoRA freezes the base model and only trains small adapter matrices injected into the attention and MLP layers. About 1-2% of total parameters, trains fast, and the base model's language understanding stays intact.

Target modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) cover both attention and feed-forward layers, which is standard full-coverage LoRA.

## Why vLLM + Unsloth + 4-bit quantization

Both vLLM and Unsloth are about speed but they cover different parts of the training loop.

**Unsloth** speeds up the training side. It uses custom CUDA kernels for the forward and backward pass, handles LoRA setup via `get_peft_model`, and patches the GRPO trainer via `PatchFastRL`. It also handles 4-bit quantization, compressing model weights from 16-bit to 4-bit floats, which cuts memory usage by ~4x and makes it possible to run a 3B model on a single consumer GPU.

**vLLM** speeds up the generation side. During each GRPO step, the model needs to sample 6 completions per prompt. That generation step is handed off to vLLM, which uses continuous batching and PagedAttention to make it much faster than standard HuggingFace generation. Setting `gpu_memory_utilization=0.5` leaves enough headroom for vLLM to operate alongside Unsloth.

So in one GRPO step: vLLM generates 6 completions fast, reward functions score them, Unsloth runs the backward pass fast to update LoRA weights. They're complementary, not redundant.

---

## Reward design

The model is rewarded based on structural correctness, not semantic quality. Four reward functions are used:

| Function | What it checks |
|---|---|
| `xmlcount_reward_func` | Soft count of correct XML tags present |
| `format_reward_func` | SVG passes the validator and matches the output pattern |
| `strict_format_reward_func` | Output exactly matches `<reasoning>...</reasoning><generated_svg>...</generated_svg>` |
| `soft_format_reward_func` | Same but with loose regex, partial credit |

Using multiple reward functions at different strictness levels creates a gradient of signal. The model gets partial reward for getting some structure right and full reward for getting everything right.

## Why SVGConstraints

SVG is a superset of XML and can embed scripts, external resources, and base64 data. None of that is relevant to image generation and all of it is a security risk. `SVGConstraints` uses `defusedxml` (not the standard library `xml`) to parse safely and enforces a strict allowlist of elements and attributes.

The dataset is also filtered through this validator before training, so the model only ever sees examples that already pass. This prevents it from learning invalid SVG patterns from noisy data.

---

## Observations

- `num_generations=6` is the minimum that gives GRPO a meaningful group to rank. Lower values reduce the quality of the relative signal.
- `max_steps=20` is a very short run, enough to verify the pipeline works but not enough for convergence. A real run would use `num_train_epochs=1` or more.
- `lora_rank=32` is on the higher end. Lower ranks (8-16) train faster but the model may struggle to learn the structured output format.
- `format_reward_func` has a bug where `svg_code` is undefined in its scope. Left as-is to preserve the original logic for now.
- `gradient_accumulation_steps=1` means no accumulation. Increasing to 4 simulates a larger effective batch size without extra memory.
