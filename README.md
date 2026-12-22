# llm-tutorial

Toy word-level story dataset for training a small language model, with a known lowest possible loss.

```bash
conda env create -f environment.yml && conda activate llm-tutorial
python generate_stories.py --out data --n-train 20000 --n-val 5000
```

Takes about 10 seconds, standard library only. 

## The stories

Simple animal stories of 128 to 2048 tokens, so each fits in one 2048-token block:

> once upon a time there was a green wolf named ned . ned was very clever . he lived near the forest . ...
> " howl , howl ! " said ned . ... at last ned went back to the beach . there he found his blue coin ! the end .

Each story secretly follows one of seven plots (monster, voyage, quest, rags to riches, tragedy, rebirth,
comedy). Clue sentences are scattered through the story, and each clue fits exactly two plots, so the
model must combine two clues to write the right ending. Endings also reuse details from the start: the
hero's home, a lost object and where it was lost. Characters keep the same colour, trait, animal sound
and he/she throughout.

## Files

| File | Contents |
|---|---|
| `train.bin`, `val.bin` | All token IDs back to back, uint16 little-endian. Each story is `<sos> ... <eos>`. |
| `train.idx`, `val.idx` | Start offset of each story in the `.bin`, plus a final entry for the total length (n+1 values), uint32 little-endian. |
| `vocab.txt` | Line number = token ID. `<pad>` 0, `<eos>` 1, `<sos>` 2. |
| `stats.json` | Token counts and entropy figures. |

Story `i` is `bin[idx[i]:idx[i+1]]`:

```python
import numpy as np
tok = np.memmap("data/train.bin", dtype="<u2", mode="r")
idx = np.fromfile("data/train.idx", dtype="<u4")
vocab = open("data/vocab.txt").read().split("\n")
story = tok[idx[0]:idx[1]]
print(" ".join(vocab[t] for t in story))
```

## Exercises

Build a small GPT from scratch and train it on the story dataset.

**Allowed:** tensors and [autograd][autograd], [`nn.Module`][module], [`nn.Linear`][linear],
[`nn.Embedding`][embedding], [`nn.LayerNorm`][layernorm], [`nn.Dropout`][dropout], [`F.gelu`][gelu],
[`torch.optim`][optim], [`torch.utils.data`][data]. I suggest writing your own versions of all these once, so you understand them, then use the pytorch versions.

**Not allowed:** [`nn.MultiheadAttention`][mha], [`F.scaled_dot_product_attention`][sdpa], `nn.Transformer*`,
[`F.softmax`][softmax], [`F.log_softmax`][log_softmax], [`F.cross_entropy`][cross_entropy].

It will still work even if you implement it wrong, so be careful!

Suggested layout: `data.py`, `model.py`, `loss.py`, `optim.py`, `train.py`, `eval.py`.

---

### 1. Data loader (`data.py`)

Serve shuffled batches of whole stories, using a [`Dataset`][data] and [`DataLoader`][data].

- One item is one story, read from the memmapped `.bin` ([`np.memmap`][memmap]) via `.idx`.
- Every block starts at the start of a story; never cut random windows from the stream.
- Loading must not be the bottleneck: time a batch against a training step.

**Checks**
- Inputs start with `<sos>`; targets end with `<eos>`, then only padding.
- `decode(batch[0])` reads as a story.

---

### 2. Model (`model.py`)

A decoder-only transformer (GPT): 4 layers, 4 heads, width 256, context 2048.

- Implement: token and position embeddings ([`nn.Embedding`][embedding]).
- Implement: causal multi-head self-attention, including your own softmax.
- MLP with [GELU][gelu].
- Pre-norm residual blocks ([`nn.LayerNorm`][layernorm]).
- Final layer is opposite of `nn.Embedding` which is just a linear layer (you can drop nn.Embedding and just have one Linear (W) that is tranposed)
- Small random initialisation ([`nn.init`][init]).


**Checks**
- What size is your input sequence? before the tokenizer? before the embedding? before the encoder? after the attention layers? after the final layer?
- Causality: changing token 100 must not change any output before position 100.

---

### 3. Loss (`loss.py`)

Write `cross_entropy(logits, targets, ignore=0) -> scalar`, the mean negative log-probability of each
target token, skipping positions where the target is `<pad>`, so maybe you need a mask?

- Compute log-softmax yourself. Is there a stapbility issue emerging?
- Will you sum or average the results? What will be the effect of short vs long stories?

**Checks**
- For this vocab, work out what random guessing is, is the loss below it?
- No Nan or Inf, if you get this try and work out where they come from. Good luck! 


---

### 4. Optimiser (`optim.py`)

- [`AdamW`][adamw] with peak learning rate 3e-4 and betas (0.9, 0.95).
- Two [parameter groups][optim]: weight decay 0.1 on 2-D weights (Linear and Embedding), 0 on biases and
  LayerNorm.
- [`LambdaLR`][lambdalr] schedule: linear warm-up from 0 over the first 100 steps, then cosine decay to 10%
  of the peak.
- Clip the gradient norm to 1.0 with [`clip_grad_norm_`][clip].

**Checks**
- The two groups together hold every parameter exactly once; their sizes add up to the model's count.
- If you get Nan or Inf, this is a good place to look

---

### 5. Training loop (`train.py`)

Join the pieces: batch, forward, loss, backward, clip, step. Log the training loss every 10 steps and the
validation loss every 200 steps. Save a [checkpoint][checkpoint] (model and optimiser state) at the end.

A first run: batch 8, 2000 steps, about 17M real tokens, under one pass over the data.

**Checks**
- Overfit first: train on one fixed batch. The loss should fall towards 0 within a few hundred steps.
  If it cannot memorise one batch, there is a bug, or several.
- On real data, loss falls below 2.0 (the previous-word level) early, then keeps falling slowly.
- Never train on the same story twice; generate more with a larger `--n-train`.

---

### 6. Evaluation (`eval.py`)

1. **Validation loss.** Run over every validation story once, in order, with no dropout and no gradients.
   Report nats per token. Put it next to the levels from `stats.json`:

   | Model knows | nats/token |
   |---|---|
   | Nothing | 5.63 |
   | Word frequencies | 4.48 |
   | The previous word | 1.99 |
   | Everything (floor) | 0.69 |

   Training loss well below validation loss means overfitting. Validation loss below 0.69 means a bug,
   usually the model can see the future.

2. **Loss by position.** Average loss in buckets of 256 positions. Does the model do better later in a
   story, once it has met the characters?

3. **Recall probe.** For every validation story containing "found his" or "found her", check the next
   token. It must match the colour after "lost his/her" earlier in the story. Report the accuracy of the
   model's top guess. Random guessing scores 1/12.

4. **Sampling.** Start from `<sos>` and sample one token at a time, with a temperature (where does this go? Look it up!), until `<eos>`.
   Read five stories. Do characters keep their colour, sound and he/she? Does the ending match the clues?

[autograd]: https://docs.pytorch.org/docs/stable/autograd.html
[module]: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html
[linear]: https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html
[embedding]: https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html
[layernorm]: https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
[dropout]: https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html
[gelu]: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.gelu.html
[optim]: https://docs.pytorch.org/docs/stable/optim.html
[data]: https://docs.pytorch.org/docs/stable/data.html
[init]: https://docs.pytorch.org/docs/stable/nn.init.html
[mha]: https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
[sdpa]: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
[softmax]: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html
[log_softmax]: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html
[cross_entropy]: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html
[adamw]: https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
[lambdalr]: https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html
[clip]: https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html
[checkpoint]: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
[memmap]: https://numpy.org/doc/stable/reference/generated/numpy.memmap.html
