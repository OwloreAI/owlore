# 6. Trusting an engine

A backward pass written by hand can be wrong in a way that still trains: the loss goes down a
little, just less than it should. The only defence is to compare every number with an
independent implementation.

## Gradient check

The definition of a derivative is its own test. Nudge one weight by ε up and down, measure the
loss both times, and the slope must equal the gradient the engine computed:

```
(loss(w + ε) − loss(w − ε)) / 2ε  ≈  dloss/dw
```

## Against PyTorch

`tests/grad_check.py` builds small models with the real Hugging Face classes, with random weights and
six different layouts: Llama with grouped-query attention, Llama 3 rope scaling with an unusual head
size, Mistral with a sliding window, Qwen2 with biases, Qwen3 with normalised queries, Gemma 3 with
windowed layers. For each one it compares, with Owlore:

- the loss;
- **every gradient** of a full fine-tune, with and without recomputing the layers to save memory;
- **every gradient** of a LoRA adapter created by the PEFT library.

All 18 checks pass. A relative error around 1e-6 is the precision of 32-bit floats: the two
implementations agree on every digit they can.

## Against the rest of the ecosystem

- `tests/check.py`: token ids and greedy text of real models, identical to Transformers.
- `tests/export_check.py`: an adapter trained by Owlore loads in PEFT with the same loss; merged models
  load in Transformers with the same loss; exported GGUF files run in llama.cpp.
- `tests/chat_check.py`: conversations rendered with each model's own template, identical to Transformers.
- `tests/trick_check.mjs`: the game on the Learn page, learned twice, gives the same numbers twice.

## Run them

```sh
pip install torch transformers peft tokenizers safetensors
python tests/grad_check.py
```
