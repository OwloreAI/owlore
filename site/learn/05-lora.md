# 5. Fine-tuning with LoRA

Training every weight of a 7B model needs about 16 bytes per weight (the weight, its gradient
and two optimizer averages): over 100 GB. LoRA (low-rank adaptation) trains a tiny add-on instead.

## The idea

Freeze each weight matrix `W` (out × in). Beside it, add two thin matrices: `A` (r × in) and
`B` (out × r), with a small rank r such as 16. The layer becomes:

```
y = x·Wᵀ + (α / r) · (x·Aᵀ)·Bᵀ
```

`A` starts random and `B` starts at **zero**, so at step 0 the model is exactly the base model.
Only `A` and `B` receive gradients. `lin_fwd` in `train.rs` (simplified):

```rust
gemm(n, out, inp, x, W, y);                    // frozen base
gemm(n, r, inp, x, A, u);                      // u = x·Aᵀ   (n × 16)
gemm(n, out, r, u, B, y, acc = true, scale);   // y += scale · u·Bᵀ
```

For `base-3m`, rank 16 on all seven matrices of each layer is 325,632 trainable weights beside
3,148,224 frozen ones (10%). On a 7B model the same adapter is under 1%, which is why fine-tuning
fits on one computer. After training, `B·A` can be added into `W` once (`owlore export --merged`)
and the model runs at full speed with no adapter.

## Try it, and watch it memorize

`data/trader.txt` is 21 short posts in one person's voice, about 650 tokens in total.

```sh
owlore train ../../desktop/models/base-3m data/trader.txt --per-line --out runs/trader \
  --steps 60 --seq 64 --batch 4 --lr 1e-3 --eval-every 5 --val 0.15
```

```
18 examples (561 tokens), 3 held out; 60 steps of 4, LoRA on 12 threads
step     5/60  loss 4.2636  held-out 4.7936  lr 9.99e-4  1s
step    10/60  loss 3.9417  held-out 4.7388  lr 9.73e-4  1s
step    15/60  loss 3.6998  held-out 4.7279  lr 9.11e-4  2s
step    20/60  loss 3.1836  held-out 4.7339  lr 8.18e-4  2s
step    30/60  loss 2.4809  held-out 4.8763  lr 5.69e-4  4s
step    40/60  loss 1.7952  held-out 5.0078  lr 2.99e-4  5s
step    60/60  loss 1.9558  held-out 5.0613  lr 7.59e-7  7s
saved the adapter to runs/trader (held-out loss 4.7279)
```

(Some lines left out.) This is the most important lesson of fine-tuning. For 15 steps the model got
better on posts it had never seen (4.79 → 4.73). After that, training loss kept falling while held-out
loss **rose**: the model was memorizing those posts instead of learning the voice. Owlore keeps the
weights with the best held-out loss, here step 15. The cure is more text, fewer steps, or a lower
learning rate; never trust the training loss alone. With `--lr 3e-3` the first measure is already
worse than the last one here: try it.

Even the step-15 adapter already moved the model's expectations:

```sh
owlore predict ../../desktop/models/base-3m --adapter runs/trader --prompt "Volume first, narrative second," --top 4
```

| Base model | | With the adapter | |
|---|---|---|---|
| `" and"` | 12.0% | `" and"` | 11.0% |
| `" but"` | 3.3% | `" I"` | 4.3% |
| `" the"` | 3.3% | `" but"` | 2.6% |
| `" I"` | 3.0% | `" a"` | 2.3% |

`" I"` moved up: a trader writes about what they did.

```sh
owlore generate ../../desktop/models/base-3m --adapter runs/trader --prompt "The market" --temp 0.8 --seed 2
```

```
The market is the same, but you do not have to give a kid.
```

Shorter and blunter than the base model, and still nonsense: 21 posts cannot do more. With a real
0.5B to 8B base model and a few thousand examples, the same mechanism learns a method rather than
phrases.
