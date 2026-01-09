# Week 7 — Day 1: Activation Functions & Initialization

## Goal
Develop practical intuition for:
- How activation functions affect **signal propagation** and **gradient flow**
- Why initialization matters (avoiding exploding/vanishing activations)
- How Xavier/He initialization are derived from variance preservation

## Outcome
By the end you will be able to:
- Implement common activations (ReLU, tanh, GELU) and their derivatives
- Measure how activation statistics evolve across depth
- Implement Xavier (Glorot) and He init and validate their variance behavior
- Explain why “bad init” makes training unstable even if backprop is correct

## How to Start
Open:
- `actinit_student_lab.ipynb`

Run cells top-to-bottom.

## Lab Rules
- No hardcoding outputs.
- Keep shapes explicit and assert them.
- Use reproducible seeds.
- Prefer vectorized NumPy.

## Out of Scope
- Full training of deep nets (that’s later this week)
- Framework-specific init APIs

## Notebook Rules
- Must run top-to-bottom.
- Do not rename notebooks.

## Dataset + Why
We use synthetic Gaussian inputs. This isolates the core phenomenon:
- initialization + activation → distribution of activations/gradients

---

## Sections / Tasks (Student Notebook)

### Section 0 — Setup
- Reproducible RNG, helper `check()`.

### Section 1 — Activations
- Implement `relu`, `tanh`, `gelu`.
- Compare output mean/std on standard normal inputs.

### Section 2 — Initialization schemes
- Implement:
  - naive normal init
  - Xavier normal
  - He normal
- Verify weight variance matches expectations.

### Section 3 — Forward signal propagation
- Simulate an L-layer MLP forward pass (no training).
- Track per-layer activation mean/std and fraction of zeros (ReLU).

### Section 4 — Backward gradient propagation (toy)
- Using a simple scalar loss, estimate gradient norms per layer.
- Show exploding/vanishing gradients under bad init.

---

## Checkpoint Questions
1. Why does ReLU typically pair with He initialization?
2. What does Xavier initialization try to preserve?
3. Why can tanh saturate and cause vanishing gradients?
4. In practice, what symptoms indicate exploding gradients?

## Interview Angles / Gotchas
- “Depth” adds expressivity but also optimization difficulty.
- Variance preservation is a first-order approximation (assumptions matter).
- Activation choice interacts with normalization (BatchNorm/LayerNorm).

## Submission Expectations
- Completed TODOs
- Short answers to checkpoint questions

## FAANG Rubric (Self-Check)
- **Correctness**: checks pass; statistics behave as expected
- **Reasoning**: can explain variance preservation
- **Clarity**: clean NumPy implementations

## Stretch Problems
- Add leaky ReLU and compare dead-neuron rate.
- Compare GELU vs ReLU statistics.
- Add LayerNorm and show it stabilizes depth.
