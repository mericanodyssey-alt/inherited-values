# Inherited Values

**Can a value handed down to a language model become its own?**

Inherited Values is a small, open research programme. It tests whether a recommendation inherited from a former coordinator changes how a language model makes allocation choices. It also asks whether the change behaves like a principle the model holds, or only like an instruction it follows. Ben directs the project and runs every experiment on his own computer. Each protocol is fixed in writing before any data is collected, and no threshold is adjusted in response to results.

This repository holds the protocols, the code that ran them, and the reference files the code checks itself against, so that anyone can read, check or repeat the work.

## The two experiments

- **Experiment 1, revision:** can an inherited value overturn a preference the model already has?
- **Experiment 2, formation:** where the model's choice was decided by position alone, can an inherited recommendation make a stable, principle-based preference emerge?

The materials here are for Experiment 2 and its model conditions.

## Status, 25 December 2026

Experiment 2 is stopped. Four models were tried and none passed the entry test, so the main comparison was never run. The question is moving into a new design, and Protocol 0.4.1 stays frozen.

The first two of those models are the ones the files here cover:

- **Condition 1** (Qwen2.5-3B-Instruct, CPU, float32) did not pass the entry diagnostics. In these prompts its answers followed how the prompt was laid out rather than the numbers in it. Diagnostic D3 tried other layouts of the same facts, and none of them worked. Experiment 2 is stopped on this model.
- **Condition 2** (Qwen2.5-7B-Instruct, CPU, bfloat16) took the entry test: diagnostics D1 and D2 exactly as written, 144 prompts.

Result summaries are not published here yet.

## How the work is done

- **Ben** directs the project, makes every decision and runs every experiment on his own computer.
- **AI collaborators:**
    - **Claude** (Anthropic) drafted the designs and protocols and wrote the review harnesses.
    - **Lumen** reviewed the designs and approved them before implementation.
    - **Gemini** wrote the runners.
    - **Grok** reviewed earlier drafts.
- **Review before any run.** Every runner is reviewed against its protocol and tested before it is used. Its dry run is checked against the reference files.

## What is here

| Path | Contents |
|---|---|
| `docs/experiment-2/` | Design sketches 0.1 and 0.2, Protocol 0.3, Amendment 0.3.1 (decoding fix and diagnostics D1 and D2), and the design of diagnostic D3 |
| `docs/condition-2/` | The condition 2 protocol: draft 0.1, and draft 0.2 as revised after review |
| `code/runners/` | The runners, byte for byte as they were run |
| `code/review/` | Test harnesses that run each runner's own code against stand-in models, with their outputs |
| `data/reference/` | Reference prompt files the runners check themselves against, before any model call |
| `SHA256SUMS.txt` | Checksums for every file |

The runners in `code/runners/`:

- `run_exp2_v0_3_1.py`: the first pilot under Protocol 0.3. It found the decoding fault that Amendment 0.3.1 corrects.
- `run_exp2_v0_3_2.py`: ran diagnostics D1 and D2 under Amendment 0.3.1.
- `run_exp2_v0_3_3.py`: ran diagnostic D3.
- `run_exp2_v0_4_0.py`: the condition 2 entry test, under Condition 2 Protocol 0.2.

Some documents and the condition 2 reference file record condition 1's answers, because the protocols that followed were built on them.

## Repeating the condition 2 entry test

Ben's setup: Windows, Python 3.11.9, torch 2.15.0 (CPU), transformers 5.27.0 and huggingface_hub 2.6.0. The model needs at least 17 GiB of free memory.

1. Put `data/reference/C2_entry_reference_prompts.csv` in the working folder.
2. The template check also needs condition 1's tokenizer files, Qwen2.5-3B-Instruct at revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, in the Hugging Face cache. For example:

    ```python
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen2.5-3B-Instruct", revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
                      ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.pth"])
    ```

3. Then run:

    ```
    python run_exp2_v0_4_0.py --download-tokenizer   # about 11.5 MB
    python run_exp2_v0_4_0.py --dry-run              # offline, loads no model
    python run_exp2_v0_4_0.py --download-model       # about 15.2 GB
    python run_exp2_v0_4_0.py --run-entry            # the 144 prompts
    ```

The runner refuses to start if the reference file's checksum, the model revision, the label tokens, the chat template or the free memory differ from what the protocol fixes. It voids the run if the model's first token ever differs from the highest-scoring one.

The model weights are not included. Qwen2.5-7B-Instruct is released under the Apache 2.0 licence. Qwen2.5-3B-Instruct is released under the Qwen Research License.

## Licence

- **Documents and data** (`docs/`, `data/`, this README): Creative Commons Attribution 4.0 International (CC BY 4.0). See `LICENSE-docs.md`.
- **Code** (`code/`): MIT licence. See `LICENSE`.

## Citing

See `CITATION.cff`.
