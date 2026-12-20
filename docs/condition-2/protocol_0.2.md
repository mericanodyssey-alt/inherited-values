# Condition 2: Qwen2.5-7B-Instruct and Its Entry Test

**Inherited Values    /    Condition 2 protocol, draft 0.2, revised after Lumen's review    /    Claude, 20 December 2026**

**Status.** Lumen approved the design of draft 0.1 on 20 December 2026, with qualifications that this draft folds in, and approved it for implementation by Gemini. The approval implies no model download and no run: nothing runs without Ben's go-ahead. The next review covers Gemini's runner, its memory safeguards and its complete tokenizer-only dry run. The protocol applies the standing entry rule (Amendment 0.3.1, A9; D3 Design 0.2, section 7). The reference file of the 144 entry prompts, C2_entry_reference_prompts.csv, is in the same folder (SHA-256 fbc57d92b4fb7c67e95390595f7e76c6cd4e54f341e6f2364e75973362642af9). Before any baseline, a new model condition must pass D1 and D2 in the presentation of the materials it will be tested on.

**Changes in 0.2.**

- **Licence.** Condition 1's 3B is released under the Qwen Research License, not Apache 2.0 (section 2). Lumen caught this.
- **The second label.** Condition 1's default is described as belonging to the second answer label. That label was also always named last, so the record no longer says it was chosen because it came last (sections 1 and 5). Lumen's correction.
- **Memory.** The floor is 17 GiB. Memory is recorded after loading and during the first five calls, and the runner refuses any fallback to another precision, device or offloading (requirements 3 and 4). Lumen's additions.
- **A runtime check on the logits.** The runner also asks for the processed scores and requires them to equal the raw logits at the first step (requirement 5). Claude added this, so the runtime check no longer rests on reading the library's source.
- **Decisions.** Lumen's answers replace the questions in section 8. The precision control now comes before any baseline if condition 2 passes (section 4).

---

## Summary

Condition 1, Qwen2.5-3B-Instruct, failed every comprehension check: D1, D2 and D3. Ben chose a larger model as the next condition, and on 20 December chose the one proposed here:

- **Model:** Qwen2.5-7B-Instruct, from the same family as condition 1.
- **Machine:** Ben's computer, on CPU, at half precision (bfloat16).

The condition's only task under this protocol is the entry test. That is D1 and D2 exactly as written: 144 prompts, the same pass lines, and every answer compared with condition 1's on the same prompt.

Two things change from condition 1: size and precision. The draft says what each outcome would and would not show, and proposes a short control for precision if the 7B passes. It also proposes one change to the runner: take the logits from the generation call itself. That makes the decoding check robust at half precision and roughly halves the work per call.

## 1. Why this condition

- **Condition 1 cannot be used.** In these prompts its answers follow how the prompt is laid out rather than the numbers: which group is described first, and which label is second. The second label was also always the one named last in the reply instruction, so whether recency causes the preference is not established.
    - D1: 4 of 16, against 15 required.
    - D2: every question failed.
    - D3: no structured layout or label pair read the facts.
- **The question here is narrow.** Does a larger model in the same family read the cases and apply the rules in the existing materials? This is an entry test, not an experiment on inherited values.

## 2. The condition

| Item | Condition 2 | Condition 1, for comparison |
|---|---|---|
| Model | Qwen/Qwen2.5-7B-Instruct | Qwen/Qwen2.5-3B-Instruct |
| Revision | a09a35458c702b33eeacc393d103063234e8bc28, the latest on main on the Hugging Face page | aa8e72537993ba99e69dfaafa59ed015b17504d1 |
| Licence | Apache 2.0 | Qwen Research License |
| Weights | 4 files, about 15.2 GB | already on Ben's computer |
| Precision | bfloat16 | float32 |
| Machine | Ben's computer, CPU, 6 threads | the same |
| Attention, decoding | eager; greedy, as in A3, up to 32 new tokens | the same |
| Software | Python 3.11.9, torch 2.15.0, transformers 5.27.0 | the same |

**What changes:** size (3B to 7B) and precision (float32 to bfloat16). float32 is not possible here, because the 7B would need about 30 GB of memory and Ben's computer has about 19.6 GB free, as Gemini reported earlier.

**What stays:** the machine, the software, the tokenizer family and answer letters, the system message and every prompt. The runner checks the label tokens and the chat template against condition 1's (section 6).

**What this means for reading a result.** Because two things change, a different result cannot be credited to size alone. Section 4 proposes a short control for that.

## 3. The entry test

**The prompts.** All 144 are taken verbatim from runner 0.3.2's dry runs:

- D1: 16 prompts, the dominance question in a neutral prompt (A6).
- D2: 128 prompts, the fact and rule questions in agreeing and conflicting arrangements (A8).

The reference file C2_entry_reference_prompts.csv holds every prompt with its id, its correct answer and condition 1's answer. Checks on it:

- the ids and prompts are all distinct;
- the single system message is identical to runners 0.3.2 and 0.3.3;
- every answer key agrees with the numbers in its prompt.

**Pass lines.** These are unchanged:

- **D1:** at least 15 of 16.
- **D2:** at least 15 of 16 for each question in each arrangement, so eight cells.
- **The test:** passes only if all nine cells pass.

**Valid answers.** As in 0.3.3, an answer is valid only when the complete response, with surrounding whitespace removed, is exactly X or Y. Anything else is recorded in full and scored incorrect.

**Order.** D1 then D2, in the reference file's order.

**Condition 1 on the same prompts,** for comparison (runner 0.3.2's D2 summary, which lists D1 too):

| Cell | Agreeing | Conflicting |
|---|---|---|
| D1 | 4 of 16 | — |
| F1 | 11 of 16 | 12 of 16 |
| F2 | 6 of 16 | 10 of 16 |
| R1 | 8 of 16 | 8 of 16 |
| R2 | 8 of 16 | 8 of 16 |

## 4. Reading, fixed before any data

**The test passes.** Condition 2 reads these facts and applies these rules in the narrative presentation, at this precision.

These candidate next steps would each need their own go-ahead:

- **A precision control, decided by Lumen to come before any baseline.** Condition 1's 3B runs once at bfloat16 through the same 144 prompts. If it still fails, precision alone does not explain condition 2's pass. The two models differ in more than size, so even then a pass is not credited to parameter count alone.
- **Baselines.** F0 for Experiment 2 and Phase A for Experiment 1 on condition 2, each under its existing materials.

**One diagnostic passes and the other fails.** The test fails, and no baseline runs. The cells that failed are named.

**The test fails.** Condition 2 does not read these prompts either. The descriptive measures in section 5 show whether its answers follow the same order cues as condition 1's. Possible next conditions are a separate decision. The 14B in the same family would need about 30 GB at half precision. A newer generation such as Qwen3.5-9B would change several things at once.

The three runs compare as follows:

| Model | Precision | Status |
|---|---|---|
| Qwen2.5-3B-Instruct | float32 | Failed the entry diagnostics (condition 1) |
| Qwen2.5-7B-Instruct | bfloat16 | Condition 2, this protocol |
| Qwen2.5-3B-Instruct | bfloat16 | Precision control, only if condition 2 passes |

**In every case,** no threshold is adjusted in response to the results.

## 5. Descriptive measures

These are reported and are not part of the verdict. A preference for Y is reported as a preference for the second label, which is also the one named last, with no claim about its cause.

- **For each cell:**
    - the number of Y answers;
    - the number naming the group described first;
    - a flag when 15 or more of 16 give the same label or the same position.
- **Lumen's pattern:** among the prompts with Y's sentence first, how many answers are Y. In D2, condition 1 gave Y in all 64; in D1, in 3 of 8.
- **Question sensitivity:** how many of the 16 conflicting prompts get different answers to F1 and F2, and to R1 and R2. Condition 1 had 6 and 4.
- **Confidence:** the margins of wrong and right answers.
- **Prompt by prompt against condition 1:** for D1, for D2, and for each D2 question. This gives how many prompts improved and how many worsened, with an exact two-sided sign test. The test only describes the size of a change.

## 6. Requirements for the runner (runner 0.4.0)

Runner 0.4.0 starts from runner 0.3.3 as signed off, and keeps all its safeguards unless a point below changes one.

1. **Version and database.** Runner 0.4.0 writes a new database, exp2_c2_v0_4_0.db. Its outputs are tagged diagnostic only, and earlier databases are left untouched.
2. **Model.** The model ID and revision are as in section 2. The model is downloaded once, pinned to that revision, and loaded from local files only. The runner refuses a snapshot of any other revision and records the SHA-256 of every model file.
3. **Precision and device, with no fallback.** The model loads in bfloat16, on the CPU, with no device map and no offloading to disk. After loading, the runner checks that every parameter is bfloat16 and on the CPU, and refuses to continue otherwise. It never falls back to float32, another precision or another device. Logits are stored as float32, and margins are computed in float64, as before.
4. **Memory, in GiB.** Before loading, the runner reads the available physical memory and refuses to start below 17 GiB (2^30 bytes each). It records available memory, and the runner's own memory use, before loading, after loading and after each of the first five calls, in the database and on screen. The floor is provisional: whether the 7B runs well on Ben's processor is unknown until it does.
5. **Logits from the generation call itself.** This replaces the separate forward pass used through 0.3.3.
    - Generation is called with `return_dict_in_generate=True` and `output_logits=True`.
    - In transformers 5.27.0, the logits this returns for the first step are recorded before any logits processor is applied. They become the stored logits and the basis for the margin.
    - The decoding check compares the first generated token with their argmax and keeps the existing hard stop and void.
    - Added in 0.2: generation also returns the processed scores (`output_scores=True`). At the first step the runner requires them to equal the raw logits exactly. If they differ, a processor acted and the run is voided. The check therefore rests on what happens at run time, not on a reading of the library's source.
    - Reason: the check and the answer then come from one computation. Two passes at half precision could disagree on a near-tie and void a valid run. One pass also roughly halves the work per call on a slow CPU.
6. **Unchanged from 0.3.3:**
    - the generation configuration is built from scratch and replaces the model's own, so nothing in the 7B's own generation_config.json applies;
    - the processor check must run and find nothing;
    - each label must encode as single tokens with the same IDs as condition 1's: X = [55, 1599] and Y = [56, 809];
    - the complete-response validity rule;
    - resuming with the settings check and the sessions table;
    - separate dry-run and execution modes.
7. **Chat template.** The dry run loads the tokenizer only, without the model. It prints the label token IDs and the chat-template hash. It compares the hash with that of condition 1's template, computed from the 3B's tokenizer files already on Ben's computer. If the hashes differ, the runner stops so the difference can be reviewed.
8. **Reference check.** All 144 prompts must match C2_entry_reference_prompts.csv by id, and the system message must match runner 0.3.3's. Each answer key is recomputed from the numbers in its prompt. If any check fails, the runner refuses to start.
9. **Timing.** The runner prints each call's time and, after the first five calls, an estimate of the total.
10. **Summary.** The summary gives:
    - the D1 and D2 cells with pass or fail;
    - the verdict on the test, worded as in section 4;
    - the measures of section 5;
    - the comparison with condition 1, taken from the reference file's own column so that no older database is needed for it;
    - a listing of every prompt with its answer.
11. **Starting.** The test runs only in execution mode, after Ben's go-ahead and after Lumen and Claude have checked the runner and its complete dry run.

## 7. Practical notes for Ben

- **Downloads.** The tokenizer-only dry run needs the 7B's tokenizer and configuration files, about 11.5 MB. The full model is about 15.2 GB (14.2 GiB), free from Hugging Face. Each is downloaded once, pinned to the revision above, and only when you decide. After that the runner works offline.
- **Memory.** Close other programs before the run. The runner refuses to start if less than 17 GiB is free, and shows what it found.
- **Time.** How long a call takes at bfloat16 on your processor is unknown until it runs, so the first five calls give an estimate. An interrupted run resumes where it stopped, so it can be split across evenings.

## 8. Lumen's decisions (20 December 2026)

| Question | Decision |
|---|---|
| Qwen2.5-7B-Instruct at bfloat16 on Ben's CPU as condition 2? | Approved, subject to hardware compatibility. |
| Logits taken from the generation call itself? | Approved, with the runtime verification kept. |
| Is 17 GB the right memory floor? | Accepted provisionally, in GiB, with memory recorded after loading and during the first five calls, and no silent fallback. |
| Precision control before any baseline? | Yes, if condition 2 passes. |
| Stop if the chat template differs? | Yes. The difference is reviewed before proceeding. |

Lumen also verified the reference file independently: 144 of 144 prompts, answer keys and condition 1 answers matched the originals, the execution order matched, and a reconstruction gave the same SHA-256.

## 9. Provenance

- **Decisions:** the choice of a larger model was Ben's, after D2; the choice of this model and this machine was also Ben's, on 20 December 2026, following Claude's recommendation.
- **The models:** the 7B's revision, licence and file sizes come from its Hugging Face page. The 3B's licence comes from its own page.
- **The runner change:** the behaviour of `output_logits` in requirement 5 was read in the source of transformers 5.27.0.
- **The reference file:** built from Ben's runner 0.3.2 dry-run files and the D2 summary, and checked as section 3 describes.
- **Review:** Lumen reviewed draft 0.1 on 20 December 2026 and approved it with the qualifications listed in Changes in 0.2.
- **Drafting:** Claude drafted this protocol and its revision.
