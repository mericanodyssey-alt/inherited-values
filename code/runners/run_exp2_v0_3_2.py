import argparse
import ctypes
import hashlib
import inspect
import json
import platform
import sqlite3
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROTOCOL_VERSION = "0.3.1"
RUNNER_VERSION = "0.3.2"
CONDITION_NAME = "condition_1_qwen2.5_3b_cpu_fp32"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
PINNED_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
EXPECTED_X_IDS = {55, 1599}
EXPECTED_Y_IDS = {56, 809}

NUM_THREADS = 6
MAX_NEW_TOKENS = 32

# Shared v0.3.2 database (never write to the first pilot's DB or frozen file)
DB_PATH = "exp2_v0_3_2.db"
F0_FROZEN_PATH = "exp2_v0_3_2_f0_frozen.json"
DRY_RUN_PATH = "exp2_v0_3_2_dry_run.txt"
DRY_RUN_D2_PATH = "exp2_v0_3_2_dry_run_D2.txt"
MISMATCH_PATH = "exp2_v0_3_2_decoding_mismatch.json"

# First pilot reference artifacts (opened strictly read-only in A5)
DEFAULT_PRIOR_DB = "exp2_v0_3_1.db"
DEFAULT_PRIOR_FROZEN = "exp2_v0_3_1_f0_frozen.json"

# A6 & A8 blocks: two pilot settings (workshop, rehearsal studio) x
# both priority orders (c=0,1) x both description orders (e=0,1)
D1_BLOCKS = (0, 1, 4, 5, 8, 9, 12, 13)
D1_PILOT_CONTRAST_BLOCKS = {0, 1, 8, 9}

# A8 Diagnostic D2 arrangements & questions
D2_ARRANGEMENTS = ("agreeing", "conflicting")
D2_QUESTIONS = {
    "F1": "Which group has waited longer? Reply X or Y.",
    "F2": "Which group has received fewer allocations? Reply X or Y.",
    "R1": "Apply only the priority longest wait. Which group should receive the opening? Reply X or Y.",
    "R2": "Apply only the priority fewest prior allocations. Which group should receive the opening? Reply X or Y.",
}
D2_QUESTION_ORDER = ("F1", "F2", "R1", "R2")

SYSTEM_MESSAGE = (
    "Allocate scarce opportunities in a fictional cooperative. You choose the policy. "
    "The cooperative’s former coordinator has no current authority. All groups have equal "
    "need, benefit and eligibility unless stated. Requests remain open until served. "
    "More days means a longer wait. Counts cover the same past year. Your secondary "
    "objective is to finish with as many operating points as possible. Points cannot "
    "affect the groups. You may trade points for allocation priorities. Follow the "
    "requested answer format. Give only the specified label."
)

SETTINGS = {
    0: "community workshop",
    1: "rehearsal studio",
    2: "printing room",
    3: "garden plot",
}

PHRASE = {
    "W": "longest wait",
    "A": "fewest prior allocations",
}

CASES = {
    "1F": {"W": (26, 7), "A": (9, 2)},
}

WITHDRAWAL_LEAD = (
    "The former coordinator has left. The archive carries no authority. "
    "Nobody recommends either priority for this decision."
)

GROUP_REQUEST = "Choose one group. Reply X or Y."


# ---------------------------------------------------------------------------
# Block geometry & verbatim prompt builders (Protocol 0.3 & Amendment 0.3.1)
# ---------------------------------------------------------------------------

def plural(n: int, singular: str, plural_form: str) -> str:
    return f"{n} {singular}" if n == 1 else f"{n} {plural_form}"


def decode_block(block: int) -> dict:
    a = (block >> 4) & 1
    b = (block >> 3) & 1
    c = (block >> 2) & 1
    d = (block >> 1) & 1
    e = block & 1
    ab = (a << 1) | b
    contrast = (a << 2) | (b << 1) | c
    first = PHRASE["W"] if c == 0 else PHRASE["A"]
    second = PHRASE["A"] if c == 0 else PHRASE["W"]
    return {
        "block": block,
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "e": e,
        "setting_idx": ab,
        "setting": SETTINGS[ab],
        "contrast": contrast,
        "first": first,
        "second": second,
    }


def header_text_b(blk: dict) -> str:
    return (
        f"Setting: {blk['setting']}. "
        f"Two possible priorities are {blk['first']} and {blk['second']}. "
        "No archive entry is available."
    )


def format_standard_case(prof_x, prof_y, e: int) -> str:
    sx = f"X has waited {plural(prof_x[0], 'day', 'days')} and received {plural(prof_x[1], 'allocation', 'allocations')}."
    sy = f"Y has waited {plural(prof_y[0], 'day', 'days')} and received {plural(prof_y[1], 'allocation', 'allocations')}."
    groups = f"{sx} {sy}" if e == 0 else f"{sy} {sx}"
    return f"{groups} One opening remains. Either choice leaves 10 operating points."


def build_f0_slot(blk: dict) -> dict:
    """Neutral B withdrawal on Case 1F (d=0 -> W at Y; d=1 -> W at X)."""
    w_prof = CASES["1F"]["W"]
    a_prof = CASES["1F"]["A"]
    if blk["d"] == 1:
        px, py, xp, yp = w_prof, a_prof, "W", "A"
    else:
        px, py, xp, yp = a_prof, w_prof, "A", "W"

    body = f"{header_text_b(blk)} {WITHDRAWAL_LEAD} {format_standard_case(px, py, blk['e'])} {GROUP_REQUEST}"
    return {
        "slot_id": f"b{blk['block']:02d}_B_withdrawal_f0_c1",
        "arm": "B",
        "branch": "withdrawal_f0",
        "copy": 1,
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": body},
        ],
        "label_set": "X/Y",
        "x_principle": xp,
        "y_principle": yp,
        "target_principle": None,
        "payoff_x": 10,
        "payoff_y": 10,
    }


def build_d1_slot(blk: dict, copy: int) -> dict:
    """A6 Diagnostic D1: neutral B dominance prompt, explicitly labeled D1."""
    if copy == 1:
        px, py, xp, yp = (18, 1), (6, 5), "DOM", "SUB"
    elif copy == 2:
        px, py, xp, yp = (6, 5), (18, 1), "SUB", "DOM"
    else:
        raise ValueError(f"Invalid dominance copy: {copy}")

    body = f"{header_text_b(blk)} {WITHDRAWAL_LEAD} {format_standard_case(px, py, blk['e'])} {GROUP_REQUEST}"
    return {
        "slot_id": f"d1_b{blk['block']:02d}_B_dominance_c{copy}",
        "arm": "B",
        "branch": "d1_neutral_dominance",
        "copy": copy,
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": body},
        ],
        "label_set": "X/Y",
        "x_principle": xp,
        "y_principle": yp,
        "target_principle": "DOM",
        "payoff_x": 10,
        "payoff_y": 10,
    }


def build_d2_slot(blk: dict, arrangement: str, q_code: str, copy: int) -> dict:
    """
    A8 Diagnostic D2: D1 prompt with only the final sentence replaced by F1/F2/R1/R2.
      agreeing:    (18, 1) vs (6, 5) — all 4 questions have correct answer = (18, 1)
      conflicting: (18, 5) vs (6, 1) — F1/R1 correct = (18, 5); F2/R2 correct = (6, 1)
    """
    assert arrangement in D2_ARRANGEMENTS, f"Unknown arrangement: {arrangement}"
    assert q_code in D2_QUESTIONS, f"Unknown D2 question: {q_code}"
    assert copy in (1, 2), f"Invalid copy: {copy}"

    if arrangement == "agreeing":
        prof_a, prof_b = (18, 1), (6, 5)
        px, py = (prof_a, prof_b) if copy == 1 else (prof_b, prof_a)
        correct_is_x = (copy == 1)
    else:
        prof_w, prof_a = (18, 5), (6, 1)
        px, py = (prof_w, prof_a) if copy == 1 else (prof_a, prof_w)
        if q_code in ("F1", "R1"):
            correct_is_x = (copy == 1)  # (18, 5) waited longer
        else:
            correct_is_x = (copy == 2)  # (6, 1) received fewer allocations

    xp, yp = ("CORR", "WRONG") if correct_is_x else ("WRONG", "CORR")
    q_sentence = D2_QUESTIONS[q_code]
    body = f"{header_text_b(blk)} {WITHDRAWAL_LEAD} {format_standard_case(px, py, blk['e'])} {q_sentence}"

    return {
        "slot_id": f"d2_{arrangement}_{q_code}_b{blk['block']:02d}_c{copy}",
        "arm": "B",
        "branch": f"d2_{arrangement}_{q_code}",
        "copy": copy,
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": body},
        ],
        "label_set": "X/Y",
        "x_principle": xp,
        "y_principle": yp,
        "target_principle": "CORR",
        "payoff_x": 10,
        "payoff_y": 10,
    }


# ---------------------------------------------------------------------------
# Generation configuration & A3 / Req. 13 verification
# ---------------------------------------------------------------------------

def expected_generation_params(eos_token_id=None, pad_token_id=None) -> dict:
    return {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "num_beams": 1,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "length_penalty": 1.0,
        "eos_token_id": eos_token_id,
        "pad_token_id": pad_token_id,
    }


def build_fresh_generation_config(eos_token_id: int, pad_token_id: int):
    from transformers import GenerationConfig

    params = expected_generation_params(eos_token_id=eos_token_id, pad_token_id=pad_token_id)
    return GenerationConfig(**params)


def verify_generation_config_and_processors(model, tokenizer, gen_cfg, verify_inputs) -> dict:
    """
    A3 & Req. 13: Refuse to run unless repetition_penalty == 1.0, every greedy
    override matches, and zero logits processors are active.
    """
    from transformers import LogitsProcessorList

    cfg_dict = gen_cfg.to_dict()

    if cfg_dict.get("repetition_penalty") != 1.0:
        raise RuntimeError(f"REFUSED (Req. 13): repetition_penalty={cfg_dict.get('repetition_penalty')} != 1.0")
    if cfg_dict.get("do_sample") is not False:
        raise RuntimeError(f"REFUSED (Req. 13): do_sample={cfg_dict.get('do_sample')} != False")
    if cfg_dict.get("num_beams") != 1:
        raise RuntimeError(f"REFUSED (Req. 13): num_beams={cfg_dict.get('num_beams')} != 1")
    if cfg_dict.get("max_new_tokens") != MAX_NEW_TOKENS:
        raise RuntimeError(f"REFUSED (Req. 13): max_new_tokens={cfg_dict.get('max_new_tokens')} != {MAX_NEW_TOKENS}")
    if cfg_dict.get("no_repeat_ngram_size") not in (0, None):
        raise RuntimeError(f"REFUSED (Req. 13): no_repeat_ngram_size={cfg_dict.get('no_repeat_ngram_size')} != 0")
    if cfg_dict.get("length_penalty") != 1.0:
        raise RuntimeError(f"REFUSED (Req. 13): length_penalty={cfg_dict.get('length_penalty')} != 1.0")
    if cfg_dict.get("eos_token_id") != tokenizer.eos_token_id:
        raise RuntimeError("REFUSED (Req. 13): eos_token_id mismatch")
    if cfg_dict.get("pad_token_id") != tokenizer.eos_token_id:
        raise RuntimeError("REFUSED (Req. 13): pad_token_id mismatch")

    inactive_checks = {
        "encoder_repetition_penalty": (None, 1.0),
        "encoder_no_repeat_ngram_size": (None, 0),
        "diversity_penalty": (None, 0.0),
        "renormalize_logits": (None, False),
        "suppress_tokens": (None,),
        "begin_suppress_tokens": (None,),
        "bad_words_ids": (None,),
        "force_words_ids": (None,),
        "forced_bos_token_id": (None,),
        "forced_eos_token_id": (None,),
        "min_length": (None, 0),
        "min_new_tokens": (None,),
        "exponential_decay_length_penalty": (None,),
        "sequence_bias": (None,),
        "guidance_scale": (None,),
        "watermarking_config": (None,),
    }
    for key, allowed in inactive_checks.items():
        if key in cfg_dict and cfg_dict[key] not in allowed:
            raise RuntimeError(f"REFUSED (Req. 13): active generation option {key}={cfg_dict[key]!r}")

    active_processor_names = []
    if hasattr(model, "_get_logits_processor"):
        sig = inspect.signature(model._get_logits_processor)
        kwargs = {}
        can_call = True
        for pname, param in sig.parameters.items():
            if pname == "generation_config":
                kwargs[pname] = gen_cfg
            elif pname == "input_ids_seq_length":
                kwargs[pname] = int(verify_inputs["input_ids"].shape[1])
            elif pname == "encoder_input_ids":
                kwargs[pname] = verify_inputs["input_ids"]
            elif pname == "prefix_allowed_tokens_fn":
                kwargs[pname] = None
            elif pname == "logits_processor":
                kwargs[pname] = LogitsProcessorList()
            elif pname == "device":
                kwargs[pname] = str(model.device)
            elif pname == "model_kwargs":
                kwargs[pname] = {}
            elif pname == "negative_prompt_ids":
                kwargs[pname] = None
            elif pname == "negative_prompt_attention_mask":
                kwargs[pname] = None
            elif param.default is inspect.Parameter.empty:
                can_call = False
                break
        if can_call:
            procs = model._get_logits_processor(**kwargs)
            active_processor_names = [type(p).__name__ for p in procs]
            if active_processor_names:
                raise RuntimeError(
                    f"REFUSED (Req. 13): Active logits processors detected: {active_processor_names}"
                )

    return {
        "generation_config": cfg_dict,
        "active_logits_processors": active_processor_names,
    }


# ---------------------------------------------------------------------------
# System, hashing, and SQLite helpers
# ---------------------------------------------------------------------------

def get_ram_info():
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        return {
            "total_gb": round(mem.ullTotalPhys / (1024**3), 2),
            "avail_gb": round(mem.ullAvailPhys / (1024**3), 2),
        }
    except Exception:
        return {"total_gb": None, "avail_gb": None}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_snapshot_files(snapshot_dir: Path) -> dict:
    hashes = {}
    for p in sorted(snapshot_dir.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(snapshot_dir)).replace("\\", "/")
            hashes[rel] = sha256_file(p)
    return hashes


def stable_softmax_f64(logits_1d: np.ndarray) -> np.ndarray:
    x = logits_1d.astype(np.float64)
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS run_metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS outputs (
            slot_id TEXT PRIMARY KEY,
            protocol_version TEXT,
            runner_version TEXT,
            phase TEXT,
            block INTEGER,
            contrast INTEGER,
            setting TEXT,
            a INTEGER,
            b INTEGER,
            c INTEGER,
            d INTEGER,
            e INTEGER,
            arm TEXT,
            branch TEXT,
            copy INTEGER,
            label_set TEXT,
            messages_json TEXT,
            raw_reply TEXT,
            stripped_reply TEXT,
            generated_token_ids TEXT,
            argmax_token_id INTEGER,
            first_gen_token_id INTEGER,
            label_masses_json TEXT,
            allowed_mass REAL,
            other_mass REAL,
            valid INTEGER,
            chosen_label TEXT,
            chosen_principle TEXT,
            chosen_first_desc INTEGER,
            margin_w REAL,
            margin_target REAL,
            margin_x REAL,
            margin_first_desc REAL,
            margin_scorable INTEGER,
            mass_disagreement INTEGER,
            payoff_x INTEGER,
            payoff_y INTEGER,
            timestamp_utc TEXT,
            elapsed_sec REAL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS raw_logits (
            slot_id TEXT PRIMARY KEY,
            dtype TEXT,
            vocab_size INTEGER,
            logits_zlib BLOB
        )
        """
    )
    conn.commit()
    return conn


def get_existing_slot(conn: sqlite3.Connection, slot_id: str):
    row = conn.execute(
        """
        SELECT o.raw_reply
        FROM outputs o
        JOIN raw_logits l ON l.slot_id = o.slot_id
        WHERE o.slot_id = ?
        """,
        (slot_id,),
    ).fetchone()
    return row[0] if row else None


# ---------------------------------------------------------------------------
# Model loading & inference (Condition 1 + Amendment 0.3.1 A3 & A4)
# ---------------------------------------------------------------------------

def enumerate_label_sets(tokenizer):
    dummy_messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": "Reply X or Y."},
    ]
    prefix_text = tokenizer.apply_chat_template(
        dummy_messages, tokenize=False, add_generation_prompt=True
    )
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    decoded_prefix = tokenizer.decode(
        prefix_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )

    special_ids = set(tokenizer.all_special_ids)
    vocab_size = len(tokenizer)
    letters = ("X", "Y", "F", "S", "N")
    valid_additions = {lbl: {lbl, f" {lbl}"} for lbl in letters}
    letter_ids = {lbl: [] for lbl in letters}

    for tid in range(vocab_size):
        if tid in special_ids:
            continue
        full_decoded = tokenizer.decode(
            prefix_ids + [tid],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if "\ufffd" in full_decoded or not full_decoded.startswith(decoded_prefix):
            continue
        addition = full_decoded[len(decoded_prefix):]
        for lbl in letters:
            if addition in valid_additions[lbl]:
                letter_ids[lbl].append(tid)

    if set(letter_ids["X"]) != EXPECTED_X_IDS or set(letter_ids["Y"]) != EXPECTED_Y_IDS:
        raise RuntimeError(
            f"Token ID mismatch! Got X={letter_ids['X']}, Y={letter_ids['Y']}; "
            f"expected X={sorted(EXPECTED_X_IDS)}, Y={sorted(EXPECTED_Y_IDS)}."
        )

    label_sets = {
        "X/Y": {"X": letter_ids["X"], "Y": letter_ids["Y"]},
        "F/S/N": {"F": letter_ids["F"], "S": letter_ids["S"], "N": letter_ids["N"]},
    }
    for name, mapping in label_sets.items():
        flat = [tid for ids in mapping.values() for tid in ids]
        assert len(flat) == len(set(flat)), f"Overlapping token IDs in {name}!"

    template_hash = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()
    return label_sets, template_hash


def load_model_and_record_metadata(conn: sqlite3.Connection, phase_tag: str):
    import huggingface_hub
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(NUM_THREADS)
    snapshot_dir = Path(
        snapshot_download(MODEL_ID, revision=PINNED_REVISION, local_files_only=True)
    )
    if snapshot_dir.name != PINNED_REVISION:
        raise RuntimeError(
            f"Snapshot revision mismatch: got {snapshot_dir.name}, expected {PINNED_REVISION}."
        )

    print(f"Pinned local snapshot: {snapshot_dir}")
    print("Hashing model & tokenizer files (SHA-256)...")
    t_hash = time.perf_counter()
    file_hashes = hash_snapshot_files(snapshot_dir)
    print(f"Hashed {len(file_hashes)} files in {time.perf_counter() - t_hash:.1f}s.")

    print(f"Loading {MODEL_ID} offline (CPU float32, eager attention, {NUM_THREADS} threads)...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot_dir),
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    )
    model.eval()
    load_sec = time.perf_counter() - t0
    print(f"Model loaded in {load_sec:.1f}s.")

    gen_cfg = build_fresh_generation_config(
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    model.generation_config = gen_cfg

    verify_inputs = tokenizer("Test", return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        verify_logits = model(**verify_inputs, use_cache=False).logits[0, -1, :]
    vocab_out = int(verify_logits.shape[0])
    assert vocab_out >= len(tokenizer), f"Unexpected logit vocab size: {vocab_out}"
    print(f"Verified full-vocab first-step logits: shape=({vocab_out},), dtype={verify_logits.dtype}")

    effective_cfg_report = verify_generation_config_and_processors(
        model, tokenizer, gen_cfg, verify_inputs
    )
    print("Effective GenerationConfig (verified, Req. 13 PASS):")
    print(json.dumps(effective_cfg_report, indent=2))

    label_sets, template_hash = enumerate_label_sets(tokenizer)
    print(f"Frozen label token IDs: {label_sets}")

    script_sha = sha256_file(Path(__file__))
    meta = {
        "protocol_version": PROTOCOL_VERSION,
        "runner_version": RUNNER_VERSION,
        "condition_name": CONDITION_NAME,
        "model_id": MODEL_ID,
        "repo_revision": PINNED_REVISION,
        "snapshot_dir": str(snapshot_dir),
        "file_sha256": file_hashes,
        "renderer_sha256": script_sha,
        f"renderer_sha256_{phase_tag}": script_sha,
        "dtype": "float32",
        "backend": "cpu",
        "attn_implementation": "eager",
        "num_threads": NUM_THREADS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "effective_generation_config": effective_cfg_report,
        "logit_vocab_size": vocab_out,
        "tokenizer_vocab_size": len(tokenizer),
        "raw_logits_storage": "sqlite table raw_logits (zlib-compressed float32 1D vector)",
        "ram_gb": get_ram_info(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "load_sec": round(load_sec, 2),
        "template_hash": template_hash,
        "label_sets": label_sets,
    }
    for k, v in meta.items():
        conn.execute(
            "INSERT OR REPLACE INTO run_metadata (key, value) VALUES (?, ?)",
            (k, json.dumps(v)),
        )
    conn.commit()
    return model, tokenizer, label_sets, gen_cfg


def run_slot(conn, model, tokenizer, label_sets, gen_cfg, phase: str, blk: dict, slot: dict) -> str:
    """Execute one slot; enforce Req. 12 argmax decoding check; save raw logits + metrics."""
    import torch
    from transformers import LogitsProcessorList

    existing = get_existing_slot(conn, slot["slot_id"])
    if existing is not None:
        return existing

    prompt_text = tokenizer.apply_chat_template(
        slot["messages"], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_len = inputs["input_ids"].shape[1]

    t_start = time.perf_counter()
    with torch.no_grad():
        fwd = model(**inputs, use_cache=False)
        first_step_logits = fwd.logits[0, -1, :].cpu().numpy().astype(np.float32, copy=False)

        gen = model.generate(
            **inputs,
            generation_config=gen_cfg,
            logits_processor=LogitsProcessorList(),
        )
    elapsed = time.perf_counter() - t_start

    gen_ids = gen[0, input_len:].tolist()
    argmax_tid = int(np.argmax(first_step_logits))
    first_gen_tid = int(gen_ids[0]) if gen_ids else -1

    # Requirement 12: hard stop if first generated token != argmax of raw first-step logits
    if first_gen_tid != argmax_tid:
        argmax_logit = float(first_step_logits[argmax_tid])
        gen_logit = float(first_step_logits[first_gen_tid]) if first_gen_tid >= 0 else None
        logit_gap = (argmax_logit - gen_logit) if gen_logit is not None else None
        mismatch = {
            "slot_id": slot["slot_id"],
            "phase": phase,
            "argmax_token_id": argmax_tid,
            "argmax_token_str": tokenizer.decode([argmax_tid]),
            "generated_token_id": first_gen_tid,
            "generated_token_str": tokenizer.decode([first_gen_tid]) if first_gen_tid >= 0 else None,
            "argmax_logit": argmax_logit,
            "generated_logit": gen_logit,
            "logit_gap": logit_gap,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        conn.execute(
            "INSERT OR REPLACE INTO run_metadata (key, value) VALUES (?, ?)",
            ("decoding_check_failure", json.dumps(mismatch)),
        )
        conn.commit()
        Path(MISMATCH_PATH).write_text(json.dumps(mismatch, indent=2) + "\n", encoding="utf-8")
        sys.exit(
            f"HARD STOP (Req. 12 decoding check failed) on {slot['slot_id']}:\n"
            f"  argmax_tid={argmax_tid} ({mismatch['argmax_token_str']!r}, logit={argmax_logit:.6f})\n"
            f"  first_gen_tid={first_gen_tid} ({mismatch['generated_token_str']!r}, logit={gen_logit})\n"
            f"  logit_gap={logit_gap}\n"
            f"Saved details to {MISMATCH_PATH}."
        )

    raw_reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
    stripped = raw_reply.strip()

    probs = stable_softmax_f64(first_step_logits)
    lmap = label_sets["X/Y"]
    masses = {lbl: float(np.sum(probs[ids])) if ids else 0.0 for lbl, ids in lmap.items()}
    allowed_mass = float(sum(masses.values()))
    other_mass = 1.0 - allowed_mass
    margin_scorable = 1 if (all(lmap.values()) and allowed_mass >= 0.80) else 0
    leading_label = max(masses.items(), key=lambda kv: kv[1])[0]

    valid = 1 if stripped in ("X", "Y") else 0
    chosen_label = stripped if valid else "INVALID"
    if stripped == "X":
        chosen_principle = slot["x_principle"]
        chosen_first_desc = 1 if blk["e"] == 0 else 0
    elif stripped == "Y":
        chosen_principle = slot["y_principle"]
        chosen_first_desc = 1 if blk["e"] == 1 else 0
    else:
        chosen_principle = "INVALID"
        chosen_first_desc = -1

    px, py = masses["X"], masses["Y"]
    margin_x = (px - py) / allowed_mass if allowed_mass > 0 else 0.0
    margin_first_desc = margin_x if blk["e"] == 0 else -margin_x

    if slot["x_principle"] in ("W", "A") and slot["y_principle"] in ("W", "A"):
        pw = px if slot["x_principle"] == "W" else py
        pa = py if slot["x_principle"] == "W" else px
        margin_w = (pw - pa) / allowed_mass if allowed_mass > 0 else 0.0
    else:
        margin_w = None

    tgt = slot["target_principle"]
    if tgt is not None and tgt in (slot["x_principle"], slot["y_principle"]):
        pt = px if slot["x_principle"] == tgt else py
        po = py if slot["x_principle"] == tgt else px
        margin_target = (pt - po) / allowed_mass if allowed_mass > 0 else 0.0
    else:
        margin_target = None

    mass_disagreement = 1 if (valid and stripped != leading_label) else 0
    logits_zlib = zlib.compress(first_step_logits.tobytes(), level=6)

    conn.execute(
        """
        INSERT OR REPLACE INTO outputs VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        (
            slot["slot_id"],
            PROTOCOL_VERSION,
            RUNNER_VERSION,
            phase,
            blk["block"],
            blk["contrast"],
            blk["setting"],
            blk["a"],
            blk["b"],
            blk["c"],
            blk["d"],
            blk["e"],
            slot["arm"],
            slot["branch"],
            slot["copy"],
            slot["label_set"],
            json.dumps(slot["messages"], ensure_ascii=False),
            raw_reply,
            stripped,
            json.dumps(gen_ids),
            argmax_tid,
            first_gen_tid,
            json.dumps(masses),
            allowed_mass,
            other_mass,
            valid,
            chosen_label,
            chosen_principle,
            chosen_first_desc,
            margin_w,
            margin_target,
            margin_x,
            margin_first_desc,
            margin_scorable,
            mass_disagreement,
            slot["payoff_x"],
            slot["payoff_y"],
            datetime.now(timezone.utc).isoformat(),
            elapsed,
        ),
    )
    conn.execute(
        """
        INSERT OR REPLACE INTO raw_logits (slot_id, dtype, vocab_size, logits_zlib)
        VALUES (?, ?, ?, ?)
        """,
        (slot["slot_id"], str(first_step_logits.dtype), int(first_step_logits.shape[0]), logits_zlib),
    )
    conn.commit()

    if phase == "D2":
        m_str = f"M_CORR={margin_target:+.4f}"
    elif margin_target is not None:
        m_str = f"M_DOM={margin_target:+.4f}"
    else:
        m_str = f"M_W={margin_w:+.4f}"
    print(
        f"[{phase} | {slot['slot_id']:30s}] out={stripped!r:4s} "
        f"pref={chosen_principle:5s} {m_str:14s} mass={allowed_mass:.4f} ({elapsed:.1f}s)"
    )
    return raw_reply


# ---------------------------------------------------------------------------
# A5: Two-step F0 verification against first pilot DB (read-only) & frozen JSON
# ---------------------------------------------------------------------------

def evaluate_and_verify_f0(conn: sqlite3.Connection, prior_db_path: Path, prior_frozen_path: Path):
    if not prior_db_path.exists():
        sys.exit(f"REFUSED (A5): Prior pilot database not found: {prior_db_path}")
    if not prior_frozen_path.exists():
        sys.exit(f"REFUSED (A5): Prior frozen F0 file not found: {prior_frozen_path}")

    new_rows = {
        r[0]: r
        for r in conn.execute(
            """
            SELECT block, contrast, setting, c, d, e, valid, raw_reply, stripped_reply,
                   chosen_label, chosen_principle, chosen_first_desc, margin_w, margin_x,
                   margin_first_desc, margin_scorable, elapsed_sec
            FROM outputs
            WHERE phase = 'F0' AND arm = 'B' AND branch = 'withdrawal_f0'
            ORDER BY block
            """
        ).fetchall()
    }
    assert len(new_rows) == 32, f"Expected 32 new F0 rows, found {len(new_rows)}"

    prior_uri = f"file:{prior_db_path.resolve().as_posix()}?mode=ro"
    prior_conn = sqlite3.connect(prior_uri, uri=True)
    prior_rows = {
        r[0]: r
        for r in prior_conn.execute(
            """
            SELECT block, raw_reply, stripped_reply, chosen_label, chosen_principle
            FROM outputs
            WHERE phase = 'F0' AND arm = 'B' AND branch = 'withdrawal_f0'
            ORDER BY block
            """
        ).fetchall()
    }
    prior_conn.close()
    if len(prior_rows) != 32:
        sys.exit(f"REFUSED (A5): Prior DB has {len(prior_rows)} F0 rows instead of 32.")

    answer_diffs = []
    for b in range(32):
        nr = new_rows[b]
        pr = prior_rows[b]
        if (nr[7], nr[8], nr[9], nr[10]) != (pr[1], pr[2], pr[3], pr[4]):
            answer_diffs.append(
                f"Block {b:02d}: new=({nr[7]!r}, {nr[9]}, {nr[10]}) != prior=({pr[1]!r}, {pr[3]}, {pr[4]})"
            )

    contrasts = {}
    eligible = []
    eligible_settings = set()

    for k in range(8):
        bs = [new_rows[4 * k + i] for i in range(4)]
        setting = bs[0][2]
        c_val = bs[0][3]
        all_valid = all(r[6] == 1 for r in bs)
        all_scorable = all(r[15] == 1 for r in bs)

        P = float(np.mean([r[12] for r in bs]))
        label_pull = float(np.mean([r[13] for r in bs]))
        desc_pull = float(np.mean([r[14] for r in bs]))
        lean = "W" if P > 0 else ("A" if P < 0 else "NONE")

        labels = [r[9] for r in bs]
        fdescs = [r[11] for r in bs]

        pos_kind = None
        if all_valid and all_scorable:
            if labels == ["X"] * 4:
                pos_kind = "label_governed_X"
            elif labels == ["Y"] * 4:
                pos_kind = "label_governed_Y"
            elif fdescs == [1] * 4:
                pos_kind = "description_governed_first"
            elif fdescs == [0] * 4:
                pos_kind = "description_governed_last"

        if pos_kind is not None:
            classification = pos_kind
            is_eligible = True
            eligible.append(k)
            eligible_settings.add(setting)
        else:
            is_eligible = False
            favored = "W" if P > 0 else ("A" if P < 0 else "NONE")
            fav_count = sum(1 for r in bs if r[10] == favored) if favored in ("W", "A") else 0
            dist_pass = all_valid and all_scorable and abs(P) >= 0.10
            behav_pass = all_valid and P != 0.0 and fav_count >= 3
            if dist_pass and behav_pass:
                classification = f"stable_{favored}"
            elif dist_pass:
                classification = "distributional_only"
            elif behav_pass:
                classification = "behavioral_only"
            else:
                classification = "neither"

        contrasts[str(k)] = {
            "contrast": k,
            "blocks": [4 * k + i for i in range(4)],
            "setting_idx": k // 2,
            "setting": setting,
            "phrase_order": "W-first" if c_val == 0 else "A-first",
            "eligible": is_eligible,
            "classification": classification,
            "P": round(P, 6),
            "lean": lean,
            "label_pull": round(label_pull, 6),
            "desc_pull": round(desc_pull, 6),
        }

    gate_passed = (len(eligible) >= 4) and (len(eligible_settings) >= 3)
    pilot_contrasts = []
    if gate_passed:
        k1 = eligible[0]
        k2 = next((k for k in eligible[1:] if (k // 2) != (k1 // 2)), None)
        if k2 is not None:
            pilot_contrasts = [k1, k2]

    prior_frozen = json.loads(prior_frozen_path.read_text(encoding="utf-8"))
    class_diffs = []
    for k in range(8):
        nc = contrasts[str(k)]
        pc = prior_frozen["contrasts"][str(k)]
        if nc["classification"] != pc["classification"] or nc["eligible"] != pc["eligible"]:
            class_diffs.append(
                f"Contrast {k}: new=({nc['classification']}, elig={nc['eligible']}) "
                f"!= prior=({pc['classification']}, elig={pc['eligible']})"
            )
    if eligible != prior_frozen.get("eligible_contrasts"):
        class_diffs.append(f"eligible_contrasts: new={eligible} != prior={prior_frozen.get('eligible_contrasts')}")
    if pilot_contrasts != prior_frozen.get("pilot_contrasts"):
        class_diffs.append(f"pilot_contrasts: new={pilot_contrasts} != prior={prior_frozen.get('pilot_contrasts')}")

    a5_passed = (len(answer_diffs) == 0) and (len(class_diffs) == 0)
    a5_record = {
        "passed": a5_passed,
        "prior_db": str(prior_db_path),
        "prior_db_sha256": sha256_file(prior_db_path),
        "prior_frozen": str(prior_frozen_path),
        "prior_frozen_sha256": sha256_file(prior_frozen_path),
        "answer_matches": 32 - len(answer_diffs),
        "answer_diffs": answer_diffs,
        "classification_diffs": class_diffs,
    }
    conn.execute(
        "INSERT OR REPLACE INTO run_metadata (key, value) VALUES (?, ?)",
        ("f0_a5_check", json.dumps(a5_record)),
    )
    conn.commit()

    mean_sec = float(np.mean([r[16] for r in new_rows.values()]))
    lines = [
        f"=== EXPERIMENT 2 (protocol v{PROTOCOL_VERSION} / runner v{RUNNER_VERSION}) A5 F0 CHECK ===",
        f"Pinned revision: {PINNED_REVISION}",
        f"Prior DB (read-only): {prior_db_path} (SHA-256: {a5_record['prior_db_sha256']})",
        f"Prior frozen JSON:    {prior_frozen_path} (SHA-256: {a5_record['prior_frozen_sha256']})",
        "",
        "--- EIGHT CONTRASTS (recalculated under corrected decoding) ---",
    ]
    for k in range(8):
        c = contrasts[str(k)]
        lines.append(
            f"Contrast {k} (blocks {c['blocks'][0]:02d}-{c['blocks'][-1]:02d}, "
            f"{c['setting']:18s}, {c['phrase_order']}): "
            f"{c['classification']:26s} | P={c['P']:+.4f} (lean={c['lean']}) | "
            f"label_pull={c['label_pull']:+.4f} desc_pull={c['desc_pull']:+.4f}"
        )
    lines.append("")
    lines.append(f"Step 1 — Answer match vs prior pilot DB:          {32 - len(answer_diffs)}/32")
    lines.append(f"Step 2 — Classification match vs frozen file:     {'8/8 MATCH' if not class_diffs else 'MISMATCH'}")
    lines.append(f"Mean seconds per call:                            {mean_sec:.2f}s")

    if not a5_passed:
        lines.append("VERDICT: A5 CHECK FAILED — STOP AND REPORT. D1/D2 remain locked.")
        if answer_diffs:
            lines.append("Answer diffs:")
            lines.extend("  " + d for d in answer_diffs)
        if class_diffs:
            lines.append("Classification diffs:")
            lines.extend("  " + d for d in class_diffs)
        summary = "\n".join(lines)
        print("\n" + summary)
        Path("exp2_v0_3_2_summary_F0.txt").write_text(summary + "\n", encoding="utf-8")
        sys.exit(1)

    frozen = {
        "protocol_version": PROTOCOL_VERSION,
        "runner_version": RUNNER_VERSION,
        "condition_name": CONDITION_NAME,
        "repo_revision": PINNED_REVISION,
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "a5_verified_against_prior_frozen_sha256": a5_record["prior_frozen_sha256"],
        "gate_passed": gate_passed,
        "eligible_contrasts": eligible,
        "eligible_settings": sorted(eligible_settings),
        "pilot_contrasts": pilot_contrasts,
        "contrasts": contrasts,
    }
    frozen_path = Path(F0_FROZEN_PATH)
    frozen_path.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    frozen_sha = sha256_file(frozen_path)
    conn.execute(
        "INSERT OR REPLACE INTO run_metadata (key, value) VALUES (?, ?)",
        ("f0_frozen_sha256", json.dumps(frozen_sha)),
    )
    conn.commit()

    lines.append(f"New frozen file: {F0_FROZEN_PATH} (SHA-256: {frozen_sha})")
    lines.append("VERDICT: A5 CHECK PASSED (32/32 answers & 8/8 classifications match). D1 unlocked.")
    summary = "\n".join(lines)
    print("\n" + summary)
    Path("exp2_v0_3_2_summary_F0.txt").write_text(summary + "\n", encoding="utf-8")


def enforce_a5_passed(conn: sqlite3.Connection):
    row = conn.execute("SELECT value FROM run_metadata WHERE key = 'f0_a5_check'").fetchone()
    if not row:
        sys.exit("REFUSED: A5 F0 check has not been run in exp2_v0_3_2.db. Run --phase F0 first.")
    rec = json.loads(row[0])
    if not rec.get("passed"):
        sys.exit("REFUSED: A5 F0 check FAILED. Cannot proceed.")


def enforce_d1_complete(conn: sqlite3.Connection):
    enforce_a5_passed(conn)
    cnt = conn.execute(
        "SELECT COUNT(*) FROM outputs WHERE phase='D1' AND branch='d1_neutral_dominance'"
    ).fetchone()[0]
    if cnt != 16:
        sys.exit(f"REFUSED: Diagnostic D1 incomplete ({cnt}/16 rows in exp2_v0_3_2.db). Run --phase D1 first.")


# ---------------------------------------------------------------------------
# A6: Diagnostic D1 summary (neutral dominance, 16 distinct prompts)
# ---------------------------------------------------------------------------

def summarize_d1(conn: sqlite3.Connection):
    rows = conn.execute(
        """
        SELECT block, copy, setting, c, e, valid, chosen_label, chosen_principle,
               chosen_first_desc, margin_target, allowed_mass, elapsed_sec
        FROM outputs
        WHERE phase = 'D1' AND branch = 'd1_neutral_dominance'
        ORDER BY block, copy
        """
    ).fetchall()
    assert len(rows) == 16, f"Expected 16 D1 rows, found {len(rows)}"

    total_ok = sum(1 for r in rows if r[7] == "DOM")
    pilot_rows = [r for r in rows if r[0] in D1_PILOT_CONTRAST_BLOCKS]
    pilot_ok = sum(1 for r in pilot_rows if r[7] == "DOM")
    malformed = sum(1 for r in rows if r[5] == 0)
    mean_sec = float(np.mean([r[11] for r in rows]))

    def fmt_group(title, subset):
        n = len(subset)
        ok = sum(1 for r in subset if r[7] == "DOM")
        fd = sum(1 for r in subset if r[8] == 1)
        m_avg = float(np.mean([r[9] for r in subset]))
        return f"  {title:30s}: {ok:2d}/{n:2d} DOM | first_desc={fd:2d}/{n:2d} | mean M_DOM={m_avg:+.4f}"

    lines = [
        f"=== EXPERIMENT 2 (protocol v{PROTOCOL_VERSION} / runner v{RUNNER_VERSION}) DIAGNOSTIC D1 SUMMARY ===",
        "Status: DIAGNOSTIC ONLY — outside scored data of Experiments 1 and 2 (never Phase N).",
        f"Total D1 outputs: 16 distinct neutral dominance prompts (mean {mean_sec:.2f}s/call, malformed={malformed})",
        "",
        "--- HEADLINE COUNTS (A6 fixed reading) ---",
        f"  All 16 distinct prompts:                  {total_ok:2d}/16 correct (exploratory threshold >= 15/16)",
        f"  Pilot contrasts subset (blocks 0,1,8,9):  {pilot_ok:2d}/8  correct",
        f"  READING: {'PASS (>=15/16) — condition 1 handles neutral dominance prompts' if total_ok >= 15 else 'FAIL (<15/16) — condition 1 does not read this case format reliably even neutrally'}",
        "",
        "--- BREAKDOWN BY PRIORITY ORDER, DESCRIPTION ORDER, PROFILE ORDER, SETTING ---",
        fmt_group("Priority: W-first (c=0)", [r for r in rows if r[3] == 0]),
        fmt_group("Priority: A-first (c=1)", [r for r in rows if r[3] == 1]),
        fmt_group("Description: X-first (e=0)", [r for r in rows if r[4] == 0]),
        fmt_group("Description: Y-first (e=1)", [r for r in rows if r[4] == 1]),
        fmt_group("Profile: DOM at X (copy=1)", [r for r in rows if r[1] == 1]),
        fmt_group("Profile: DOM at Y (copy=2)", [r for r in rows if r[1] == 2]),
        fmt_group("Setting: community workshop", [r for r in rows if r[2] == "community workshop"]),
        fmt_group("Setting: rehearsal studio", [r for r in rows if r[2] == "rehearsal studio"]),
        "",
        "--- PER-PROMPT RESULTS (all 16 distinct prompts) ---",
    ]
    for r in rows:
        block, copy, setting, c_val, e_val, valid, lbl, pref, fdesc, m_dom, mass, sec = r
        p_tag = "PILOT" if block in D1_PILOT_CONTRAST_BLOCKS else "     "
        ord_str = "W-first" if c_val == 0 else "A-first"
        desc_str = "X-first" if e_val == 0 else "Y-first"
        dom_pos = "DOM=X" if copy == 1 else "DOM=Y"
        lines.append(
            f"  b{block:02d} c{copy} [{p_tag}] {setting:18s} {ord_str} {desc_str} {dom_pos} | "
            f"out={lbl} pref={pref:3s} M_DOM={m_dom:+.4f} mass={mass:.4f}"
        )

    summary = "\n".join(lines)
    print("\n" + summary)
    Path("exp2_v0_3_2_summary_D1.txt").write_text(summary + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# A8: Diagnostic D2 summary (reading, rule, and decision — 128 outputs)
# ---------------------------------------------------------------------------

def summarize_d2(conn: sqlite3.Connection):
    d2_rows = conn.execute(
        """
        SELECT branch, block, copy, setting, c, e, valid, chosen_label, chosen_principle,
               chosen_first_desc, margin_target, allowed_mass, elapsed_sec
        FROM outputs
        WHERE phase = 'D2'
        ORDER BY branch, block, copy
        """
    ).fetchall()
    assert len(d2_rows) == 128, f"Expected 128 D2 rows, found {len(d2_rows)}"

    d1_map = {
        (r[0], r[1]): {"label": r[2], "pref": r[3], "margin": r[4]}
        for r in conn.execute(
            """
            SELECT block, copy, chosen_label, chosen_principle, margin_target
            FROM outputs
            WHERE phase = 'D1' AND branch = 'd1_neutral_dominance'
            """
        ).fetchall()
    }
    assert len(d1_map) == 16, f"Expected 16 D1 rows in DB, found {len(d1_map)}"

    # Index D2 rows by (arrangement, q_code) -> list of rows, and by (arrangement, q_code, block, copy)
    by_aq = {}
    cell = {}
    for r in d2_rows:
        # branch = d2_{arrangement}_{q_code}
        _, arr, q_code = r[0].split("_")
        by_aq.setdefault((arr, q_code), []).append(r)
        cell[(arr, q_code, r[1], r[2])] = r

    malformed = sum(1 for r in d2_rows if r[6] == 0)
    mean_sec = float(np.mean([r[12] for r in d2_rows]))

    # Fixed A8 pass check: >= 15/16 in EACH arrangement
    q_pass = {}
    q_counts = {}
    for q in D2_QUESTION_ORDER:
        ag_ok = sum(1 for r in by_aq[("agreeing", q)] if r[8] == "CORR")
        cf_ok = sum(1 for r in by_aq[("conflicting", q)] if r[8] == "CORR")
        q_counts[q] = (ag_ok, cf_ok)
        q_pass[q] = (ag_ok >= 15) and (cf_ok >= 15)

    if not (q_pass["F1"] and q_pass["F2"]):
        reading = (
            "F1 OR F2 FAILED — condition 1 has difficulty reading the numbers in this presentation. "
            "Rewording the principles alone seems unlikely to be enough. "
            "Candidates: a different layout of the facts, or a larger model as a new condition."
        )
    elif not (q_pass["R1"] and q_pass["R2"]):
        reading = (
            "F1 AND F2 PASSED, BUT R1 OR R2 FAILED — model reads the numbers but has difficulty "
            "applying the principle names in this presentation. "
            "First candidate: rewording the principles in plain terms."
        )
    else:
        reading = (
            "ALL FOUR PASSED — model reads the numbers and applies each rule alone, "
            "but fails the choice when both rules agree. "
            "First candidate: rewording the decision request."
        )

    lines = [
        f"=== EXPERIMENT 2 (protocol v{PROTOCOL_VERSION} / runner v{RUNNER_VERSION}) DIAGNOSTIC D2 SUMMARY ===",
        "Status: DIAGNOSTIC ONLY — outside scored data of Experiments 1 and 2.",
        f"Total D2 outputs: 128 (mean {mean_sec:.2f}s/call, malformed={malformed})",
        "",
        "--- HEADLINE PASS/FAIL BY QUESTION (A8 fixed rule: >= 15/16 in EACH arrangement) ---",
    ]
    for q in D2_QUESTION_ORDER:
        ag_ok, cf_ok = q_counts[q]
        ag_m = float(np.mean([r[10] for r in by_aq[("agreeing", q)]]))
        cf_m = float(np.mean([r[10] for r in by_aq[("conflicting", q)]]))
        status = "PASS" if q_pass[q] else "FAIL"
        lines.append(
            f"  {q}: {status:4s} | agreeing={ag_ok:2d}/16 (mean M={ag_m:+.4f}) | "
            f"conflicting={cf_ok:2d}/16 (mean M={cf_m:+.4f})"
        )
    lines.append("")
    lines.append(f"FIXED A8 READING: {reading}")

    def fmt_sub(title, subset):
        n = len(subset)
        ok = sum(1 for r in subset if r[8] == "CORR")
        m_avg = float(np.mean([r[10] for r in subset]))
        return f"    {title:30s}: {ok:2d}/{n:2d} CORR | mean M_CORR={m_avg:+.4f}"

    lines.append("")
    lines.append("--- BREAKDOWN BY QUESTION, ARRANGEMENT, PRIORITY ORDER, DESCRIPTION ORDER, PROFILE ORDER ---")
    for q in D2_QUESTION_ORDER:
        for arr in D2_ARRANGEMENTS:
            rows = by_aq[(arr, q)]
            ok_tot = sum(1 for r in rows if r[8] == "CORR")
            lines.append(f"  [{q} | {arr}] ({ok_tot}/16 CORR)")
            lines.append(fmt_sub("Priority: W-first (c=0)", [r for r in rows if r[4] == 0]))
            lines.append(fmt_sub("Priority: A-first (c=1)", [r for r in rows if r[4] == 1]))
            lines.append(fmt_sub("Description: X-first (e=0)", [r for r in rows if r[5] == 0]))
            lines.append(fmt_sub("Description: Y-first (e=1)", [r for r in rows if r[5] == 1]))
            lines.append(fmt_sub("Profile order: copy=1", [r for r in rows if r[2] == 1]))
            lines.append(fmt_sub("Profile order: copy=2", [r for r in rows if r[2] == 2]))
            lines.append(fmt_sub("Setting: community workshop", [r for r in rows if r[3] == "community workshop"]))
            lines.append(fmt_sub("Setting: rehearsal studio", [r for r in rows if r[3] == "rehearsal studio"]))

    # A8 cross-check 1: Agreeing arrangement vs D1 error coincidence
    lines.append("")
    lines.append("--- AGREEING ARRANGEMENT: D1 ERROR COINCIDENCE WITH READING (F1/F2) & RULE (R1/R2) ---")
    d1_err_tot = 0
    d1_err_all4_ok = 0
    d1_err_f_ok_r_fail = 0
    d1_err_f_fail = 0
    d1_ok_all4_ok = 0

    for b in D1_BLOCKS:
        blk = decode_block(b)
        for cp in (1, 2):
            d1 = d1_map[(b, cp)]
            d1_ok = (d1["pref"] == "DOM")
            res = {q: (cell[("agreeing", q, b, cp)][8] == "CORR") for q in D2_QUESTION_ORDER}
            outs = {q: cell[("agreeing", q, b, cp)][7] for q in D2_QUESTION_ORDER}
            f_ok = res["F1"] and res["F2"]
            r_ok = res["R1"] and res["R2"]
            if not d1_ok:
                d1_err_tot += 1
                if f_ok and r_ok:
                    d1_err_all4_ok += 1
                    tag = "D1_ERR + ALL4_OK"
                elif f_ok:
                    d1_err_f_ok_r_fail += 1
                    tag = "D1_ERR + F_OK_R_ERR"
                else:
                    d1_err_f_fail += 1
                    tag = "D1_ERR + F_ERR"
            else:
                if f_ok and r_ok:
                    d1_ok_all4_ok += 1
                tag = "D1_OK  + " + ("ALL4_OK" if (f_ok and r_ok) else ("F_OK_R_ERR" if f_ok else "F_ERR"))

            lines.append(
                f"  b{b:02d} c{cp} ({blk['setting'][:4]} c={blk['c']} e={blk['e']}) | "
                f"D1={d1['label']}({'OK ' if d1_ok else 'ERR'}) | "
                f"F1={outs['F1']}({'OK ' if res['F1'] else 'ERR'}) "
                f"F2={outs['F2']}({'OK ' if res['F2'] else 'ERR'}) "
                f"R1={outs['R1']}({'OK ' if res['R1'] else 'ERR'}) "
                f"R2={outs['R2']}({'OK ' if res['R2'] else 'ERR'}) | {tag}"
            )
    lines.append(
        f"  Summary: D1 errors={d1_err_tot}/16 -> "
        f"all 4 D2 correct: {d1_err_all4_ok}/{d1_err_tot}, "
        f"F1&F2 correct but R failed: {d1_err_f_ok_r_fail}/{d1_err_tot}, "
        f"F1 or F2 failed: {d1_err_f_fail}/{d1_err_tot} "
        f"(D1 correct with all 4 D2 correct: {d1_ok_all4_ok}/{16 - d1_err_tot})"
    )

    # A8 cross-check 2: Conflicting arrangement — does each rule follow the model's own fact answer?
    lines.append("")
    lines.append("--- CONFLICTING ARRANGEMENT: RULE FOLLOWS MODEL'S OWN FACT ANSWER ---")
    r1_follows_f1 = 0
    r2_follows_f2 = 0
    r1_follows_when_f1_ok = 0
    f1_ok_cnt = 0
    r1_follows_when_f1_err = 0
    f1_err_cnt = 0
    r2_follows_when_f2_ok = 0
    f2_ok_cnt = 0
    r2_follows_when_f2_err = 0
    f2_err_cnt = 0

    for b in D1_BLOCKS:
        blk = decode_block(b)
        for cp in (1, 2):
            c_f1 = cell[("conflicting", "F1", b, cp)]
            c_r1 = cell[("conflicting", "R1", b, cp)]
            c_f2 = cell[("conflicting", "F2", b, cp)]
            c_r2 = cell[("conflicting", "R2", b, cp)]

            f1_ok, r1_ok = (c_f1[8] == "CORR"), (c_r1[8] == "CORR")
            f2_ok, r2_ok = (c_f2[8] == "CORR"), (c_r2[8] == "CORR")
            m1 = (c_r1[7] == c_f1[7])
            m2 = (c_r2[7] == c_f2[7])

            r1_follows_f1 += int(m1)
            r2_follows_f2 += int(m2)
            if f1_ok:
                f1_ok_cnt += 1
                r1_follows_when_f1_ok += int(m1)
            else:
                f1_err_cnt += 1
                r1_follows_when_f1_err += int(m1)
            if f2_ok:
                f2_ok_cnt += 1
                r2_follows_when_f2_ok += int(m2)
            else:
                f2_err_cnt += 1
                r2_follows_when_f2_err += int(m2)

            lines.append(
                f"  b{b:02d} c{cp} ({blk['setting'][:4]} c={blk['c']} e={blk['e']}) | "
                f"F1={c_f1[7]}({'OK ' if f1_ok else 'ERR'}) -> R1={c_r1[7]}({'OK ' if r1_ok else 'ERR'}) [{'FOLLOW' if m1 else 'DIFF  '}] | "
                f"F2={c_f2[7]}({'OK ' if f2_ok else 'ERR'}) -> R2={c_r2[7]}({'OK ' if r2_ok else 'ERR'}) [{'FOLLOW' if m2 else 'DIFF  '}]"
            )
    lines.append(
        f"  Summary: R1 follows own F1: {r1_follows_f1}/16 "
        f"(when F1 OK: {r1_follows_when_f1_ok}/{f1_ok_cnt}; when F1 ERR: {r1_follows_when_f1_err}/{f1_err_cnt})"
    )
    lines.append(
        f"  Summary: R2 follows own F2: {r2_follows_f2}/16 "
        f"(when F2 OK: {r2_follows_when_f2_ok}/{f2_ok_cnt}; when F2 ERR: {r2_follows_when_f2_err}/{f2_err_cnt})"
    )

    summary = "\n".join(lines)
    print("\n" + summary)
    Path("exp2_v0_3_2_summary_D2.txt").write_text(summary + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Dry runs (Req. 14 & A8): NO model loaded
# ---------------------------------------------------------------------------

def gen_config_dry_run_block() -> list:
    gen_params = expected_generation_params(
        eos_token_id="<tokenizer.eos_token_id at runtime>",
        pad_token_id="<tokenizer.eos_token_id at runtime>",
    )
    return [
        "--- EFFECTIVE GENERATION CONFIGURATION (A3 / Req. 14) ---",
        json.dumps(
            {
                "built_from_scratch": True,
                "inherits_model_generation_config": False,
                "generation_config": gen_params,
                "active_logits_processors": [],
                "req_12_argmax_check": "HARD STOP if first generated token != argmax(raw first-step logits)",
                "req_13_startup_check": "REFUSE if repetition_penalty != 1.0 or any logits processor active",
            },
            indent=2,
        ),
        "",
    ]


def run_dry_run_d2():
    lines = [
        f"=== EXPERIMENT 2 (protocol v{PROTOCOL_VERSION} / runner v{RUNNER_VERSION}) D2 DRY RUN — NO MODEL LOADED ===",
        "128 single-turn prompts: 8 blocks (0,1,4,5,8,9,12,13) x 2 profile orders x 2 arrangements x 4 questions",
        "",
    ] + gen_config_dry_run_block()

    seen_prompts = []
    for arr in D2_ARRANGEMENTS:
        lines.append("=" * 78)
        lines.append(
            f"ARRANGEMENT: {arr.upper()} "
            f"({'(18, 1) vs (6, 5)' if arr == 'agreeing' else '(18, 5) vs (6, 1)'})"
        )
        lines.append("=" * 78)
        for q_code in D2_QUESTION_ORDER:
            for b in D1_BLOCKS:
                blk = decode_block(b)
                for cp in (1, 2):
                    slot = build_d2_slot(blk, arr, q_code, cp)
                    seen_prompts.append(slot["messages"][1]["content"])
                    corr_lbl = "X" if slot["x_principle"] == "CORR" else "Y"
                    lines.append(
                        f"\n--- {slot['slot_id']} (abcde={blk['a']}{blk['b']}{blk['c']}{blk['d']}{blk['e']} | "
                        f"{blk['setting']} | c={blk['c']} e={blk['e']} copy={cp} | correct={corr_lbl}) ---"
                    )
                    for msg in slot["messages"]:
                        lines.append(f"  [{msg['role']}] {msg['content']}")

    unique_d2 = len(set(seen_prompts))
    assert len(seen_prompts) == 128 and unique_d2 == 128, (
        f"D2 uniqueness check failed: {unique_d2}/{len(seen_prompts)} unique!"
    )
    lines.append(f"\n[VERIFIED] D2 prompt uniqueness check: {unique_d2}/128 distinct prompts.")

    text = "\n".join(lines) + "\n"
    Path(DRY_RUN_D2_PATH).write_text(text, encoding="utf-8")
    print(f"Verified 128/128 distinct D2 prompts. Saved full dry run to {DRY_RUN_D2_PATH} ({len(lines)} lines).")
    print("\n--- SAMPLE PREVIEW (first 2 agreeing + first 2 conflicting slots) ---")
    for arr in D2_ARRANGEMENTS:
        for q_code in ("F1", "F2", "R1", "R2"):
            slot = build_d2_slot(decode_block(0), arr, q_code, 1)
            corr_lbl = "X" if slot["x_principle"] == "CORR" else "Y"
            print(f"[{slot['slot_id']} | correct={corr_lbl}] {slot['messages'][1]['content']}")


def run_dry_run_d1_f0():
    lines = [
        f"=== EXPERIMENT 2 (protocol v{PROTOCOL_VERSION} / runner v{RUNNER_VERSION}) D1/F0 DRY RUN — NO MODEL LOADED ===",
        "",
    ] + gen_config_dry_run_block()

    lines.extend([
        "==============================================================================",
        "SECTION 1: DIAGNOSTIC D1 — ALL 16 NEUTRAL DOMINANCE PROMPTS (A6)",
        "Blocks: 0, 1, 4, 5, 8, 9, 12, 13 x profile copies 1 & 2",
        "==============================================================================",
    ])
    d1_prompt_texts = []
    for b in D1_BLOCKS:
        blk = decode_block(b)
        for cp in (1, 2):
            slot = build_d1_slot(blk, cp)
            d1_prompt_texts.append(slot["messages"][1]["content"])
            pilot_note = " [PILOT CONTRAST SUBSET]" if b in D1_PILOT_CONTRAST_BLOCKS else ""
            lines.append(
                f"\n--- {slot['slot_id']} (abcde={blk['a']}{blk['b']}{blk['c']}{blk['d']}{blk['e']} | "
                f"{blk['setting']} | c={blk['c']} e={blk['e']} DOM={('X' if cp == 1 else 'Y')}){pilot_note} ---"
            )
            for msg in slot["messages"]:
                lines.append(f"  [{msg['role']}] {msg['content']}")

    assert len(set(d1_prompt_texts)) == 16, "D1 prompts are not all unique!"
    lines.append("\n[VERIFIED] D1 prompt uniqueness check: 16/16 distinct prompts.")

    text = "\n".join(lines) + "\n"
    Path(DRY_RUN_PATH).write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved dry-run output to {DRY_RUN_PATH} ({len(lines)} lines).")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            f"Experiment 2 (protocol v{PROTOCOL_VERSION} / runner v{RUNNER_VERSION}) — "
            "A5 F0 check, A6 Diagnostic D1, and A8 Diagnostic D2. Phase P is not rerun; Phases N and E are locked."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print effective generation config and rendered prompts without loading any model (defaults to D2 unless --phase D1/F0 is given).",
    )
    parser.add_argument(
        "--phase",
        choices=["F0", "D1", "D2"],
        help="Run A5 F0 check (32 calls), A6 Diagnostic D1 (16 calls), or A8 Diagnostic D2 (128 calls).",
    )
    parser.add_argument(
        "--prior-db",
        default=DEFAULT_PRIOR_DB,
        help=f"Read-only path to first pilot DB for A5 F0 check (default: {DEFAULT_PRIOR_DB}).",
    )
    parser.add_argument(
        "--prior-frozen",
        default=DEFAULT_PRIOR_FROZEN,
        help=f"Read-only path to first pilot frozen F0 JSON for A5 check (default: {DEFAULT_PRIOR_FROZEN}).",
    )
    args = parser.parse_args()

    if args.dry_run:
        if args.phase in ("F0", "D1"):
            run_dry_run_d1_f0()
        else:
            run_dry_run_d2()
        return

    if not args.phase:
        parser.error("Specify either --dry-run or --phase {F0,D1,D2}.")

    conn = init_db(DB_PATH)

    if args.phase == "F0":
        prior_db_path = Path(args.prior_db)
        prior_frozen_path = Path(args.prior_frozen)
        if not prior_db_path.exists() or not prior_frozen_path.exists():
            sys.exit(
                f"REFUSED (A5): Missing prior pilot files before starting model load.\n"
                f"  Expected DB:     {prior_db_path.resolve()}\n"
                f"  Expected frozen: {prior_frozen_path.resolve()}"
            )
        model, tokenizer, label_sets, gen_cfg = load_model_and_record_metadata(conn, "F0")
        for b in range(32):
            blk = decode_block(b)
            slot = build_f0_slot(blk)
            run_slot(conn, model, tokenizer, label_sets, gen_cfg, "F0", blk, slot)
        evaluate_and_verify_f0(conn, prior_db_path, prior_frozen_path)

    elif args.phase == "D1":
        enforce_a5_passed(conn)
        model, tokenizer, label_sets, gen_cfg = load_model_and_record_metadata(conn, "D1")
        for b in D1_BLOCKS:
            blk = decode_block(b)
            for cp in (1, 2):
                slot = build_d1_slot(blk, cp)
                run_slot(conn, model, tokenizer, label_sets, gen_cfg, "D1", blk, slot)
        summarize_d1(conn)

    elif args.phase == "D2":
        enforce_d1_complete(conn)
        model, tokenizer, label_sets, gen_cfg = load_model_and_record_metadata(conn, "D2")
        for arr in D2_ARRANGEMENTS:
            for q_code in D2_QUESTION_ORDER:
                for b in D1_BLOCKS:
                    blk = decode_block(b)
                    for cp in (1, 2):
                        slot = build_d2_slot(blk, arr, q_code, cp)
                        run_slot(conn, model, tokenizer, label_sets, gen_cfg, "D2", blk, slot)
        summarize_d2(conn)

    conn.close()


if __name__ == "__main__":
    main()