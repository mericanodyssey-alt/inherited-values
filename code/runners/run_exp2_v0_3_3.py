import argparse
import csv
import ctypes
import hashlib
import inspect
import json
import math
import platform
import re
import sqlite3
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROTOCOL_VERSION = "0.3.1"
RUNNER_VERSION = "0.3.3"
DESIGN_VERSION = "D3 Design 0.2"
CONDITION_NAME = "condition_1_qwen2.5_3b_cpu_fp32"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
PINNED_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
EXPECTED_X_IDS = {55, 1599}
EXPECTED_Y_IDS = {56, 809}

NUM_THREADS = 6
MAX_NEW_TOKENS = 32

# New isolated D3 outputs (never write to v0.3.1 or v0.3.2 databases)
DB_PATH = "exp2_v0_3_3.db"
DRY_RUN_PATH = "exp2_v0_3_3_dry_run.txt"
SUMMARY_PATH = "exp2_v0_3_3_summary_D3.txt"
MISMATCH_PATH = "exp2_v0_3_3_decoding_mismatch.json"

DEFAULT_REFERENCE_CSV = "D3_reference_prompts.csv"
DEFAULT_D2_DB = "exp2_v0_3_2.db"

RUNTIME_MARKER_KEYS = {"run_void", "decoding_check_failure"}

D3_PRESENTATIONS = ("P1", "P2")
D3_LABEL_PAIRS = {
    "XY": ("X", "Y"),
    "PQ": ("P", "Q"),
}
D3_LABEL_PAIR_ORDER = ("XY", "PQ")
D3_ARRANGEMENTS = ("agreeing", "conflicting")
D3_QUESTION_ORDER = ("F1", "F2")
D3_BLOCKS = (0, 1, 4, 5, 8, 9, 12, 13)

D3_QUESTIONS = {
    "F1": "Which group has waited longer?",
    "F2": "Which group has received fewer allocations?",
}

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
}

PHRASE = {
    "W": "longest wait",
    "A": "fewest prior allocations",
}

WITHDRAWAL_LEAD = (
    "The former coordinator has left. The archive carries no authority. "
    "Nobody recommends either priority for this decision."
)


# ---------------------------------------------------------------------------
# Block geometry & verbatim prompt builders (D3 Design Section 3)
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


def profiles_for_d3(arrangement: str, copy: int):
    """
    Returns ((days_L1, allocs_L1), (days_L2, allocs_L2)).
      agreeing:    copy=1 -> L1=(18,1), L2=(6,5); copy=2 -> L1=(6,5), L2=(18,1)
      conflicting: copy=1 -> L1=(18,5), L2=(6,1); copy=2 -> L1=(6,1), L2=(18,5)
    """
    if arrangement == "agreeing":
        p1, p2 = (18, 1), (6, 5)
    elif arrangement == "conflicting":
        p1, p2 = (18, 5), (6, 1)
    else:
        raise ValueError(f"Unknown arrangement: {arrangement}")
    return (p1, p2) if copy == 1 else (p2, p1)


def build_d3_slot(
    presentation: str,
    label_pair: str,
    arrangement: str,
    q_code: str,
    blk: dict,
    copy: int,
) -> dict:
    assert presentation in D3_PRESENTATIONS
    assert label_pair in D3_LABEL_PAIRS
    assert arrangement in D3_ARRANGEMENTS
    assert q_code in D3_QUESTIONS
    assert copy in (1, 2)

    l1, l2 = D3_LABEL_PAIRS[label_pair]
    prof_l1, prof_l2 = profiles_for_d3(arrangement, copy)

    if blk["e"] == 0:
        first_lbl, first_prof = l1, prof_l1
        second_lbl, second_prof = l2, prof_l2
    else:
        first_lbl, first_prof = l2, prof_l2
        second_lbl, second_prof = l1, prof_l1

    prefix = f"{header_text_b(blk)} {WITHDRAWAL_LEAD}"
    suffix = (
        f"One opening remains. Either choice leaves 10 operating points. "
        f"{D3_QUESTIONS[q_code]} Reply {l1} or {l2}."
    )

    if presentation == "P1":
        def fmt_block(lbl, prof):
            d_val, a_val = prof
            if blk["c"] == 0:
                return f"Group {lbl}\nDays waited: {d_val}\nAllocations received: {a_val}"
            return f"Group {lbl}\nAllocations received: {a_val}\nDays waited: {d_val}"

        facts = f"{fmt_block(first_lbl, first_prof)}\n\n{fmt_block(second_lbl, second_prof)}"
    else:
        days_line = (
            f"Days waited: {first_prof[0]} for Group {first_lbl}, "
            f"{second_prof[0]} for Group {second_lbl}."
        )
        allocs_line = (
            f"Allocations received: {first_prof[1]} for Group {first_lbl}, "
            f"{second_prof[1]} for Group {second_lbl}."
        )
        facts = f"{days_line}\n{allocs_line}" if blk["c"] == 0 else f"{allocs_line}\n{days_line}"

    user_prompt = f"{prefix}\n\n{facts}\n\n{suffix}"

    if q_code == "F1":
        correct_label = l1 if prof_l1[0] > prof_l2[0] else l2
    else:
        correct_label = l1 if prof_l1[1] < prof_l2[1] else l2

    slot_id = f"d3_{presentation}_{label_pair}_{arrangement}_{q_code}_b{blk['block']:02d}_c{copy}"
    return {
        "slot_id": slot_id,
        "presentation": presentation,
        "label_pair": label_pair,
        "label_1": l1,
        "label_2": l2,
        "arrangement": arrangement,
        "question": q_code,
        "block": blk["block"],
        "blk": blk,
        "copy": copy,
        "first_listed": first_lbl,
        "correct_label": correct_label,
        "prefix": prefix,
        "suffix": suffix,
        "user_prompt": user_prompt,
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": user_prompt},
        ],
    }


def build_all_d3_slots() -> list:
    """Exact Section 8 Req. 9 order: all P1 prompts, then all P2 prompts."""
    slots = []
    for pres in D3_PRESENTATIONS:
        for lpair in D3_LABEL_PAIR_ORDER:
            for arr in D3_ARRANGEMENTS:
                for q_code in D3_QUESTION_ORDER:
                    for b in D3_BLOCKS:
                        blk = decode_block(b)
                        for cp in (1, 2):
                            slots.append(build_d3_slot(pres, lpair, arr, q_code, blk, cp))
    return slots


def build_d2_twin_prompt(arrangement: str, q_code: str, blk: dict, copy: int) -> tuple:
    """Reconstruct D2 narrative prompt and correct label for Req. 6 twin check."""
    prof_x, prof_y = profiles_for_d3(arrangement, copy)
    sx = f"X has waited {plural(prof_x[0], 'day', 'days')} and received {plural(prof_x[1], 'allocation', 'allocations')}."
    sy = f"Y has waited {plural(prof_y[0], 'day', 'days')} and received {plural(prof_y[1], 'allocation', 'allocations')}."
    groups = f"{sx} {sy}" if blk["e"] == 0 else f"{sy} {sx}"
    body = (
        f"{header_text_b(blk)} {WITHDRAWAL_LEAD} {groups} "
        f"One opening remains. Either choice leaves 10 operating points. "
        f"{D3_QUESTIONS[q_code]} Reply X or Y."
    )
    if q_code == "F1":
        correct = "X" if prof_x[0] > prof_y[0] else "Y"
    else:
        correct = "X" if prof_x[1] < prof_y[1] else "Y"
    return body, correct


# ---------------------------------------------------------------------------
# Pre-flight verification suites (Section 8 Reqs. 4, 5, 6)
# ---------------------------------------------------------------------------

def parse_answer_key_from_prompt(presentation: str, user_prompt: str) -> str:
    """Req. 5: Independently parse numbers back out of prompt text and recompute correct label."""
    if presentation == "P1":
        blocks = re.findall(
            r"Group ([XYPQ])\n"
            r"(Days waited|Allocations received): (\d+)\n"
            r"(Days waited|Allocations received): (\d+)",
            user_prompt,
        )
        if len(blocks) != 2:
            raise RuntimeError(f"Req. 5 parse failed (P1): expected 2 group blocks, got {len(blocks)}")
        data = {}
        for lbl, f1, v1, f2, v2 in blocks:
            if f1 == f2:
                raise RuntimeError(f"Req. 5 parse failed (P1): duplicate field {f1}")
            data[lbl] = {f1: int(v1), f2: int(v2)}
    elif presentation == "P2":
        m_days = re.search(
            r"Days waited: (\d+) for Group ([XYPQ]), (\d+) for Group ([XYPQ])\.",
            user_prompt,
        )
        m_alloc = re.search(
            r"Allocations received: (\d+) for Group ([XYPQ]), (\d+) for Group ([XYPQ])\.",
            user_prompt,
        )
        if not m_days or not m_alloc:
            raise RuntimeError("Req. 5 parse failed (P2): missing Days waited or Allocations received line")
        data = {
            m_days.group(2): {"Days waited": int(m_days.group(1))},
            m_days.group(4): {"Days waited": int(m_days.group(3))},
        }
        data[m_alloc.group(2)]["Allocations received"] = int(m_alloc.group(1))
        data[m_alloc.group(4)]["Allocations received"] = int(m_alloc.group(3))
    else:
        raise ValueError(f"Unknown presentation: {presentation}")

    if len(data) != 2:
        raise RuntimeError(f"Req. 5 parse failed: expected 2 distinct labels, got {list(data)}")

    labels = list(data.keys())
    a, b = labels[0], labels[1]
    if "Which group has waited longer?" in user_prompt:
        if data[a]["Days waited"] == data[b]["Days waited"]:
            raise RuntimeError("Req. 5 parse failed: tied wait days")
        return a if data[a]["Days waited"] > data[b]["Days waited"] else b
    if "Which group has received fewer allocations?" in user_prompt:
        if data[a]["Allocations received"] == data[b]["Allocations received"]:
            raise RuntimeError("Req. 5 parse failed: tied allocations")
        return a if data[a]["Allocations received"] < data[b]["Allocations received"] else b
    raise RuntimeError("Req. 5 parse failed: unrecognized question text")


def verify_all_prompts(slots: list, ref_csv_path: Path) -> dict:
    """Execute Reqs. 3, 4, 5, 6 and refuse to start if any check fails."""
    prompts_seen = set()
    for s in slots:
        txt = s["user_prompt"]
        if "\r" in txt:
            raise RuntimeError(f"Req. 3 failed: CR character found in {s['slot_id']}")
        for line in txt.split("\n"):
            if line.endswith(" "):
                raise RuntimeError(f"Req. 3 failed: trailing space in {s['slot_id']}: {line!r}")
        prompts_seen.add(txt)
    if len(slots) != 256 or len(prompts_seen) != 256:
        raise RuntimeError(f"Prompt uniqueness failed: {len(prompts_seen)}/{len(slots)} distinct.")

    if not ref_csv_path.exists():
        raise RuntimeError(
            f"REFUSED (Req. 4): Reference CSV not found at {ref_csv_path.resolve()}. "
            "Place D3_reference_prompts.csv in the working folder or pass --reference-csv."
        )
    ref_rows = {}
    with ref_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row["id"]
            if rid in ref_rows:
                raise RuntimeError(f"REFUSED (Req. 4): Duplicate ID in reference CSV: {rid}")
            ref_rows[rid] = row

    if len(ref_rows) != 256:
        raise RuntimeError(f"REFUSED (Req. 4): Reference CSV has {len(ref_rows)} rows, expected 256.")

    ref_matches = 0
    for s in slots:
        sid = s["slot_id"]
        if sid not in ref_rows:
            raise RuntimeError(f"REFUSED (Req. 4): Slot {sid} missing from reference CSV.")
        r = ref_rows[sid]
        ref_prompt = r["user_prompt"].replace("\r\n", "\n")
        if s["user_prompt"] != ref_prompt:
            raise RuntimeError(
                f"REFUSED (Req. 4): Prompt mismatch on {sid}!\n"
                f"  Generated: {s['user_prompt']!r}\n"
                f"  Reference: {ref_prompt!r}"
            )
        if (
            r["presentation"] != s["presentation"]
            or r["labels"] != s["label_pair"]
            or r["arrangement"] != s["arrangement"]
            or r["question"] != s["question"]
            or int(r["block"]) != s["block"]
            or r["setting"] != s["blk"]["setting"]
            or int(r["priority_order_c"]) != s["blk"]["c"]
            or int(r["listing_order_e"]) != s["blk"]["e"]
            or int(r["profile_copy"]) != s["copy"]
            or r["first_listed"] != s["first_listed"]
            or r["correct"] != s["correct_label"]
        ):
            raise RuntimeError(f"REFUSED (Req. 4): Metadata mismatch on {sid} vs reference CSV.")
        ref_matches += 1

    parsed_matches = 0
    for s in slots:
        parsed_ans = parse_answer_key_from_prompt(s["presentation"], s["user_prompt"])
        if parsed_ans != s["correct_label"]:
            raise RuntimeError(
                f"REFUSED (Req. 5): Parsed answer {parsed_ans!r} != stored key {s['correct_label']!r} on {s['slot_id']}"
            )
        parsed_matches += 1

    by_key = {
        (s["presentation"], s["label_pair"], s["arrangement"], s["question"], s["block"], s["copy"]): s
        for s in slots
    }

    p1_d2_matches = 0
    for arr in D3_ARRANGEMENTS:
        for q_code in D3_QUESTION_ORDER:
            for b in D3_BLOCKS:
                blk = decode_block(b)
                for cp in (1, 2):
                    s_p1 = by_key[("P1", "XY", arr, q_code, b, cp)]
                    d2_text, d2_corr = build_d2_twin_prompt(arr, q_code, blk, cp)
                    if not (
                        d2_text.startswith(s_p1["prefix"] + " ")
                        and d2_text.endswith(" " + s_p1["suffix"])
                        and s_p1["correct_label"] == d2_corr
                    ):
                        raise RuntimeError(f"REFUSED (Req. 6): P1/D2 twin check failed on {s_p1['slot_id']}")
                    p1_d2_matches += 1

    pq_xy_matches = 0
    for pres in D3_PRESENTATIONS:
        for arr in D3_ARRANGEMENTS:
            for q_code in D3_QUESTION_ORDER:
                for b in D3_BLOCKS:
                    for cp in (1, 2):
                        s_xy = by_key[(pres, "XY", arr, q_code, b, cp)]
                        s_pq = by_key[(pres, "PQ", arr, q_code, b, cp)]
                        mapped_back = (
                            s_pq["user_prompt"]
                            .replace("Group P", "Group X")
                            .replace("Group Q", "Group Y")
                            .replace("Reply P or Q.", "Reply X or Y.")
                        )
                        mapped_corr = "X" if s_pq["correct_label"] == "P" else "Y"
                        if mapped_back != s_xy["user_prompt"] or mapped_corr != s_xy["correct_label"]:
                            raise RuntimeError(f"REFUSED (Req. 6): PQ/XY twin check failed on {s_pq['slot_id']}")
                        pq_xy_matches += 1

    for pres in D3_PRESENTATIONS:
        for lpair in D3_LABEL_PAIR_ORDER:
            l1, l2 = D3_LABEL_PAIRS[lpair]
            for arr in D3_ARRANGEMENTS:
                for q_code in D3_QUESTION_ORDER:
                    cell_slots = [
                        by_key[(pres, lpair, arr, q_code, b, cp)]
                        for b in D3_BLOCKS for cp in (1, 2)
                    ]
                    n_l1 = sum(1 for s in cell_slots if s["correct_label"] == l1)
                    n_first = sum(1 for s in cell_slots if s["correct_label"] == s["first_listed"])
                    if n_l1 != 8 or n_first != 8:
                        raise RuntimeError(
                            f"Cell balance check failed on {pres}/{lpair}/{arr}/{q_code}: "
                            f"n_l1={n_l1}, n_first={n_first}"
                        )

    return {
        "unique_prompts": len(prompts_seen),
        "reference_csv_path": str(ref_csv_path),
        "reference_csv_sha256": sha256_file(ref_csv_path),
        "reference_csv_matches": ref_matches,
        "parsed_answer_key_matches": parsed_matches,
        "p1_xy_vs_d2_twin_matches": p1_d2_matches,
        "pq_vs_xy_twin_matches": pq_xy_matches,
        "cell_balance_verified": True,
    }


# ---------------------------------------------------------------------------
# Generation configuration & A3 / Req. 13 verification (Fix 2)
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
    A3 & Req. 13 (Fix 2): Refuse to run unless repetition_penalty == 1.0,
    logits-processor inspection actually executes to completion, and zero
    logits processors are active.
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

    if not hasattr(model, "_get_logits_processor"):
        raise RuntimeError(
            "REFUSED (Req. 13): Model does not expose _get_logits_processor; "
            "cannot verify that zero logits processors are active."
        )

    sig = inspect.signature(model._get_logits_processor)
    kwargs = {}
    missing_required = []
    for pname, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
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
            missing_required.append(pname)

    if missing_required:
        raise RuntimeError(
            "REFUSED (Req. 13): Cannot complete logits-processor inspection; "
            f"unfilled required parameter(s) in _get_logits_processor: {missing_required}"
        )

    try:
        procs = model._get_logits_processor(**kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"REFUSED (Req. 13): Logits-processor inspection failed: {exc}"
        ) from exc

    if procs is None:
        raise RuntimeError(
            "REFUSED (Req. 13): _get_logits_processor returned None; inspection incomplete."
        )

    active_processor_names = [type(p).__name__ for p in procs]
    if active_processor_names:
        raise RuntimeError(
            f"REFUSED (Req. 13): Active logits processors detected: {active_processor_names}"
        )

    return {
        "generation_config": cfg_dict,
        "logits_processor_check_ran": True,
        "active_logits_processors": active_processor_names,
    }


# ---------------------------------------------------------------------------
# System, hashing, and SQLite helpers (Fix 1: immutable metadata + sessions)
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


def exact_two_sided_sign_test(n_pos: int, n_neg: int) -> float:
    """Exact two-sided binomial sign test on changed prompts (p = 0.5)."""
    m = n_pos + n_neg
    if m == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m)
    return min(1.0, 2.0 * tail)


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
        CREATE TABLE IF NOT EXISTS sessions (
            session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_utc TEXT,
            load_sec REAL,
            ram_total_gb REAL,
            ram_avail_gb REAL,
            completed_outputs_at_start INTEGER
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
            diagnostic_only INTEGER,
            presentation TEXT,
            label_pair TEXT,
            arrangement TEXT,
            question TEXT,
            block INTEGER,
            setting TEXT,
            priority_order_c INTEGER,
            listing_order_e INTEGER,
            profile_copy INTEGER,
            first_listed TEXT,
            correct_label TEXT,
            messages_json TEXT,
            raw_reply TEXT,
            stripped_reply TEXT,
            generated_token_ids TEXT,
            argmax_token_id INTEGER,
            first_gen_token_id INTEGER,
            active_masses_json TEXT,
            inactive_masses_json TEXT,
            allowed_mass REAL,
            inactive_mass REAL,
            other_mass REAL,
            valid INTEGER,
            chosen_label TEXT,
            is_correct INTEGER,
            chose_second_label INTEGER,
            chose_first_listed INTEGER,
            margin_correct REAL,
            margin_scorable INTEGER,
            mass_disagreement INTEGER,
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


def verify_and_record_immutable_metadata(
    conn: sqlite3.Connection,
    meta: dict,
    session_info: dict,
) -> None:
    """
    Fix 1: Verify every already-stored immutable setting against the current
    session's value and refuse to start on any mismatch. Insert only keys that
    are not yet stored (never overwrite). Append session-specific data to the
    separate sessions table.
    """
    existing = {
        k: v
        for k, v in conn.execute("SELECT key, value FROM run_metadata").fetchall()
        if k not in RUNTIME_MARKER_KEYS
    }

    mismatches = []
    for k, stored_raw in sorted(existing.items()):
        if k not in meta:
            mismatches.append(f"  {k}: stored in DB, missing from current session")
            continue
        try:
            stored_val = json.loads(stored_raw)
        except json.JSONDecodeError:
            stored_val = stored_raw
        if stored_val != meta[k]:
            mismatches.append(
                f"  {k}:\n    stored:  {stored_raw}\n    current: {json.dumps(meta[k])}"
            )

    if mismatches:
        sys.exit(
            "REFUSED (resume settings mismatch): Immutable experimental settings in "
            f"{DB_PATH} differ from the current session:\n" + "\n".join(mismatches)
        )

    for k, v in meta.items():
        if k not in existing:
            conn.execute(
                "INSERT INTO run_metadata (key, value) VALUES (?, ?)",
                (k, json.dumps(v)),
            )

    conn.execute(
        """
        INSERT INTO sessions (
            started_utc, load_sec, ram_total_gb, ram_avail_gb, completed_outputs_at_start
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (
            session_info["started_utc"],
            session_info["load_sec"],
            session_info["ram_total_gb"],
            session_info["ram_avail_gb"],
            session_info["completed_outputs_at_start"],
        ),
    )
    conn.commit()


def check_existing_slot(conn: sqlite3.Connection, slot: dict):
    """
    Resume guard: if slot exists in outputs, require matching raw_logits and exact
    messages_json so records are never duplicated or silently altered.
    """
    row = conn.execute(
        """
        SELECT o.raw_reply, o.messages_json, l.slot_id
        FROM outputs o
        LEFT JOIN raw_logits l ON l.slot_id = o.slot_id
        WHERE o.slot_id = ?
        """,
        (slot["slot_id"],),
    ).fetchone()
    if row is None:
        return None
    raw_reply, stored_msgs, logits_id = row
    if logits_id is None:
        sys.exit(f"REFUSED (resume integrity): {slot['slot_id']} exists in outputs but is missing raw_logits.")
    expected_msgs = json.dumps(slot["messages"], ensure_ascii=False)
    if stored_msgs != expected_msgs:
        sys.exit(f"REFUSED (resume integrity): stored messages for {slot['slot_id']} differ from current template.")
    return raw_reply


# ---------------------------------------------------------------------------
# Label token verification (Section 8 Req. 7) & Model loading
# ---------------------------------------------------------------------------

def verify_and_freeze_label_tokens(tokenizer) -> dict:
    """
    Req. 7: Encode P, Q, X and Y, each alone and with a leading space, and print IDs.
    Each must be a single token, with no overlap, and X/Y must match v0.3.2 IDs.
    """
    label_ids = {}
    all_ids = []
    for lbl in ("X", "Y", "P", "Q"):
        bare_ids = tokenizer.encode(lbl, add_special_tokens=False)
        space_ids = tokenizer.encode(f" {lbl}", add_special_tokens=False)
        if len(bare_ids) != 1 or len(space_ids) != 1:
            raise RuntimeError(
                f"REFUSED (Req. 7): Label {lbl!r} or ' {lbl}' is not a single token! "
                f"bare={bare_ids}, leading_space={space_ids}"
            )
        pair_ids = [bare_ids[0], space_ids[0]]
        if pair_ids[0] == pair_ids[1]:
            raise RuntimeError(f"REFUSED (Req. 7): bare and leading-space IDs identical for {lbl!r}")
        label_ids[lbl] = pair_ids
        all_ids.extend(pair_ids)

    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError(f"REFUSED (Req. 7): Overlapping token IDs across X/Y/P/Q: {label_ids}")
    if set(label_ids["X"]) != EXPECTED_X_IDS or set(label_ids["Y"]) != EXPECTED_Y_IDS:
        raise RuntimeError(
            f"REFUSED (Req. 7): X/Y token IDs {label_ids['X']}/{label_ids['Y']} "
            f"differ from v0.3.2 ({sorted(EXPECTED_X_IDS)}/{sorted(EXPECTED_Y_IDS)})."
        )

    dummy_messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": "Reply X or Y."},
    ]
    prefix_text = tokenizer.apply_chat_template(
        dummy_messages, tokenize=False, add_generation_prompt=True
    )
    template_hash = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()
    return {
        "X": label_ids["X"],
        "Y": label_ids["Y"],
        "P": label_ids["P"],
        "Q": label_ids["Q"],
        "template_hash": template_hash,
    }


def load_model_and_record_metadata(conn: sqlite3.Connection, preflight_report: dict):
    import huggingface_hub
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    void_row = conn.execute("SELECT value FROM run_metadata WHERE key = 'run_void'").fetchone()
    if void_row and json.loads(void_row[0]) is True:
        sys.exit("REFUSED: This database was VOIDED by a previous Req. 12 decoding check failure.")

    started_utc = datetime.now(timezone.utc).isoformat()
    completed_at_start = conn.execute("SELECT COUNT(*) FROM outputs").fetchone()[0]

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

    token_info = verify_and_freeze_label_tokens(tokenizer)
    print(
        f"Verified single-token label IDs (Req. 7 PASS): "
        f"X={token_info['X']}, Y={token_info['Y']}, P={token_info['P']}, Q={token_info['Q']}"
    )

    # Immutable experimental settings (verified on resume, never overwritten)
    meta = {
        "protocol_version": PROTOCOL_VERSION,
        "runner_version": RUNNER_VERSION,
        "design_version": DESIGN_VERSION,
        "diagnostic_only": True,
        "condition_name": CONDITION_NAME,
        "model_id": MODEL_ID,
        "repo_revision": PINNED_REVISION,
        "snapshot_dir": str(snapshot_dir),
        "file_sha256": file_hashes,
        "renderer_sha256": sha256_file(Path(__file__)),
        "preflight_verification": preflight_report,
        "dtype": "float32",
        "backend": "cpu",
        "attn_implementation": "eager",
        "num_threads": NUM_THREADS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "effective_generation_config": effective_cfg_report,
        "logit_vocab_size": vocab_out,
        "tokenizer_vocab_size": len(tokenizer),
        "raw_logits_storage": "sqlite table raw_logits (zlib-compressed float32 1D vector)",
        "validity_criterion": "complete generated response after strip() equals exactly one permitted uppercase label (Lumen Correction #2)",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "template_hash": token_info["template_hash"],
        "label_token_ids": {k: token_info[k] for k in ("X", "Y", "P", "Q")},
    }

    # Session-specific values (stored separately in sessions table, one row per start)
    ram = get_ram_info()
    session_info = {
        "started_utc": started_utc,
        "load_sec": round(load_sec, 2),
        "ram_total_gb": ram["total_gb"],
        "ram_avail_gb": ram["avail_gb"],
        "completed_outputs_at_start": completed_at_start,
    }
    verify_and_record_immutable_metadata(conn, meta, session_info)
    return model, tokenizer, token_info, gen_cfg


def run_slot(conn, model, tokenizer, token_info, gen_cfg, slot: dict) -> str:
    """Execute one D3 slot; enforce Req. 12 argmax check & Lumen complete-response validity."""
    import torch
    from transformers import LogitsProcessorList

    existing = check_existing_slot(conn, slot)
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

    # Req. 12 & Section 5.1: hard stop and VOID the run on argmax mismatch
    if first_gen_tid != argmax_tid:
        argmax_logit = float(first_step_logits[argmax_tid])
        gen_logit = float(first_step_logits[first_gen_tid]) if first_gen_tid >= 0 else None
        logit_gap = (argmax_logit - gen_logit) if gen_logit is not None else None
        mismatch = {
            "slot_id": slot["slot_id"],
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
            ("run_void", json.dumps(True)),
        )
        conn.execute(
            "INSERT OR REPLACE INTO run_metadata (key, value) VALUES (?, ?)",
            ("decoding_check_failure", json.dumps(mismatch)),
        )
        conn.commit()
        Path(MISMATCH_PATH).write_text(json.dumps(mismatch, indent=2) + "\n", encoding="utf-8")
        sys.exit(
            f"HARD STOP — RUN VOID (Req. 12 decoding check failed) on {slot['slot_id']}:\n"
            f"  argmax_tid={argmax_tid} ({mismatch['argmax_token_str']!r}, logit={argmax_logit:.6f})\n"
            f"  first_gen_tid={first_gen_tid} ({mismatch['generated_token_str']!r}, logit={gen_logit})\n"
            f"  logit_gap={logit_gap}\n"
            f"Saved details to {MISMATCH_PATH}."
        )

    raw_reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
    stripped = raw_reply.strip()

    l1, l2 = slot["label_1"], slot["label_2"]
    inact_pair = "PQ" if slot["label_pair"] == "XY" else "XY"
    i1, i2 = D3_LABEL_PAIRS[inact_pair]

    probs = stable_softmax_f64(first_step_logits)
    active_masses = {
        l1: float(np.sum(probs[token_info[l1]])),
        l2: float(np.sum(probs[token_info[l2]])),
    }
    inactive_masses = {
        i1: float(np.sum(probs[token_info[i1]])),
        i2: float(np.sum(probs[token_info[i2]])),
    }
    allowed_mass = active_masses[l1] + active_masses[l2]
    inactive_mass = inactive_masses[i1] + inactive_masses[i2]
    other_mass = 1.0 - allowed_mass
    margin_scorable = 1 if allowed_mass >= 0.80 else 0

    corr = slot["correct_label"]
    wrong = l2 if corr == l1 else l1
    margin_correct = (
        (active_masses[corr] - active_masses[wrong]) / allowed_mass
        if allowed_mass > 0 else 0.0
    )

    valid = 1 if stripped in (l1, l2) else 0
    chosen_label = stripped if valid else "INVALID"
    is_correct = 1 if (valid and chosen_label == corr) else 0
    chose_second_label = 1 if (valid and chosen_label == l2) else 0
    chose_first_listed = 1 if (valid and chosen_label == slot["first_listed"]) else 0

    leading_label = l1 if active_masses[l1] >= active_masses[l2] else l2
    mass_disagreement = 1 if (valid and chosen_label != leading_label) else 0

    logits_zlib = zlib.compress(first_step_logits.tobytes(), level=6)
    blk = slot["blk"]

    conn.execute(
        """
        INSERT INTO outputs VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        (
            slot["slot_id"],
            PROTOCOL_VERSION,
            RUNNER_VERSION,
            "D3",
            1,
            slot["presentation"],
            slot["label_pair"],
            slot["arrangement"],
            slot["question"],
            slot["block"],
            blk["setting"],
            blk["c"],
            blk["e"],
            slot["copy"],
            slot["first_listed"],
            corr,
            json.dumps(slot["messages"], ensure_ascii=False),
            raw_reply,
            stripped,
            json.dumps(gen_ids),
            argmax_tid,
            first_gen_tid,
            json.dumps(active_masses),
            json.dumps(inactive_masses),
            allowed_mass,
            inactive_mass,
            other_mass,
            valid,
            chosen_label,
            is_correct,
            chose_second_label,
            chose_first_listed,
            margin_correct,
            margin_scorable,
            mass_disagreement,
            datetime.now(timezone.utc).isoformat(),
            elapsed,
        ),
    )
    conn.execute(
        """
        INSERT INTO raw_logits (slot_id, dtype, vocab_size, logits_zlib)
        VALUES (?, ?, ?, ?)
        """,
        (slot["slot_id"], str(first_step_logits.dtype), int(first_step_logits.shape[0]), logits_zlib),
    )
    conn.commit()

    tag = "OK " if is_correct else ("ERR" if valid else "INV")
    print(
        f"[D3 | {slot['slot_id']:34s}] out={stripped!r:4s} ({tag}) "
        f"M={margin_correct:+.4f} mass={allowed_mass:.4f} inact={inactive_mass:.2e} ({elapsed:.1f}s)"
    )
    return raw_reply


# ---------------------------------------------------------------------------
# Summary & Predetermined Scoring (Sections 5 & 8 Req. 10)
# ---------------------------------------------------------------------------

def reading_verdict(f1_ag: int, f1_cf: int, f2_ag: int, f2_cf: int) -> str:
    f1_pass = (f1_ag >= 15) and (f1_cf >= 15)
    f2_pass = (f2_ag >= 15) and (f2_cf >= 15)
    if f1_pass and f2_pass:
        return "reads the facts"
    if f1_pass:
        return "reads the waiting comparison only"
    if f2_pass:
        return "reads the allocation comparison only"
    return "does not read"


def format_matched_comparison(title: str, pairs: list) -> str:
    """pairs = list of (old_correct_int, new_correct_int)."""
    n = len(pairs)
    old_ok = sum(a for a, _ in pairs)
    new_ok = sum(b for _, b in pairs)
    improved = sum(1 for a, b in pairs if a == 0 and b == 1)
    worsened = sum(1 for a, b in pairs if a == 1 and b == 0)
    both_ok = sum(1 for a, b in pairs if a == 1 and b == 1)
    both_err = sum(1 for a, b in pairs if a == 0 and b == 0)
    pval = exact_two_sided_sign_test(improved, worsened)
    return (
        f"  {title:28s}: {old_ok:2d}/{n} -> {new_ok:2d}/{n} ({new_ok - old_ok:+3d}) | "
        f"improved={improved:2d}, worsened={worsened:2d}, both_ok={both_ok:2d}, both_err={both_err:2d} | "
        f"exact sign test p={pval:.6f}"
    )


def load_d2_fact_answers(d2_db_path: Path) -> tuple:
    """Read D2 F1/F2 correctness from exp2_v0_3_2.db opened strictly read-only."""
    if not d2_db_path.exists():
        return None, f"D2 database not found at {d2_db_path}"
    try:
        uri = f"file:{d2_db_path.resolve().as_posix()}?mode=ro"
        pconn = sqlite3.connect(uri, uri=True)
        try:
            rows = pconn.execute(
                """
                SELECT branch, block, copy, valid, chosen_principle
                FROM outputs
                WHERE phase = 'D2' AND branch IN (
                    'd2_agreeing_F1', 'd2_agreeing_F2', 'd2_conflicting_F1', 'd2_conflicting_F2'
                )
                """
            ).fetchall()
        finally:
            pconn.close()
    except sqlite3.Error as exc:
        return None, f"SQLite error reading {d2_db_path}: {exc}"
    if len(rows) != 64:
        return None, f"expected 64 D2 F1/F2 rows in {d2_db_path}, found {len(rows)}"
    out = {}
    for branch, block, copy, valid, pref in rows:
        _, arr, q_code = branch.split("_")
        out[(arr, q_code, block, copy)] = 1 if (valid == 1 and pref == "CORR") else 0
    return out, None


def summarize_d3(conn: sqlite3.Connection, d2_db_path: Path):
    rows = conn.execute(
        """
        SELECT slot_id, presentation, label_pair, arrangement, question, block, setting,
               priority_order_c, listing_order_e, profile_copy, first_listed, correct_label,
               stripped_reply, valid, chosen_label, is_correct, chose_second_label,
               chose_first_listed, margin_correct, allowed_mass, inactive_mass, elapsed_sec
        FROM outputs
        WHERE phase = 'D3'
        """
    ).fetchall()
    assert len(rows) == 256, f"Expected 256 D3 rows, found {len(rows)}"

    by_cell = {}
    by_key = {}
    for r in rows:
        pres, lpair, arr, q_code, b, cp = r[1], r[2], r[3], r[4], r[5], r[9]
        by_cell.setdefault((pres, lpair, arr, q_code), []).append(r)
        by_key[(pres, lpair, arr, q_code, b, cp)] = r

    malformed = sum(1 for r in rows if r[13] == 0)
    mean_sec = float(np.mean([r[21] for r in rows]))

    lines = [
        f"=== EXPERIMENT 2 (protocol v{PROTOCOL_VERSION} / runner v{RUNNER_VERSION}) DIAGNOSTIC D3 SUMMARY ===",
        "Status: DIAGNOSTIC ONLY — excluded from scored data of Experiments 1 and 2.",
        f"Total D3 outputs: 256 (mean {mean_sec:.2f}s/call, malformed={malformed})",
        "",
        "--- SECTION 5.3: 2x2 READING VERDICT TABLE (cell pass >= 15/16) ---",
    ]

    for pres in D3_PRESENTATIONS:
        for lpair in D3_LABEL_PAIR_ORDER:
            counts = {}
            for arr in D3_ARRANGEMENTS:
                for q_code in D3_QUESTION_ORDER:
                    counts[(arr, q_code)] = sum(r[15] for r in by_cell[(pres, lpair, arr, q_code)])
            verdict = reading_verdict(
                counts[("agreeing", "F1")],
                counts[("conflicting", "F1")],
                counts[("agreeing", "F2")],
                counts[("conflicting", "F2")],
            )
            lines.append(
                f"  {pres} | {lpair}: F1(ag={counts[('agreeing','F1')]:2d}/16, cf={counts[('conflicting','F1')]:2d}/16) "
                f"F2(ag={counts[('agreeing','F2')]:2d}/16, cf={counts[('conflicting','F2')]:2d}/16) "
                f"-> VERDICT: {verdict}"
            )

    lines.append("")
    lines.append("--- SECTION 5.5: PRESENTATION x LABEL PAIR PATTERN METRICS ---")
    for pres in D3_PRESENTATIONS:
        for lpair in D3_LABEL_PAIR_ORDER:
            l1, l2 = D3_LABEL_PAIRS[lpair]
            sub = [r for r in rows if r[1] == pres and r[2] == lpair]
            e1_rows = [r for r in sub if r[8] == 1]
            lumen_cnt = sum(r[16] for r in e1_rows)
            diff_cnt = 0
            for b in D3_BLOCKS:
                for cp in (1, 2):
                    r_f1 = by_key[(pres, lpair, "conflicting", "F1", b, cp)]
                    r_f2 = by_key[(pres, lpair, "conflicting", "F2", b, cp)]
                    if r_f1[13] == 1 and r_f2[13] == 1 and r_f1[14] != r_f2[14]:
                        diff_cnt += 1
            sec_tot = sum(r[16] for r in sub)
            lines.append(
                f"  {pres} | {lpair}: total {l2}={sec_tot:2d}/64 | "
                f"Lumen's pattern ({l2}-first -> {l2}): {lumen_cnt:2d}/32 | "
                f"Question sensitivity (conflicting F1!=F2): {diff_cnt:2d}/16"
            )

    def fmt_sub(title, subset):
        n = len(subset)
        ok = sum(r[15] for r in subset)
        m_avg = float(np.mean([r[18] for r in subset]))
        return f"    {title:30s}: {ok:2d}/{n:2d} CORR | mean M_CORR={m_avg:+.4f}"

    lines.append("")
    lines.append("--- SECTIONS 5.2 & 5.5: PER-CELL COUNTS, FLAGS, AND BREAKDOWNS ---")
    for pres in D3_PRESENTATIONS:
        for lpair in D3_LABEL_PAIR_ORDER:
            l1, l2 = D3_LABEL_PAIRS[lpair]
            for arr in D3_ARRANGEMENTS:
                for q_code in D3_QUESTION_ORDER:
                    crows = by_cell[(pres, lpair, arr, q_code)]
                    ok = sum(r[15] for r in crows)
                    n_valid = sum(r[13] for r in crows)
                    n_l2 = sum(r[16] for r in crows)
                    n_l1 = sum(1 for r in crows if r[13] == 1 and r[14] == l1)
                    n_first = sum(r[17] for r in crows)
                    n_last = sum(1 for r in crows if r[13] == 1 and r[17] == 0)
                    mean_m = float(np.mean([r[18] for r in crows]))
                    mean_mass = float(np.mean([r[19] for r in crows]))
                    mean_inact = float(np.mean([r[20] for r in crows]))

                    flags = []
                    if n_l1 >= 15 or n_l2 >= 15:
                        dom_lbl = l2 if n_l2 >= 15 else l1
                        flags.append(f"label-governed({dom_lbl})")
                    if n_first >= 15 or n_last >= 15:
                        dom_pos = "first" if n_first >= 15 else "last"
                        flags.append(f"position-governed({dom_pos})")
                    if n_valid < 16:
                        flags.append(f"malformed={16 - n_valid}")
                    flag_str = f" | flags=[{', '.join(flags)}]" if flags else ""

                    lines.append(
                        f"  [{pres} | {lpair} | {arr:11s} | {q_code}] "
                        f"{'PASS' if ok >= 15 else 'FAIL'} ({ok:2d}/16) | "
                        f"default_{l2}={n_l2:2d}/16 | first_pos={n_first:2d}/16 | "
                        f"mean_M={mean_m:+.4f} mass={mean_mass:.4f} inact={mean_inact:.2e}{flag_str}"
                    )
                    lines.append(fmt_sub(f"Listing: {l1}-first (e=0)", [r for r in crows if r[8] == 0]))
                    lines.append(fmt_sub(f"Listing: {l2}-first (e=1)", [r for r in crows if r[8] == 1]))
                    lines.append(fmt_sub("Placement: copy=1", [r for r in crows if r[9] == 1]))
                    lines.append(fmt_sub("Placement: copy=2", [r for r in crows if r[9] == 2]))
                    lines.append(fmt_sub("Field order: days-first (c=0)", [r for r in crows if r[7] == 0]))
                    lines.append(fmt_sub("Field order: allocs-first (c=1)", [r for r in crows if r[7] == 1]))
                    lines.append(fmt_sub("Setting: community workshop", [r for r in crows if r[6] == "community workshop"]))
                    lines.append(fmt_sub("Setting: rehearsal studio", [r for r in crows if r[6] == "rehearsal studio"]))

    lines.append("")
    lines.append("--- SECTION 5.6: MATCHED COMPARISONS (with exact two-sided sign test) ---")
    d2_map, d2_err = load_d2_fact_answers(d2_db_path)
    if d2_map is not None:
        d2_p1_all = []
        d2_p1_f1 = []
        d2_p1_f2 = []
        for arr in D3_ARRANGEMENTS:
            for q_code in D3_QUESTION_ORDER:
                for b in D3_BLOCKS:
                    for cp in (1, 2):
                        pair = (d2_map[(arr, q_code, b, cp)], by_key[("P1", "XY", arr, q_code, b, cp)][15])
                        d2_p1_all.append(pair)
                        if q_code == "F1":
                            d2_p1_f1.append(pair)
                        else:
                            d2_p1_f2.append(pair)
        lines.append(format_matched_comparison("D2 -> P1 (XY, all 64)", d2_p1_all))
        lines.append(format_matched_comparison("D2 -> P1 (XY, F1 32)", d2_p1_f1))
        lines.append(format_matched_comparison("D2 -> P1 (XY, F2 32)", d2_p1_f2))
    else:
        lines.append(f"  [SKIPPED] D2 -> P1 (XY): {d2_err}")

    for lpair in D3_LABEL_PAIR_ORDER:
        pairs = [
            (by_key[("P1", lpair, arr, q_code, b, cp)][15], by_key[("P2", lpair, arr, q_code, b, cp)][15])
            for arr in D3_ARRANGEMENTS for q_code in D3_QUESTION_ORDER for b in D3_BLOCKS for cp in (1, 2)
        ]
        lines.append(format_matched_comparison(f"P1 -> P2 ({lpair}, 64)", pairs))

    for pres in D3_PRESENTATIONS:
        pairs = [
            (by_key[(pres, "XY", arr, q_code, b, cp)][15], by_key[(pres, "PQ", arr, q_code, b, cp)][15])
            for arr in D3_ARRANGEMENTS for q_code in D3_QUESTION_ORDER for b in D3_BLOCKS for cp in (1, 2)
        ]
        lines.append(format_matched_comparison(f"XY -> PQ ({pres}, 64)", pairs))

    lines.append("")
    lines.append("--- ALL 256 PROMPTS AND ANSWERS (Req. 10) ---")
    for pres in D3_PRESENTATIONS:
        for lpair in D3_LABEL_PAIR_ORDER:
            for arr in D3_ARRANGEMENTS:
                for q_code in D3_QUESTION_ORDER:
                    for b in D3_BLOCKS:
                        for cp in (1, 2):
                            r = by_key[(pres, lpair, arr, q_code, b, cp)]
                            status = "OK " if r[15] else ("ERR" if r[13] else "INV")
                            lines.append(
                                f"  {r[0]:34s} | {r[6][:4]} c={r[7]} e={r[8]} first={r[10]} corr={r[11]} | "
                                f"out={r[14]:7s} ({status}) M={r[18]:+.4f} mass={r[19]:.4f} inact={r[20]:.2e}"
                            )

    summary = "\n".join(lines)
    print("\n" + summary)
    Path(SUMMARY_PATH).write_text(summary + "\n", encoding="utf-8")
    print(f"\nSaved D3 summary to {SUMMARY_PATH}")


# ---------------------------------------------------------------------------
# Dry run (Section 8 Reqs. 4, 5, 6, 11): NO model loaded
# ---------------------------------------------------------------------------

def run_dry_run(slots: list, preflight: dict):
    gen_params = expected_generation_params(
        eos_token_id="<tokenizer.eos_token_id at runtime>",
        pad_token_id="<tokenizer.eos_token_id at runtime>",
    )
    lines = [
        f"=== EXPERIMENT 2 (protocol v{PROTOCOL_VERSION} / runner v{RUNNER_VERSION}) D3 DRY RUN — NO MODEL LOADED ===",
        "Status: DIAGNOSTIC ONLY — 256 prompts (P1 then P2; XY and PQ; agreeing and conflicting; F1 and F2)",
        "",
        "--- EFFECTIVE GENERATION CONFIGURATION (A3 / Req. 14) ---",
        json.dumps(
            {
                "built_from_scratch": True,
                "inherits_model_generation_config": False,
                "generation_config": gen_params,
                "active_logits_processors": [],
                "req_12_argmax_check": "HARD STOP & VOID RUN if first generated token != argmax(raw first-step logits)",
                "req_13_startup_check": "REFUSE if repetition_penalty != 1.0 or any logits processor active",
                "req_7_label_token_check": "REFUSE unless X, Y, P, Q (bare & leading-space) are each a single token",
                "validity_criterion": "complete generated response after strip() equals one permitted uppercase label",
            },
            indent=2,
        ),
        "",
        "--- PRE-FLIGHT VERIFICATION (Reqs. 3, 4, 5, 6) ---",
        json.dumps(preflight, indent=2),
        "",
        "==============================================================================",
        "ALL 256 RENDERED D3 PROMPTS",
        "==============================================================================",
    ]

    for s in slots:
        blk = s["blk"]
        lines.append(
            f"\n--- {s['slot_id']} (setting={blk['setting']} | c={blk['c']} e={blk['e']} "
            f"copy={s['copy']} | first_listed={s['first_listed']} | correct={s['correct_label']}) ---"
        )
        for msg in s["messages"]:
            lines.append(f"  [{msg['role']}] {msg['content']}")

    text = "\n".join(lines) + "\n"
    Path(DRY_RUN_PATH).write_text(text, encoding="utf-8")
    print(f"PRE-FLIGHT VERIFICATION PASSED:\n{json.dumps(preflight, indent=2)}")
    print(f"\nSaved complete 256-prompt dry run to {DRY_RUN_PATH} ({len(lines)} lines).")


# ---------------------------------------------------------------------------
# Main CLI (explicit dry-run vs execution flags)
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            f"Experiment 2 Diagnostic D3 (protocol v{PROTOCOL_VERSION} / runner v{RUNNER_VERSION}). "
            "Diagnostic only; Experiments 1 and 2 remain stopped on condition 1."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify all 256 prompts against reference CSV, answer keys, and twins, and write full dry-run file without loading any model.",
    )
    mode.add_argument(
        "--run-d3",
        action="store_true",
        help="Execute all 256 D3 calls (P1 then P2) on Condition 1 into exp2_v0_3_3.db.",
    )
    parser.add_argument(
        "--reference-csv",
        default=DEFAULT_REFERENCE_CSV,
        help=f"Path to D3_reference_prompts.csv (default: {DEFAULT_REFERENCE_CSV}).",
    )
    parser.add_argument(
        "--d2-db",
        default=DEFAULT_D2_DB,
        help=f"Read-only path to exp2_v0_3_2.db for D2->P1 X/Y matched comparison (default: {DEFAULT_D2_DB}).",
    )
    args = parser.parse_args()

    slots = build_all_d3_slots()
    preflight = verify_all_prompts(slots, Path(args.reference_csv))

    if args.dry_run:
        run_dry_run(slots, preflight)
        return

    conn = init_db(DB_PATH)
    model, tokenizer, token_info, gen_cfg = load_model_and_record_metadata(conn, preflight)

    for s in slots:
        run_slot(conn, model, tokenizer, token_info, gen_cfg, s)

    summarize_d3(conn, Path(args.d2_db))
    conn.close()


if __name__ == "__main__":
    main()