# Review harness for run_exp2_v0_3_3.py (D3), written by Claude, 20 Dec 2026.
# Runs the runner's own functions against a stand-in model and tokenizer (no torch, no model files),
# to exercise the paths a dry run never reaches: run_slot, the database, resuming, the hard stop, the summary.
# Usage: python -I D3_runner_review_harness.py run_exp2_v0_3_3.py exp2_v0_3_2_summary_D2.txt   (in an empty folder)

import sys, types, json, sqlite3, importlib.util, re, os
import numpy as np
from pathlib import Path
RUNNER, D2SUM = sys.argv[1], sys.argv[2]

class T(np.ndarray):
    def cpu(self): return self
    def numpy(self): return np.asarray(self)
def t(a): return np.asarray(a).view(T)

torch = types.ModuleType("torch")
class _NG:
    def __enter__(self): return self
    def __exit__(self, *a): return False
torch.no_grad = lambda: _NG(); torch.float32 = "float32"; torch.set_num_threads = lambda n: None
sys.modules["torch"] = torch
tr = types.ModuleType("transformers")
class LogitsProcessorList(list): pass
class GenerationConfig:
    def __init__(self, **kw): self.__dict__.update(kw)
    def to_dict(self): return dict(self.__dict__)
tr.LogitsProcessorList = LogitsProcessorList; tr.GenerationConfig = GenerationConfig
tr.AutoModelForCausalLM = None; tr.AutoTokenizer = None; tr.__version__ = "stub"
sys.modules["transformers"] = tr
hh = types.ModuleType("huggingface_hub"); hh.__version__ = "stub"
def _no_snapshot(*a, **k): raise RuntimeError("stub: no model here")
hh.snapshot_download = _no_snapshot
sys.modules["huggingface_hub"] = hh

spec = importlib.util.spec_from_file_location("runner", RUNNER)
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)

V, EOS = 2000, 1999
ID = {"X": 55, " X": 1599, "Y": 56, " Y": 809, "P": 47, " P": 393, "Q": 48, " Q": 1207, "x": 1000, ".": 1001}
DEC = {v: k for k, v in ID.items()}
class Tok:
    eos_token_id = EOS
    def __len__(self): return V
    def encode(self, s, add_special_tokens=False): return [ID[s]] if s in ID else [1500, 1501]
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "".join(f"<|{m['role']}|>{m['content']}" for m in msgs) + "<|assistant|>"
    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        self.last = text
        return {"input_ids": t(np.zeros((1, 12), dtype=np.int64))}
    def decode(self, ids, skip_special_tokens=True):
        return "".join(DEC.get(i, "") for i in ids if not (skip_special_tokens and i == EOS))
tok = Tok()

def user_of(text): return text.split("<|user|>")[1].split("<|assistant|>")[0]
def labels_of(u): m = re.search(r"Reply (\w) or (\w)\.$", u); return m.group(1), m.group(2)
def pres_of(u): return "P2" if " for Group " in u else "P1"
def correct_of(u): return R.parse_answer_key_from_prompt(pres_of(u), u)
def longer_wait_of(u):
    u2 = u.replace("Which group has received fewer allocations?", "Which group has waited longer?")
    return R.parse_answer_key_from_prompt(pres_of(u2), u2)
POLICIES = {
    "always_second_label": lambda u: [ID[labels_of(u)[1]]],
    "reads_correctly":     lambda u: [ID[correct_of(u)]],
    "longer_wait_always":  lambda u: [ID[longer_wait_of(u)]],
    "second_with_space":   lambda u: [ID[" " + labels_of(u)[1]]],
    "label_then_period":   lambda u: [ID[labels_of(u)[0]], ID["."]],
    "lower_case":          lambda u: [ID["x"]],
}
class Out: pass
class Model:
    device = "cpu"
    def __init__(self, policy, mismatch_after=None): self.policy, self.n, self.mm = policy, 0, mismatch_after
    def __call__(self, input_ids=None, use_cache=False, **kw):
        first = self.policy(user_of(tok.last))[0]
        lg = np.full(V, -10.0, np.float32); lg[first] = 5.0
        o = Out(); o.logits = t(lg[None, None, :]); return o
    def generate(self, input_ids=None, generation_config=None, logits_processor=None, **kw):
        toks = list(self.policy(user_of(tok.last))); self.n += 1
        if self.mm is not None and self.n > self.mm: toks[0] = 1500     # first token differs from argmax
        return t(np.concatenate([np.asarray(input_ids)[0], np.array(toks + [EOS])])[None, :])

TI = {"X": [55, 1599], "Y": [56, 809], "P": [47, 393], "Q": [48, 1207]}
slots = R.build_all_d3_slots()

# a stand-in D2 database with D2's real per-prompt correctness, in the schema the runner assumes
d2db = "fake_d2.db"; c2 = sqlite3.connect(d2db)
c2.execute("CREATE TABLE outputs (phase TEXT, branch TEXT, block INTEGER, copy INTEGER, valid INTEGER, chosen_principle TEXT)")
pa = re.compile(r"b(\d\d) c(\d) \(\w+ c=\d e=\d\) \| D1=\w\(.*?\) \| F1=\w\((ERR|OK )\) F2=\w\((ERR|OK )\)")
pc = re.compile(r"b(\d\d) c(\d) \(\w+ c=\d e=\d\) \| F1=\w\((ERR|OK )\) -> R1=\w\(.*?\) \[\w+ *\] \| F2=\w\((ERR|OK )\)")
for ln in open(D2SUM, encoding="utf-8"):
    for pat, arr in ((pa, "agreeing"), (pc, "conflicting")):
        m = pat.search(ln)
        if m:
            for q, g in (("F1", 3), ("F2", 4)):
                c2.execute("INSERT INTO outputs VALUES ('D2', ?, ?, ?, 1, ?)", (f"d2_{arr}_{q}", int(m.group(1)), int(m.group(2)), "CORR" if m.group(g) == "OK " else "ERR"))
c2.commit(); print("stand-in D2 rows:", c2.execute("select count(*) from outputs").fetchone()[0],
                   "| correct:", c2.execute("select count(*) from outputs where chosen_principle='CORR'").fetchone()[0]); c2.close()

import io, contextlib
def run_policy(name, mismatch_after=None):
    conn = R.init_db(f"{name}.db"); model = Model(POLICIES[name], mismatch_after)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for s in slots: R.run_slot(conn, model, tok, TI, None, s)
        R.SUMMARY_PATH = f"{name}_summary.txt"; R.summarize_d3(conn, Path(d2db))
    return conn, open(R.SUMMARY_PATH, encoding="utf-8").read()

for name in ["always_second_label", "reads_correctly", "longer_wait_always", "second_with_space", "label_then_period", "lower_case"]:
    conn, summ = run_policy(name)
    print(f"\n=== stand-in model: {name} ===")
    print("  " + [l for l in summ.splitlines() if l.startswith("Total D3 outputs")][0])
    for l in summ.splitlines():
        if "VERDICT" in l and ("P1 | XY" in l or "P2 | PQ" in l): print("  " + l.strip())
        if "Lumen's pattern" in l and "P1 | XY" in l: print("  " + l.strip())
        if l.strip().startswith("D2 -> P1 (XY, all 64)"): print("  " + l.strip())
    flags = [l for l in summ.splitlines() if l.startswith("  [P1 | XY | agreeing    | F1]")]
    print("  " + flags[0].strip()[:150])
    if name == "reads_correctly":
        print("  margin of correct label, first row:", round(conn.execute("select margin_correct from outputs limit 1").fetchone()[0], 4),
              "| rows:", conn.execute("select count(*) from outputs").fetchone()[0], "| logits rows:", conn.execute("select count(*) from raw_logits").fetchone()[0])
        # resume: everything stored, run again
        with contextlib.redirect_stdout(io.StringIO()):
            for s in slots: R.run_slot(conn, Model(POLICIES["always_second_label"]), tok, TI, None, s)
        print("  resume over a complete run -> rows:", conn.execute("select count(*) from outputs").fetchone()[0],
              "| answers changed:", conn.execute("select count(*) from outputs where is_correct=0").fetchone()[0])
        conn.execute("UPDATE outputs SET messages_json='[]' WHERE slot_id=?", (slots[3]["slot_id"],)); conn.commit()
        try: R.run_slot(conn, Model(POLICIES["reads_correctly"]), tok, TI, None, slots[3]); print("  tampered record: NOT refused")
        except SystemExit as e: print("  tampered record ->", str(e)[:90])
        conn.execute("DELETE FROM raw_logits WHERE slot_id=?", (slots[7]["slot_id"],)); conn.commit()
        try: R.run_slot(conn, Model(POLICIES["reads_correctly"]), tok, TI, None, slots[7]); print("  missing logits: NOT refused")
        except SystemExit as e: print("  missing logits ->", str(e)[:90])

# argmax mismatch: void, then refuse to start
conn = R.init_db("void.db"); mm_model = Model(POLICIES["reads_correctly"], mismatch_after=5)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        for s in slots: R.run_slot(conn, mm_model, tok, TI, None, s)
except SystemExit as e: print("\nargmax mismatch ->", str(e).splitlines()[0][:90])
print("  rows kept before the stop:", conn.execute("select count(*) from outputs").fetchone()[0],
      "| run_void:", conn.execute("select value from run_metadata where key='run_void'").fetchone()[0])
try: R.load_model_and_record_metadata(conn, {}); print("  restart on void db: NOT refused")
except SystemExit as e: print("  restart on void db ->", str(e)[:80])

# Req. 13 processor check: one model whose processor list it can inspect, one whose it cannot
class M1:
    device = "cpu"
    def _get_logits_processor(self, generation_config, input_ids_seq_length=None, logits_processor=None, device=None):
        class RepetitionPenaltyLogitsProcessor: pass
        return [RepetitionPenaltyLogitsProcessor()]
class M2(M1):
    def _get_logits_processor(self, generation_config, a_new_required_argument):
        class RepetitionPenaltyLogitsProcessor: pass
        return [RepetitionPenaltyLogitsProcessor()]
gc = R.build_fresh_generation_config(EOS, EOS); vi = {"input_ids": t(np.zeros((1, 3), dtype=np.int64))}
for nm, M in (("inspectable", M1), ("signature it cannot fill", M2)):
    try: r = R.verify_generation_config_and_processors(M(), tok, gc, vi); print(f"processor check, {nm}: PASSED, reported", r["active_logits_processors"])
    except RuntimeError as e: print(f"processor check, {nm}: REFUSED ({str(e)[:70]})")
