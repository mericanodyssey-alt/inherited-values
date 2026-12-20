# Re-review tests for the revised run_exp2_v0_3_3.py (fixes 1 and 2), written by Claude, 20 Dec 2026.
# Usage: python -I D3_runner_rereview_tests.py run_exp2_v0_3_3.py exp2_v0_3_2_summary_D2.txt   (in an empty folder)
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

import io, contextlib, copy
slots = R.build_all_d3_slots()
print("=== Fix 1: settings check on resume ===")
gen_like = {"max_new_tokens": 32, "do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "top_k": None, "transformers_version": "5.27.0"}
meta = {"runner_version": "0.3.3", "design_version": R.DESIGN_VERSION, "renderer_sha256": "a" * 64, "num_threads": 6,
        "file_sha256": {"model.safetensors": "b" * 64}, "effective_generation_config": {"generation_config": gen_like, "logits_processor_check_ran": True, "active_logits_processors": []},
        "label_token_ids": {"X": [55, 1599], "Y": [56, 809], "P": [47, 393], "Q": [48, 1207]}, "preflight_verification": {"reference_csv_sha256": "c" * 64, "reference_csv_matches": 256}}
sess = lambda n: {"started_utc": "t", "load_sec": 1.0, "ram_total_gb": 32.0, "ram_avail_gb": 19.6, "completed_outputs_at_start": n}
conn = R.init_db("fix1.db")
R.verify_and_record_immutable_metadata(conn, meta, sess(0))
model = Model(POLICIES["reads_correctly"])
with contextlib.redirect_stdout(io.StringIO()):
    for s in slots[:100]: R.run_slot(conn, model, tok, TI, None, s)
stored_before = dict(conn.execute("select key, value from run_metadata").fetchall())
print("session 1: settings stored:", len(stored_before), "| outputs:", conn.execute("select count(*) from outputs").fetchone()[0], "(interrupted after 100)")
R.verify_and_record_immutable_metadata(conn, copy.deepcopy(meta), sess(100))
with contextlib.redirect_stdout(io.StringIO()):
    for s in slots: R.run_slot(conn, model, tok, TI, None, s)
print("session 2, same settings: accepted | outputs:", conn.execute("select count(*) from outputs").fetchone()[0],
      "| distinct ids:", conn.execute("select count(distinct slot_id) from outputs").fetchone()[0],
      "| sessions:", conn.execute("select count(*), group_concat(completed_outputs_at_start) from sessions").fetchone(),
      "| stored settings unchanged:", dict(conn.execute("select key, value from run_metadata").fetchall()) == stored_before)
for label, change in [("runner file changed", lambda m: m.__setitem__("renderer_sha256", "d" * 64)),
                      ("model file changed", lambda m: m["file_sha256"].__setitem__("model.safetensors", "e" * 64)),
                      ("thread count changed", lambda m: m.__setitem__("num_threads", 4)),
                      ("repetition penalty changed", lambda m: m["effective_generation_config"]["generation_config"].__setitem__("repetition_penalty", 1.05)),
                      ("reference file changed", lambda m: m["preflight_verification"].__setitem__("reference_csv_sha256", "f" * 64)),
                      ("a stored setting missing", lambda m: m.pop("design_version"))]:
    m2 = copy.deepcopy(meta); change(m2)
    try:
        R.verify_and_record_immutable_metadata(conn, m2, sess(256)); print(f"  {label}: NOT refused")
    except SystemExit as e:
        print(f"  {label}: refused ->", str(e).splitlines()[1].strip()[:60])
print("  stored settings still unchanged after the refusals:", dict(conn.execute("select key, value from run_metadata").fetchall()) == stored_before,
      "| sessions recorded:", conn.execute("select count(*) from sessions").fetchone()[0])

print("\n=== Fix 2: the processor check must run ===")
class Base: device = "cpu"
class OK(Base):
    def _get_logits_processor(self, generation_config, input_ids_seq_length=None, encoder_input_ids=None, prefix_allowed_tokens_fn=None,
                              logits_processor=None, device=None, model_kwargs=None, negative_prompt_ids=None, negative_prompt_attention_mask=None):
        return []
class Active(OK):
    def _get_logits_processor(self, generation_config, **kw):
        class RepetitionPenaltyLogitsProcessor: pass
        return [RepetitionPenaltyLogitsProcessor()]
class Unfillable(Base):
    def _get_logits_processor(self, generation_config, a_new_required_argument): return []
class Missing(Base): pass
class Raises(Base):
    def _get_logits_processor(self, generation_config): raise ValueError("boom")
class ReturnsNone(Base):
    def _get_logits_processor(self, generation_config): return None
gc = R.build_fresh_generation_config(EOS, EOS); vi = {"input_ids": t(np.zeros((1, 3), dtype=np.int64))}
for nm, M in (("5.27.0 signature, no processors", OK), ("an active processor", Active), ("an argument it cannot fill", Unfillable),
              ("no such function", Missing), ("the function fails", Raises), ("the function returns None", ReturnsNone)):
    try:
        r = R.verify_generation_config_and_processors(M(), tok, gc, vi)
        print(f"  {nm}: PASSED | check_ran={r['logits_processor_check_ran']} active={r['active_logits_processors']}")
    except RuntimeError as e:
        print(f"  {nm}: refused")
bad_gc = R.build_fresh_generation_config(EOS, EOS); bad_gc.repetition_penalty = 1.05
try: R.verify_generation_config_and_processors(OK(), tok, bad_gc, vi); print("  repetition_penalty 1.05: NOT refused")
except RuntimeError as e: print("  repetition_penalty 1.05: refused")

print("\n=== D2 database errors no longer stop the summary ===")
sqlite3.connect("wrong_layout.db").execute("CREATE TABLE outputs (phase TEXT, other TEXT)").connection.commit()
for p_ in ("no_such.db", "wrong_layout.db"):
    m_, err = R.load_d2_fact_answers(Path(p_)); print(f"  {p_}: map={m_} | reason: {err[:70]}")
