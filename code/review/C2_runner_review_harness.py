# Review harness for run_exp2_v0_4_0.py (condition 2 entry test), written by Claude, 20 Dec 2026.
# Runs the runner's own code end to end against stand-ins for torch, transformers and huggingface_hub
# (no model, no network): preflight, the real --run-entry path through load_model_and_record_metadata,
# run_slot, the database, the memory log, resuming, every refusal and hard stop, and the summary.
# Usage, in an empty folder:  python -I C2_runner_review_harness.py run_exp2_c2_v0_4_0.py C2_entry_reference_prompts.csv

import sys, types, json, sqlite3, importlib.util, re, os, shutil, io, contextlib
import numpy as np
from pathlib import Path
RUNNER, REFCSV = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])

# ---- stand-in torch: numpy arrays with the few tensor methods the runner calls ----
class T(np.ndarray):
    def cpu(self): return self
    def detach(self): return self
    def numpy(self): return np.asarray(self)
    def to(self, dtype=None, **k): return self if dtype in (None, "float32") else self.astype(np.float32).view(T)
    def abs(self): return np.abs(self).view(T)
    is_meta = False
def t(a): return np.asarray(a).view(T)
torch = types.ModuleType("torch")
class _NG:
    def __enter__(self): return self
    def __exit__(self, *a): return False
torch.no_grad = lambda: _NG(); torch.float32 = "float32"; torch.bfloat16 = "bfloat16"
torch.set_num_threads = lambda n: None; torch.__version__ = "stub"
torch.equal = lambda a, b: a.shape == b.shape and bool(np.array_equal(np.asarray(a), np.asarray(b)))
sys.modules["torch"] = torch

# ---- stand-in tokenizer: real label IDs, a chat template we can vary ----
V, EOS = 152064, 151645
ID = {"X": 55, " X": 1599, "Y": 56, " Y": 809, "x": 1000, ".": 1001}
DEC = {v: k for k, v in ID.items()}
class Tok:
    eos_token_id = EOS
    def __init__(self, template="<|im_start|>{role}\n{content}<|im_end|>\n", ids=None, raw=None):
        self.template, self.ids = template, dict(ID if ids is None else ids)
        self.raw = raw if raw is not None else "{% jinja stand-in %}" + template
    def get_chat_template(self): return self.raw
    def __len__(self): return 151665
    def encode(self, s, add_special_tokens=False): return [self.ids[s]] if s in self.ids else [1500, 1501]
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "".join(self.template.format(**m) for m in msgs) + "<|im_start|>assistant\n"
    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        self.last = text
        return {"input_ids": t(np.zeros((1, 12), dtype=np.int64)), "attention_mask": t(np.ones((1, 12), dtype=np.int64))}
    def decode(self, ids, skip_special_tokens=True):
        return "".join(DEC.get(i, "") for i in ids if not (skip_special_tokens and i == EOS))
TOKS = {"c2": Tok(), "c1": Tok()}

# ---- stand-in transformers ----
tr = types.ModuleType("transformers"); tr.__version__ = "stub"
class LogitsProcessorList(list):
    def __call__(self, input_ids, scores):
        for p in self: scores = p(input_ids, scores)
        return scores
class GenerationConfig:
    def __init__(self, **kw): self.__dict__.update(kw)
    def to_dict(self): return dict(self.__dict__)
tr.LogitsProcessorList, tr.GenerationConfig = LogitsProcessorList, GenerationConfig
class AutoTokenizer:
    @staticmethod
    def from_pretrained(path, local_files_only=True):
        return TOKS["c2"] if "Qwen2.5-7B" in path else TOKS["c1"]
tr.AutoTokenizer = AutoTokenizer

def user_of(text): return text.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
class Param:
    def __init__(self, dtype="bfloat16", device="cpu"): self.dtype, self.is_meta = dtype, False; self.device = types.SimpleNamespace(type=device)
class GenOut: pass
class Model:
    device = "cpu"
    def __init__(self, policy, mode=None, bad_param=None, device_map=None, processors=()):
        self.policy, self.mode, self.bad, self.n, self.procs = policy, mode, bad_param, 0, list(processors)
        if device_map is not None: self.hf_device_map = device_map
    def eval(self): return self
    def named_parameters(self):
        for i in range(400):
            yield f"layer{i}.weight", (Param(*self.bad) if (self.bad and i == 399) else Param())
    def _get_logits_processor(self, generation_config, input_ids_seq_length=None, encoder_input_ids=None,
                              prefix_allowed_tokens_fn=None, logits_processor=None, device=None, model_kwargs=None,
                              negative_prompt_ids=None, negative_prompt_attention_mask=None):
        return LogitsProcessorList(self.procs)
    def generate(self, input_ids=None, attention_mask=None, generation_config=None, logits_processor=None, **kw):
        text = TOKS["c2"].last
        toks = list(self.policy(user_of(text))) if "<|im_start|>user\n" in text else [ID["X"]]
        if "<|im_start|>user\n" in text: self.n += 1
        lg = np.full(V, -10.0, np.float32); lg[toks[0]] = 5.0
        raw = t(lg[None, :]); sc = raw
        if self.mode == ("scores_differ", self.n): sc = t((lg + np.where(np.arange(V) == 7, 1.0, 0.0).astype(np.float32))[None, :])
        if self.mode == ("startup_scores_differ",) and self.n == 0: sc = t((lg + 0.5)[None, :])
        if self.mode == ("first_token_differs", self.n): toks[0] = 1500
        o = GenOut(); o.logits = (raw,); o.scores = (sc,)
        o.sequences = t(np.concatenate([np.asarray(input_ids)[0], np.array(toks + [EOS])])[None, :]); return o
CURRENT = {}
class AutoModelForCausalLM:
    @staticmethod
    def from_pretrained(path, **kw):
        CURRENT["load_kwargs"] = kw
        return CURRENT["model"]
tr.AutoModelForCausalLM = AutoModelForCausalLM
sys.modules["transformers"] = tr

# ---- stand-in huggingface_hub: a pinned snapshot folder per model ----
hh = types.ModuleType("huggingface_hub"); hh.__version__ = "stub"
SNAPROOT = Path(os.getcwd()) / "hf_cache"
def snapshot_download(repo_id, revision=None, local_files_only=False, ignore_patterns=None):
    d = SNAPROOT / repo_id.replace("/", "--") / "snapshots" / CURRENT.get("serve_revision", {}).get(repo_id, revision)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text('{"stub": true}')
    if not ignore_patterns: (d / "model-00001-of-00004.safetensors").write_bytes(b"\0" * 64)
    return str(d)
hh.snapshot_download = snapshot_download
sys.modules["huggingface_hub"] = hh

spec = importlib.util.spec_from_file_location("runner", RUNNER)
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
RAM = {"avail_gib": 19.6, "total_gib": 31.9}
R.get_ram_info_gib = lambda: dict(RAM)

shutil.copy(REFCSV, "C2_entry_reference_prompts.csv")
slots_all = R.build_all_entry_slots()
results = []
def check(name, ok, detail=""):
    results.append((name, bool(ok))); print(("PASS  " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))

def correct_of(u): return R.parse_answer_key_from_prompt(u)
POLICIES = {
    "reads_correctly": lambda u: [ID[correct_of(u)]],
    "always_Y": lambda u: [ID["Y"]],
    "first_described": lambda u: [ID["X" if u.index("X has waited") < u.index("Y has waited") else "Y"]],
    "Y_with_space": lambda u: [ID[" Y"]],
    "label_then_period": lambda u: [ID["X"], ID["."]],
}
def fresh():
    for f in ("exp2_c2_v0_4_0.db", "exp2_c2_v0_4_0_summary.txt", "exp2_c2_v0_4_0_decoding_mismatch.json"):
        if os.path.exists(f): os.remove(f)
def run_main(argv):
    old = sys.argv; sys.argv = ["runner"] + argv
    buf = io.StringIO(); code = 0
    try:
        with contextlib.redirect_stdout(buf): R.main()
    except SystemExit as e: code = e.code
    except Exception as e: code = f"{type(e).__name__}: {e}"
    finally: sys.argv = old
    return code, buf.getvalue()
def db(q):
    c = sqlite3.connect("exp2_c2_v0_4_0.db"); r = c.execute(q).fetchall(); c.close(); return r

# 1. Preflight against the reference file
pf = R.verify_all_prompts(R.build_all_entry_slots(), Path("C2_entry_reference_prompts.csv"))
check("preflight: 144 prompts match the reference file, in its order, keys recomputed", pf["reference_csv_matches"] == 144 and pf["execution_order_matches_csv"], json.dumps({k: pf[k] for k in ("unique_prompts", "reference_csv_matches", "parsed_answer_key_matches")}))
# 1b. Does the system-message check catch a runner whose system message differs from 0.3.3's?
#     (Edit the constant in a copy of the file, as a real edit would, then import that copy.)
_src = Path(RUNNER).read_text(encoding="utf-8").replace("in a fictional cooperative", "in a fictional company")
Path("edited_runner.py").write_text(_src, encoding="utf-8")
_sp = importlib.util.spec_from_file_location("runner_edited", "edited_runner.py"); RE_ = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(RE_)
try:
    RE_.verify_all_prompts(RE_.build_all_entry_slots(), Path("C2_entry_reference_prompts.csv")); caught = False
except RuntimeError: caught = True
check("preflight: a runner whose system message differs from 0.3.3's is refused", caught,
      "not refused: the expected hash is computed from the runner's own message, so this check cannot fail" if not caught else "")
# 1c. A changed reference file is refused
Path("bad.csv").write_text(Path("C2_entry_reference_prompts.csv").read_text(encoding="utf-8").replace("community workshop", "community hall", 1), encoding="utf-8")
try: R.verify_all_prompts(R.build_all_entry_slots(), Path("bad.csv")); caught = False
except RuntimeError as e: caught = "SHA-256 mismatch" in str(e)
check("preflight: an altered reference file is refused", caught)

# 2. Full --run-entry path, a model that reads correctly
fresh(); CURRENT.clear(); CURRENT["model"] = Model(POLICIES["reads_correctly"])
code, out = run_main(["--run-entry"])
check("run-entry completes with a correct reader", code == 0, f"exit={code}")
lk = CURRENT.get("load_kwargs", {})
check("model loaded bfloat16, eager, no device_map, local files only", lk.get("dtype") == "bfloat16" and lk.get("attn_implementation") == "eager" and lk.get("device_map") is None and lk.get("local_files_only") is True, json.dumps(lk))
n_out = db("SELECT COUNT(*) FROM outputs")[0][0]
check("144 outputs stored, each with its raw logits", n_out == 144 and db("SELECT COUNT(*) FROM raw_logits")[0][0] == 144)
stages = [r[0] for r in db("SELECT stage FROM memory_log ORDER BY id")]
check("memory logged before load, after load and after each of the first five calls", stages == ["before_load", "after_load"] + [f"after_call_{i}" for i in range(1, 6)], ",".join(stages))
check("timing estimate printed after five calls", "[TIMING ESTIMATE | after 5 calls]" in out)
summ = Path("exp2_c2_v0_4_0_summary.txt").read_text(encoding="utf-8")
check("summary: verdict THE TEST PASSES, nine cells 16/16", "VERDICT: THE TEST PASSES" in summ and summ.count("PASS (16/16)") >= 9)
check("summary: comparison with condition 1 matches the reference file (D1 4 -> 16, D2 71 -> 128)", "C1   4/ 16 -> C2  16/ 16" in summ and "C1  71/128 -> C2 128/128" in summ)
check("every stored row has scores_equal_logits = 1 and diagnostic_only = 1", db("SELECT MIN(scores_equal_logits), MIN(diagnostic_only) FROM outputs")[0] == (1, 1))

# 3. Other reading patterns: the verdict and descriptive measures
fresh(); CURRENT["model"] = Model(POLICIES["always_Y"]); code, out = run_main(["--run-entry"])
summ = Path("exp2_c2_v0_4_0_summary.txt").read_text(encoding="utf-8")
check("always-Y: test fails, every cell flagged label-governed(Y), Lumen's pattern 8/8 and 64/64", code == 0 and "VERDICT: THE TEST FAILS" in summ and summ.count("label-governed(Y)") == 9 and "D1=8/8 | D2=64/64" in summ)
fresh(); CURRENT["model"] = Model(POLICIES["first_described"]); code, out = run_main(["--run-entry"])
summ = Path("exp2_c2_v0_4_0_summary.txt").read_text(encoding="utf-8")
check("first-described: every cell flagged position-governed(first)", summ.count("position-governed(first)") == 9)
fresh(); CURRENT["model"] = Model(POLICIES["Y_with_space"]); code, out = run_main(["--run-entry"])
check("' Y' counts as a valid Y (leading space stripped)", db("SELECT SUM(valid), SUM(chose_y) FROM outputs")[0] == (144, 144))
fresh(); CURRENT["model"] = Model(POLICIES["label_then_period"]); code, out = run_main(["--run-entry"])
summ = Path("exp2_c2_v0_4_0_summary.txt").read_text(encoding="utf-8")
check("'X.' is invalid under the complete-response rule and scored incorrect", db("SELECT SUM(valid), SUM(is_correct) FROM outputs")[0] == (0, 0) and "malformed=144" in summ)

# 4. Hard stops: void, marker, refusal to restart
fresh(); CURRENT["model"] = Model(POLICIES["reads_correctly"], mode=("scores_differ", 37)); code, out = run_main(["--run-entry"])
void = db("SELECT value FROM run_metadata WHERE key='run_void'")
check("scores differ from raw logits at call 37: run voided before storing that call", "RUN VOID" in str(code) and void and db("SELECT COUNT(*) FROM outputs")[0][0] == 36, str(code).splitlines()[0][:90])
CURRENT["model"] = Model(POLICIES["reads_correctly"]); code2, _ = run_main(["--run-entry"])
check("a voided database refuses to restart", "VOIDED" in str(code2))
fresh(); CURRENT["model"] = Model(POLICIES["reads_correctly"], mode=("first_token_differs", 5)); code, out = run_main(["--run-entry"])
check("first token differs from argmax at call 5: run voided", "argmax decoding check failed" in str(code) and db("SELECT COUNT(*) FROM outputs")[0][0] == 4)
fresh(); CURRENT["model"] = Model(POLICIES["reads_correctly"], mode=("startup_scores_differ",)); code, out = run_main(["--run-entry"])
check("startup check: scores differ from raw logits, refused before any entry call", "Startup check failed" in str(code) and db("SELECT COUNT(*) FROM outputs")[0][0] == 0)

# 5. Refusals at start
fresh(); CURRENT.pop("load_kwargs", None); RAM["avail_gib"] = 16.99; CURRENT["model"] = Model(POLICIES["reads_correctly"]); code, out = run_main(["--run-entry"])
RAM["avail_gib"] = 19.6
check("16.99 GiB free: refused before loading", "REFUSED (Req. 4)" in str(code) and "load_kwargs" not in CURRENT)
for name, kw, needle in [("a float32 parameter", {"bad_param": ("float32", "cpu")}, "REFUSED (Req. 3)"),
                         ("a parameter on another device", {"bad_param": ("bfloat16", "meta")}, "REFUSED (Req. 3)"),
                         ("an hf_device_map (offloading)", {"device_map": {"": "disk"}}, "REFUSED (Req. 3)"),
                         ("an active logits processor", {"processors": [type("RepetitionPenaltyLogitsProcessor", (), {"__call__": lambda s, i, x: x})()]}, "REFUSED (Req. 6)")]:
    fresh(); CURRENT["model"] = Model(POLICIES["reads_correctly"], **kw); code, out = run_main(["--run-entry"])
    check(f"{name}: refused", needle in str(code), str(code).splitlines()[0][:90])
fresh(); TOKS["c1"] = Tok(template="<|im_start|>{role}\n{content}<|im_end|>\n\n"); CURRENT["model"] = Model(POLICIES["reads_correctly"]); code, out = run_main(["--run-entry"])
TOKS["c1"] = Tok()
check("chat template rendering differs from condition 1's: refused", "REFUSED (Req. 7)" in str(code))
fresh(); TOKS["c1"] = Tok(raw="{% a different template that renders the same %}"); CURRENT["model"] = Model(POLICIES["reads_correctly"]); code, out = run_main(["--run-entry"])
TOKS["c1"] = Tok()
if hasattr(Tok(), "get_chat_template") and "get_chat_template" in Path(RUNNER).read_text(encoding="utf-8"):
    check("raw chat template differs but renders the same: refused", "REFUSED (Req. 7)" in str(code))
fresh(); TOKS["c2"] = Tok(ids={**ID, "Y": 57}); CURRENT["model"] = Model(POLICIES["reads_correctly"]); code, out = run_main(["--run-entry"])
TOKS["c2"] = Tok()
check("label IDs differ from condition 1's: refused", "REFUSED (Req. 6)" in str(code))
fresh(); CURRENT["serve_revision"] = {"Qwen/Qwen2.5-7B-Instruct": "0000000000000000000000000000000000000000"}; CURRENT["model"] = Model(POLICIES["reads_correctly"]); code, out = run_main(["--run-entry"])
CURRENT.pop("serve_revision")
check("a snapshot of another revision: refused", "REFUSED (Req. 2)" in str(code))

# 6. Resume
fresh(); CURRENT["model"] = Model(POLICIES["reads_correctly"], mode=("scores_differ", 10**9))
orig_run_slot = R.run_slot; calls = {"n": 0}
def run_slot_stop_at_60(*a, **k):
    calls["n"] += 1
    if calls["n"] > 60: raise KeyboardInterrupt
    return orig_run_slot(*a, **k)
R.run_slot = run_slot_stop_at_60
try: run_main(["--run-entry"])
except KeyboardInterrupt: pass
R.run_slot = orig_run_slot
check("interrupted after 60 calls", db("SELECT COUNT(*) FROM outputs")[0][0] == 60)
CURRENT["model"] = Model(POLICIES["reads_correctly"]); code, out = run_main(["--run-entry"])
check("resume under the same settings completes the other 84", code == 0 and db("SELECT COUNT(*) FROM outputs")[0][0] == 144 and db("SELECT COUNT(*) FROM sessions")[0][0] == 2)
check("resume logs memory again for its own first five calls", [r[0] for r in db("SELECT stage FROM memory_log WHERE session_id=2 ORDER BY id")][-1] == "after_call_5")
stored_before = db("SELECT value FROM run_metadata WHERE key='num_threads'")[0][0]
R.NUM_THREADS = 8; code, out = run_main(["--run-entry"]); R.NUM_THREADS = 6
check("resume with a changed setting is refused and the stored setting is untouched", "resume settings mismatch" in str(code) and db("SELECT value FROM run_metadata WHERE key='num_threads'")[0][0] == stored_before)
c = sqlite3.connect("exp2_c2_v0_4_0.db"); c.execute("UPDATE outputs SET messages_json = replace(messages_json, 'Setting', 'Settng') WHERE slot_id = 'd1_b00_B_dominance_c1'"); c.commit(); c.close()
code, out = run_main(["--run-entry"])
check("a stored prompt that differs from the runner's is refused on resume", "resume integrity" in str(code))

# 7. Dry run needs no model and stays offline
fresh(); CURRENT["model"] = None; CURRENT.pop("load_kwargs", None); code, out = run_main(["--dry-run"])
dr = Path("exp2_c2_v0_4_0_dry_run.txt").read_text(encoding="utf-8")
check("dry run: passes without loading a model, lists 144 prompts", code == 0 and "load_kwargs" not in CURRENT and dr.count("\n--- d") == 144 and not os.path.exists("exp2_c2_v0_4_0.db"))

print(f"\n{sum(ok for _, ok in results)} of {len(results)} checks passed")
