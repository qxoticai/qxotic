"""libjinfer through the Python package, against the models in the hub cache. Plain asserts:
`python test_jinfer.py`. Needs LiquidAI/LFM2.5-350M-GGUF:Q8_0 and LFM2.5-Embedding-350M-GGUF:Q8_0
cached (or a network); the optional speech, transcription and reranking checks run when their
model is cached and are skipped otherwise. Checks pin behaviour, not model prose: prompts have
decisive answers, because a near-tie flips under different kernels."""
import asyncio, base64, copy, ctypes, enum, json, logging, math, os, pickle, signal, struct, subprocess, sys, tempfile, threading, time, wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict
HERE = os.path.dirname(os.path.abspath(__file__))
if "JINFER_INSTALLED" in os.environ:  # check-wheel tests the installed package: this script's own directory, where the checkout's is, out of the path
    sys.path = [p for p in sys.path if os.path.abspath(p or os.curdir) != HERE]
else:
    sys.path.insert(0, HERE)
START = dict(os.environ)  # what a fresh interpreter below starts from, before this one's own JINFER_LOG


def fresh(code, **env):
    """code in a new interpreter, jinfer imported: the installed package under check-wheel, this checkout's
    otherwise; env set (None removes), over the environment the test began with minus jinfer's own"""
    base = {k: v for k, v in START.items() if k not in ("JINFER_LOG", "JINFER_OPTIONS")}
    base.update(env)
    base = {k: v for k, v in base.items() if v is not None}
    head = "" if "JINFER_INSTALLED" in base else f"import sys; sys.path.insert(0, {HERE!r})\n"
    return subprocess.run([sys.executable, "-c", head + "import jinfer\n" + code], capture_output=True, text=True, env=base)


os.environ["JINFER_LOG"] = "debug"  # the checks below read the debug lines: a failure's trace, a load's
import jinfer
import toknroll
from jinfer import _native as N

LM = "LiquidAI/LFM2.5-350M-GGUF:Q8_0"
EMB = "LiquidAI/LFM2.5-Embedding-350M-GGUF:Q8_0"
checks = 0

def ok(cond, what):
    global checks
    assert cond, what
    checks += 1

# a file named in a str is text, so the model would answer from its name: refused, with the recipe
with tempfile.TemporaryDirectory() as d:
    png = Path(d, "cat.png"); png.write_bytes(b"\x89PNG")
    try:
        jinfer._part(str(png)); ok(False, "a str naming an image is refused")
    except jinfer.InvalidArgument as e:
        ok("pass Path(" in str(e), f"the recipe: {e}")
    ok(jinfer._part("see cat.png") == {"type": "text", "text": "see cat.png"}, "text that mentions a file stays text")

# a JSON integer is the float a schema asked for; a WAV that is not PCM is the caller's argument
from typing import Optional
ok(type(jinfer._parse(3, float)) is float and jinfer._parse([1, 2.5], list[float]) == [1.0, 2.5] and type(jinfer._parse(3, Optional[float])) is float
   and type(jinfer._parse(3, int)) is int and jinfer._parse(True, float) is True, "schema=float gives a float")
with tempfile.TemporaryDirectory() as d:
    floatwav = Path(d, "float.wav")  # IEEE float, format 3: what numpy and DAWs write
    data = struct.pack("<4f", 0.5, -0.25, 1.0, 0.0)
    fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
    floatwav.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data)
    if hasattr(wave.Wave_read, "getformat"):  # Python 3.15 reads float WAVs: the samples, not their bits as integers
        pcm, rate = jinfer._read_wav(floatwav)
        ok(list(pcm) == [0.5, -0.25, 1.0, 0.0] and rate == 16000, f"a float WAV reads as its samples: {list(pcm)} at {rate}")
    else:
        try:
            jinfer._read_wav(floatwav); ok(False, "a float WAV must be refused where wave cannot read it")
        except jinfer.InvalidArgument as e:
            ok("float.wav" in str(e) and "3.15" in str(e), f"a float WAV: {e}")

# library
jinfer.configure("-Djinfer.offline=true")  # a test never downloads: offline is the process's, as the hub reads it
ok(jinfer.__version__ == "0.4.1", "version")
# jinfer-config: where a C build finds this install's headers and library, the version the package's
flags = subprocess.run([sys.executable, "-c", "from jinfer._config import main; import sys; sys.argv[1:] = ['--version', '--cflags', '--libs', '--pkgconfigdir']; raise SystemExit(main())"],
                       capture_output=True, text=True, timeout=60, env={**os.environ, **({} if "JINFER_INSTALLED" in os.environ else {"PYTHONPATH": HERE})})
ok(flags.returncode == 0 and flags.stdout.splitlines()[0] == jinfer.__version__, f"jinfer-config: {flags.stderr}")
include = Path(flags.stdout.splitlines()[1][2:])
ok(include == Path(jinfer.__file__).resolve().parent / "include", f"--cflags names the package's include directory: {include}")
ok(not os.environ.get("JINFER_INSTALLED") or {p.name for p in include.iterdir()} == {"jinfer.h", "toknroll.h"}, "an installed wheel carries both headers")
ok(str(N.locate("jinfer").parent) in flags.stdout.splitlines()[2], "--libs names the library's directory")
ok(not hasattr(jinfer, "Context") and not hasattr(jinfer, "Timings") and not hasattr(jinfer.LanguageModel, "decide") and "OpenAI" not in jinfer.__all__, "the surface is the documented one")
try:
    jinfer.load("nobody/does-not-exist-GGUF:Q8_0")
    ok(False, "missing model must raise")
except jinfer.JinferError as e:
    ok(isinstance(e, jinfer.NotFound) and isinstance(e, FileNotFoundError), f"an offline miss is NotFound: {e}")

records = []
handler = logging.Handler(); handler.emit = records.append
logging.getLogger("jinfer").addHandler(handler); logging.getLogger("jinfer").setLevel(logging.DEBUG)

# language model
m = jinfer.load(LM)
code = ctypes.c_int32()
ok(N.lib.jinfer_last_error(ctypes.byref(code)) == b"" and code.value == N.OK, "the load that succeeded cleared the miss before it")
# the failure reaches the log callback, where Python may call back in (a finalizer freeing a dropped
# handle): that call must not clear the error being raised
nested = logging.Handler(); nested.emit = lambda record: N.lib.jinfer_model_property(m._h, 1)
logging.getLogger("jinfer").addHandler(nested)
ok(N.lib.jinfer_model_property(m._h, 999) == N.EINVAL and b"999" in N.lib.jinfer_last_error(None), "a call from inside the log callback keeps the error")
logging.getLogger("jinfer").removeHandler(nested)

# the callback-safe functions, called from inside the callback: the _free functions and last_error
spare, spare_tk = jinfer.load(LM), None
freed = []
def free_inside(record):
    if not freed:
        freed.append(N.lib.jinfer_last_error(None) is not None)
        N.lib.jinfer_model_free(spare._ptr); spare._ptr = None
        N.lib.toknroll_tokenizer_free(spare_tk)
spare_tk = N.lib.jinfer_model_tokenizer(spare._h)
inside = logging.Handler(); inside.emit = free_inside
logging.getLogger("jinfer").addHandler(inside)
ok(N.lib.jinfer_model_property(m._h, 999) == N.EINVAL and freed == [True] and b"999" in N.lib.jinfer_last_error(None), "free and last_error from inside the callback")
logging.getLogger("jinfer").removeHandler(inside)

# the callback is set once, at import: a later set is refused, toknroll_log_set's too, as it is the same
ok(N.lib.jinfer_log_set(toknroll._native.log_callback("jinfer"), None) == N.EINVAL and b"jinfer_log_set must come once" in N.lib.jinfer_last_error(None), "jinfer_log_set is once, before any other call")
ok(N.lib.toknroll_log_set(toknroll._native.log_callback("jinfer"), None) == N.EINVAL and b"toknroll_log_set must come once" in N.lib.toknroll_last_error(None), "toknroll_log_set is the same one")
ok(isinstance(m, jinfer.LanguageModel) and not hasattr(m, "embed") and not hasattr(m, "kind"), f"{m!r}")
ok("kernels=native" in repr(m) and "threads=" in repr(m), f"repr says what runs: {m!r}")
ok(m.context_capacity == min(4096, m.max_context_length) and m.max_context_length >= m.context_capacity and m.name == "LFM2.5-350M-Q8_0", f"properties: name {m.name}, capacity {m.context_capacity} of {m.max_context_length}")
with jinfer.load(LM, context_capacity=1024) as small:
    ok(small.context_capacity == 1024 and small.max_context_length == m.max_context_length, "context_capacity=1024 is the state in use, the maximum unchanged")
    try:
        small.chat("word " * 1200, max_tokens=4).text; ok(False, "a prompt over the capacity must be refused")
    except jinfer.InvalidArgument as e:
        ok("1024" in str(e), f"over the capacity: {e}")
ok(jinfer.MAXIMUM_CONTEXT == -1, "the maximum is -1, as in C and Java")
with jinfer.load(LM, context_capacity=jinfer.MAXIMUM_CONTEXT) as whole:
    ok(whole.context_capacity == m.max_context_length, "context_capacity=MAXIMUM_CONTEXT is the maximum")
with jinfer.load(LM, context_capacity=0) as zero:
    ok(zero.context_capacity == m.context_capacity, "context_capacity=0 is the default")
    ok(zero.source == LM, f"the source is what load was given: {zero.source!r}")
try:
    jinfer.load(LM, context_capacity=None); ok(False, "None is no capacity: 0 is the default")
except TypeError as e:
    ok("context_capacity: got NoneType" in str(e), f"None refused: {e}")
for url, says in [("https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/blob/main/LFM2.5-350M-Q8_0.gguf",
                   "Use: hf.co/LiquidAI/LFM2.5-350M-GGUF:Q8_0"),
                  ("https://example.org/model.gguf", "download the file and pass its local path")]:
    try:
        jinfer.load(url); ok(False, f"a URL must be refused: {url}")
    except jinfer.InvalidArgument as e:
        ok(says in str(e), f"a URL names the ref to use or the download remedy: {e}")
try:
    jinfer.load(LM, context_capacity=2**32 - 1); ok(False, "a capacity past int32 must be refused, not wrapped to -1")
except jinfer.InvalidArgument as e:
    ok("does not fit a 32-bit integer" in str(e), f"past int32: {e}")
try:
    jinfer.load(LM, context_capacity=-2); ok(False, "a negative capacity but the maximum must be refused")
except jinfer.InvalidArgument as e:
    ok("-1 (the model's maximum)" in str(e), f"below the maximum's -1: {e}")
try:
    jinfer.load(LM, context_capacity=m.max_context_length + 1); ok(False, "a capacity above the maximum must be refused")
except jinfer.InvalidArgument as e:
    ok(str(m.max_context_length) in str(e) and "-1 selects the maximum" in str(e), f"above the maximum: {e}")
try:
    jinfer.load(LM, context_capacity="8k"); ok(False, "a string capacity must be a TypeError")
except TypeError as e:
    ok("context_capacity" in str(e), f"typed: {e}")
tk = m.tokenizer
ids = tk.encode("Hello world, how are you?")
ok(4 <= len(ids) <= 12 and all(isinstance(i, int) for i in ids), f"tokenizer.encode {ids}")
ok(tk.decode(ids) == "Hello world, how are you?" and tk.vocabulary_size > 1000 and tk.id(tk.token(ids[0])) == ids[0], "the model's tokenizer is a toknroll.Tokenizer")
ok(type(tk).__module__ == "toknroll" and repr(tk).startswith("Tokenizer("), f"{type(tk).__module__}.{type(tk).__name__}")

# the C functions themselves: a size is answered, a bad one refused, a string is never NULL
def last_code():
    code = ctypes.c_int32(); N.lib.jinfer_last_error(ctypes.byref(code)); return code.value
state = N.lib.jinfer_state_new(m._h, 64)
ok(state and N.lib.jinfer_state_ingest(state, (ctypes.c_int32 * 2)(*ids[:2]), 2) == 2, "a state ingests")
ok(N.lib.jinfer_state_logits(state, None, 0) == tk.vocabulary_size, "capacity 0 sizes the logits")
ok(N.lib.jinfer_state_logits(state, None, -1) == N.EINVAL and N.lib.jinfer_state_embedding(state, None, -1) in (N.EINVAL, N.EUNSUPPORTED), "a negative capacity is refused")
N.lib.jinfer_state_free(state)
ok(N.lib.jinfer_stream_text(m._h) == b"" and last_code() == N.EINVAL, "stream_text on a handle that is not a stream: \"\", the error in last_error")
ok(N.lib.jinfer_stream_result(None) == b"" and last_code() == N.EINVAL, "stream_result on NULL: \"\"")
ok(N.lib.jinfer_model_info(None) == b"" and last_code() == N.EINVAL, "model_info on NULL: \"\"")

r = m.chat("What is the capital of France? Answer in one word.", max_tokens=8, temperature=0)
ok("Paris" in r.text and not hasattr(r, "response") and not hasattr(r, "message"), f"answer: {r.text!r}")
ok(r.finish_reason in ("stop", "length") and r.tool_calls == [] and r.reasoning == "", "reply fields")
ok(r.usage.prompt_tokens > 0 and r.usage.completion_tokens >= 1 and r.usage.prompt_ms > 0 and r.usage.cached_tokens == 0, f"usage {r.usage}")

# determinism is a contract: temperature 0 gives the same tokens every run
texts = {m.chat("Name the largest planet of the solar system.", max_tokens=12, temperature=0).text for _ in range(3)}
ok(len(texts) == 1 and "Jupiter" in next(iter(texts)), f"deterministic at temperature 0: {texts}")

chunks = list(m.chat("Count from one to five, words only, comma separated.", max_tokens=32, temperature=0))
ok(len(chunks) >= 3 and "three" in "".join(chunks).lower(), f"streamed: {''.join(chunks)!r}")
async def collect():
    return [t async for t in m.chat("Count from one to five, words only, comma separated.", max_tokens=32, temperature=0)]
ok("".join(asyncio.run(collect())) == "".join(chunks), "async iteration gives the same stream")

# a system message, and a reply read after partial iteration is the whole reply
r = m.chat("Who are you?", system="You are Zog. Always start your answer with the word Zog.", max_tokens=12, temperature=0)
first = next(iter(r))
ok(first and r.text.startswith(first) and "Zog" in r.text, f"system + partial iteration: {r.text!r}")

ok(str(m.chat("What is the capital of France? One word.", max_tokens=8, temperature=0)).strip().startswith("Paris"), "a reply prints as its text")
try:
    jinfer._check(N.lib.jinfer_model_property(m._h, 999)); ok(False, "an unknown property key must be refused")
except jinfer.InvalidArgument as e:
    ok("999" in str(e), f"unknown property key: {e}")

# the audit's regressions: mistakes a new user makes get a clear answer
ok(m.conversation(messages="Hi").messages == [{"role": "user", "content": "Hi"}], "conversation(messages=str) is one turn")
try:
    m.chat(None); ok(False, "messages=None must be refused")
except TypeError as e:
    ok("messages" in str(e), f"messages=None: {e}")
try:
    m.chat([{"role": "system", "content": "A"}, {"role": "user", "content": "Hi"}], system="B"); ok(False, "two system prompts must be refused")
except jinfer.InvalidArgument as e:
    ok("system" in str(e), f"two system prompts: {e}")
try:
    m.chat("Hi", max_tokens=4).parsed; ok(False, "parsed without schema must explain")
except jinfer.InvalidArgument as e:
    ok("schema=" in str(e), f"parsed without schema: {e}")
try:
    m.chat("x", schema=dict[str, int]); ok(False, "dict[str, int] cannot be enforced")
except jinfer.InvalidArgument as e:
    ok("dict" in str(e), f"typed open object refused: {e}")
ok(isinstance(m.chat("A person named Ada as JSON.", schema=dict, max_tokens=200, temperature=0).parsed, dict), "schema=dict is a free-form object")
ok(m.tokenizer.decode(m.tokenizer.encode("hello world")) == "hello world", "decode inverts encode")
# a model is this process's: a pickle or a copy would carry an address that means nothing elsewhere
for clone in (pickle.dumps, copy.copy, lambda x: pickle.dumps(x.conversation())):
    try:
        clone(m); ok(False, "a model must not pickle or copy")
    except TypeError as e:
        ok("jinfer.load(" in str(e), f"a model refuses to leave its process: {e}")
r = m.chat("Hi", max_tokens=4)
before = repr(r); r.text
ok(before == "jinfer.Reply(generating)" and "finish_reason=" in repr(r), f"reply repr never blocks: {before} -> {r!r}")
r.close()
ok("finish_reason=" in repr(r), "a finished reply keeps its text after close")
r = m.chat("Write a long story about the sea.", max_tokens=300); first = next(iter(r)); r.close()
ok(r.finish_reason == "cancelled" and r.text.startswith(first) and r.usage.completion_tokens >= 1 and list(r) == [], f"a closed reply keeps what it produced: {r!r}")
r = m.chat("word " * 50000, max_tokens=4)  # past the context: the reply fails
reads = []
for _ in range(2):
    try:
        r.text
    except jinfer.InvalidArgument as e:
        reads.append(str(e))
ok(len(reads) == 2 and reads[0] == reads[1] and "context" in reads[0], f"a failed reply says why on every read: {reads}")
r.close()
try:
    m.chat("Three fruits.", schema=list[str], max_tokens=3, temperature=0).parsed; ok(False, "a cut-off JSON reply must explain")
except jinfer.InvalidArgument as e:
    ok("max_tokens" in str(e), f"cut-off JSON: {e}")
try:
    m.tokenizer.encode(123); ok(False, "encode non-str must be a TypeError")
except TypeError as e:
    ok("str" in str(e), f"encode non-str: {e}")
try:
    m.tokenizer.decode([10**6]); ok(False, "an out-of-range token id must be refused")
except ValueError as e:  # toknroll's InvalidArgument: the tokenizer's errors are toknroll's
    ok(type(e).__module__ == "toknroll" and "no token with id" in str(e), f"token id range: {e}")
try:
    m.chat("Hi", tools=[lambda x: x]); ok(False, "a lambda tool must be refused")
except jinfer.InvalidArgument as e:
    ok("lambda" in str(e), f"lambda tool: {e}")
try:
    jinfer.load("/nonexistent/model.gguf"); ok(False, "a missing path must be NotFound")
except jinfer.NotFound as e:
    ok("no such file" in str(e) and isinstance(e, FileNotFoundError), f"missing path: {e}")
try:
    jinfer.configure("-Djinfer.threads=4"); ok(False, "the runtime takes options before the first load only")
except jinfer.InvalidArgument as e:
    ok("once" in str(e), f"configure after a load: {e}")
sized = fresh("jinfer.configure('-Djinfer.threads=3'); m = jinfer.load(%r); print(repr(m))" % LM)
ok("threads=3" in sized.stdout, f"configure('-Djinfer.threads=3') sizes the pool: {sized.stdout.strip()[-60:]} {sized.stderr.strip()[-120:]}")
twice = fresh("jinfer.configure('-Djinfer.threads=3')\n"
              "try:\n    jinfer.configure('-Djinfer.trace=false')\nexcept jinfer.InvalidArgument as e:\n    print('refused:', e)")
ok("must come once" in twice.stdout, f"configure is one call: {twice.stdout.strip()[-80:]} {twice.stderr.strip()[-120:]}")
over = fresh("jinfer.configure('-Djinfer.threads=3'); m = jinfer.load(%r); print(repr(m))" % LM, JINFER_OPTIONS="-Djinfer.threads=2")
ok("threads=2" in over.stdout, f"JINFER_OPTIONS overrides configure: {over.stdout.strip()[-60:]} {over.stderr.strip()[-120:]}")
# JINFER_LOG says how many lines reach logging: a load's debug lines at debug, none at the default (warn)
# nor at off, one warning for a value it does not know; stderr stays empty, the callback being set
levels = ("import json, logging\n"
          "seen = []; h = logging.Handler(); h.emit = lambda r: seen.append(r.levelno)\n"
          "logging.getLogger('jinfer').addHandler(h); logging.getLogger('jinfer').setLevel(logging.DEBUG)\n"
          "jinfer.configure('-Djinfer.offline=true')\n"
          "with jinfer.load(%r): pass\n"
          "print(sorted(set(seen)))" % LM)
for value, want in (("debug", logging.DEBUG), (None, None), ("OFF", None), ("bogus", logging.WARNING)):
    run = fresh(levels, JINFER_LOG=value)
    seen = json.loads(run.stdout.strip().splitlines()[-1]) if run.returncode == 0 else None
    ok(seen is not None and run.stderr == "" and (seen[:1] == [want] if want else seen == []),
       f"JINFER_LOG={value}: levels {seen}, stderr {run.stderr.strip()[-160:]!r}")
knobs = fresh("jinfer.configure('-Djinfer.cache.sessions=1', '-Djinfer.cache.budget=512m', '-Djinfer.offline=true')\n"
              "m = jinfer.load(%r); print(m._info['cache_sessions'], m._info['cache_budget'])" % LM)
ok(knobs.stdout.strip() == f"1 {512 << 20}", f"cache knobs reach the engine: {knobs.stdout.strip()} {knobs.stderr.strip()[-120:]}")
bad = fresh("jinfer.configure('-Djinfer.cache.budget=lots', '-Djinfer.offline=true')\n"
            "try:\n    jinfer.load(%r)\nexcept jinfer.InvalidArgument as e:\n    print('refused:', e)" % LM)
# the toknroll functions libjinfer carries log through its sink too: to the "jinfer" logger, by JINFER_LOG
carried = fresh("import json, logging\n"
                "seen = []; h = logging.Handler(); h.emit = lambda r: seen.append(r.getMessage())\n"
                "logging.getLogger('jinfer').addHandler(h)\n"
                "jinfer.configure('-Djinfer.offline=true', '-Dtoknroll.gguf.pre.gpt2=alias:qwen2')\n"
                "from jinfer import _native as N\n"
                "N.lib.toknroll_tokenizer_free(N.lib.toknroll_tokenizer_load(%r.encode()))\n"
                "print(json.dumps(seen))" % LM)
said = json.loads(carried.stdout.strip().splitlines()[-1]) if carried.returncode == 0 else []
ok(any("replaces the registered pre-tokenizer 'gpt2'" in m for m in said) and carried.stderr == "",
   f"toknroll's lines in libjinfer reach the jinfer logger: {said} {carried.stderr.strip()[-160:]!r}")
ok("refused: jinfer.cache.budget must be" in bad.stdout and "lots" in bad.stdout, f"a bad budget is refused by name: {bad.stdout.strip()[-80:]} {bad.stderr.strip()[-120:]}")
try:
    m.chat("Hi", max_tokens="8"); ok(False, "a string max_tokens must be a TypeError")
except TypeError as e:
    ok("max_tokens" in str(e), f"option type checked: {e}")
r = m.chat("What is 2+2?", max_tokens=16, temperature=0, schema=int)
ok(json.loads(r.text) == {"value": 4} and r.parsed == 4, f"a scalar schema rides in an object on the wire: {r.text!r}")
ok(json.loads(m.chat("Name three planets.", max_tokens=48, temperature=0, schema=list[str]).text).__class__ is list, "a list schema goes bare")
ok(isinstance(m.chat([{"type": "text", "text": "What is the capital of France? One word."}], max_tokens=8, temperature=0).text, str), "a content list may start with a part dict")
try:
    m.chat("Hi", max_tokens=1, temperature=5).text; ok(False, "temperature 5 must be refused")
except jinfer.InvalidArgument as e:
    ok(not str(e).startswith("Invalid argument:"), f"no doubled prefix: {e}")

# a single function, a function as tool_choice, a dataclass result
def report(city: str) -> dict:
    """Weather report for a city."""
    return {"temp": 18}
r = m.chat("Weather in Oslo?", tools=report, tool_choice=report, max_tokens=48, temperature=0)
ok(r.finish_reason == "tool_calls" and r.tool_calls[0].name == "report", f"tools=fn, tool_choice=fn: {r.tool_calls}")
@dataclass
class Temp:
    celsius: int
def temp(city: str) -> Temp:
    """Temperature in a city."""
    return Temp(18)
cv = m.conversation(tools=[temp], max_tokens=48, temperature=0)
ok("18" in cv.chat("Temperature in Oslo? Use the tool.", tool_choice="temp").text and json.loads(cv.messages[2]["content"]) == {"celsius": 18}, "dataclass tool result is JSON")

# a typo in an option is an error at the call, not a silently ignored key
try:
    m.chat("Hi", temperatur=0); ok(False, "unknown option must be refused")
except TypeError as e:
    ok("temperatur" in str(e), f"typo refused: {e}")

# cancel mid-stream, then the model still answers
s = m.chat("List fifty animals.", max_tokens=200); next(iter(s)); s.close()
after = m.chat("What is the capital of France? Answer in one word.", max_tokens=12, temperature=0).text
ok("Paris" in after, f"usable after cancel: {after!r}")

# a type that contains itself is a $ref into the root's $defs, which the grammar follows
@dataclass
class Node:
    name: str
    children: list["Node"] = field(default_factory=list)
spec = jinfer._request([], Node | None, {})["response_format"]["json_schema"]["schema"]
ok("Node" in spec["$defs"] and "$defs" not in spec["properties"]["value"], f"recursive schema, $defs at the root: {spec}")
tree = m.chat("A tree: root 'a' with two children 'b' and 'c', which have no children. As JSON.", schema=Node, max_tokens=96, temperature=0).parsed
ok(isinstance(tree, Node) and all(isinstance(c, Node) for c in tree.children), f"a recursive dataclass parses: {tree}")

# a turn that fails in a later tool round leaves the history as it was, so the next turn works
def fetch_page(url: str) -> str:
    """Fetch a web page."""
    return "word " * 6000  # past the context: the round that reads it fails
tooling = m.conversation(tools=[fetch_page], max_tokens=32, temperature=0)
try:
    tooling.chat("Fetch https://example.com.", tool_choice=fetch_page).text; ok(False, "the over-context tool round must fail")
except jinfer.InvalidArgument:
    pass
ok(tooling.messages == [], f"a failed turn leaves no orphan tool call: {[x['role'] for x in tooling.messages]}")
ok(isinstance(tooling.chat("Say hi.", tool_choice="none").text, str) and len(tooling.messages) == 2, "the conversation carries on")
try:
    tooling.chat("Hi", temperature="hot"); ok(False, "a turn refused before it starts must raise")
except TypeError:
    ok(len(tooling.messages) == 2, f"a turn refused before it starts leaves no message behind: {[x['role'] for x in tooling.messages]}")

# two threads iterating one reply share it: a step at a time, each chunk to exactly one of them
r = m.chat("Count from one to twenty in words.", max_tokens=48, temperature=0)
halves, errors = [[], []], []
def drain(into):
    try:
        into.extend(r)
    except Exception as e:
        errors.append(e)
threads = [threading.Thread(target=drain, args=(h,)) for h in halves]
for t in threads: t.start()
for t in threads: t.join(timeout=60)
ok(not errors and r.finish_reason in ("stop", "length") and sum(len(c) for c in halves[0] + halves[1]) == len(r.text) > 0,
   f"two threads share one reply: {len(halves[0])} + {len(halves[1])} chunks, {errors}, {r!r}")

# schema: the reply is the Python type it was asked for
@dataclass
class Place:
    city: str
    country: str
    continent: Literal["Europe", "Asia", "Africa", "America", "Oceania"]
place = m.chat("Where is the Eiffel Tower?", max_tokens=64, temperature=0, schema=Place).parsed
ok(isinstance(place, Place) and "paris" in place.city.lower() and place.continent == "Europe", f"dataclass schema: {place}")
turn = m.conversation(system="Be brief.", max_tokens=64, temperature=0)
ok(isinstance(turn.chat("Where is the Eiffel Tower?", schema=Place).parsed, Place) and turn.messages[-1]["role"] == "assistant", "a conversation turn takes a schema")
class Colours(TypedDict):
    colours: list[str]
doc = m.chat("Name two colours.", max_tokens=32, temperature=0, schema=Colours).parsed
ok(isinstance(doc, dict) and len(doc["colours"]) == 2, f"TypedDict schema: {doc}")
class Mood(enum.Enum):
    happy = "happy"; sad = "sad"
mood = m.chat("I won the lottery! How do I feel?", max_tokens=8, temperature=0, schema=Mood).parsed
ok(mood is Mood.happy, f"Enum schema: {mood}")
ok(m.chat("Name three planets.", max_tokens=32, temperature=0, schema=list[str]).parsed.__class__ is list, "list[str] schema")
schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
ok("paris" in m.chat("Where is the Eiffel Tower?", max_tokens=32, temperature=0, schema=schema).parsed["city"].lower(), "dict schema")
class Pyd:  # the duck type Pydantic models have, without the dependency
    @staticmethod
    def model_json_schema(): return schema
    @staticmethod
    def model_validate(value): return ("Pyd", value)
ok(m.chat("Where is the Eiffel Tower?", max_tokens=32, temperature=0, schema=Pyd).parsed[0] == "Pyd", "Pydantic-shaped schema")

# stop sequences are honoured
r = m.chat("Say the alphabet separated by spaces.", max_tokens=40, temperature=0, stop=["e"])
ok("e" not in r.text and r.finish_reason == "stop", f"stop: {r.text!r}")

# tools as functions: the schema comes from the signature, a conversation runs them
calls_made = []
def weather(city: str, unit: str = "celsius") -> dict:
    """Current weather for a city.

    Not part of the description."""
    calls_made.append(city)
    return {"city": city, "temperature": 18, "unit": unit, "sky": "clear"}
spec = jinfer._tool(weather)["function"]
ok(spec["name"] == "weather" and spec["description"] == "Current weather for a city." and spec["parameters"]["required"] == ["city"]
   and spec["parameters"]["properties"]["unit"] == {"type": "string"}, f"tool schema from the function: {spec}")
chat = m.conversation(system="You are a helpful assistant.", tools=[weather], max_tokens=64, temperature=0)
r = chat.chat("What's the weather in Zurich right now? Use the tool.")
ok("18" in r.text and calls_made == ["Zurich"] and [x["role"] for x in chat.messages] == ["system", "user", "assistant", "tool", "assistant"], f"tool ran, model answered: {r.text!r}")
# the single-shot form leaves the call to you
r = m.chat("What's the weather in Zurich?", tools=[weather], tool_choice={"type": "function", "function": {"name": "weather"}}, max_tokens=64, temperature=0)
ok(r.finish_reason == "tool_calls" and r.tool_calls[0].name == "weather" and "Zurich" in json.dumps(r.tool_calls[0].arguments), f"single-shot tool call: {r.tool_calls}")
forced = m.conversation(tools=[weather], max_tokens=64, temperature=0)
r = forced.chat("What's the weather in Zurich?", tool_choice={"type": "function", "function": {"name": "weather"}})
# a forced tool_choice applies to the first round only: the function runs once, then the model answers
ok(r.finish_reason == "stop" and r.text and len(calls_made) == 2, f"forced call ran once, then an answer: {r.text!r}")
hand = m.conversation(tools=[jinfer._tool(weather)], max_tokens=64, temperature=0)   # a dict tool has nobody to run it here
try:
    hand.chat("What's the weather in Zurich?"); ok(False, "a conversation must refuse a tool it cannot run")
except jinfer.InvalidArgument as e:
    ok("functions" in str(e) and len(hand.messages) == 0, f"dict tool in a conversation: {e}")

# a conversation remembers, forks and rewinds; the engine serves the shared prefix from its state
chat = m.conversation(system="You are a helpful assistant.", max_tokens=16, temperature=0)
chat.chat("My name is Zoltan. Remember it.")
r = chat.chat("What is my name?")
ok("Zoltan" in r.text and len(chat.messages) == 5 and chat.messages[-1]["role"] == "assistant", f"conversation: {r.text!r} {len(chat.messages)}")
ok(r.usage.cached_tokens > 0, f"second turn served from the cache: {r.usage}")
branch = chat.fork()
branch.chat("Forget that. What is 2+2? Digits only.")
ok(len(branch.messages) == 7 and len(chat.messages) == 5, "fork is independent")
chat.rewind(1)
ok(len(chat.messages) == 3 and chat.messages[-1]["role"] == "assistant", f"rewind drops one exchange: {[x['role'] for x in chat.messages]}")
ok(chat.fork().rewind(10).messages == [{"role": "system", "content": "You are a helpful assistant."}], "rewind past the start keeps the system prompt")
parts = list(chat.chat("Count from one to five, words only, comma separated.", max_tokens=24))
ok(len(parts) >= 3 and "".join(parts) == chat.messages[-1]["content"], f"a conversation turn streams: {parts}")
r = chat.chat("Write a long story about the sea.", max_tokens=300); first = next(iter(r)); r.close()
ok(chat.messages[-1]["content"].startswith(first) and r.finish_reason == "cancelled", "a cancelled turn keeps the words that were said")
r = chat.chat("Write a long story about the sea.", max_tokens=300); r.close()
ok(chat.messages[-1]["role"] == "assistant" and chat.messages[-1]["content"].startswith(first), "a turn cancelled before a word leaves no trace")
secret_calls = []
def secret() -> str:
    """The secret word."""
    secret_calls.append(1); return "pineapple"
r = m.conversation(tools=[secret], max_tokens=32, temperature=0).chat("What is the secret word? Use the tool, then tell me.", tool_choice=secret)
parts = list(r)
ok(secret_calls == [1] and "pineapple" in "".join(parts).lower() and r.usage.completion_tokens > 0, f"a tool turn streams the answer after the call: {parts}")

# prepare computes the prefix now; the next turn finds it cached
warm = m.conversation(system="You are a terse assistant. " * 20)
warm.prepare()
r = warm.chat("Hi", max_tokens=4)
ok(r.usage.cached_tokens > 0, f"prepared prefix cached: {r.usage}")

# the prompt cache file is read and extended: a later model finds what this one prepared
catalog = os.path.join(tempfile.mkdtemp(), "prompts.bin")
with jinfer.load(LM, prompt_cache=catalog) as m1:
    m1.conversation(system="You are a terse assistant. " * 10).prepare()
with jinfer.load(LM, prompt_cache=catalog) as m2:
    r = m2.conversation(system="You are a terse assistant. " * 10).chat("Hi", max_tokens=2)
    ok(r.usage.cached_tokens > 0, f"prompt cache survives the model: {r.usage}")
notes = os.path.join(tempfile.mkdtemp(), "notes.txt"); Path(notes).write_bytes(b"my notes, not a cache" * 1000)
try:
    jinfer.load(LM, prompt_cache=notes); ok(False, "a file that is not a cache must be refused")
except jinfer.JinferError as e:
    ok("name another file" in str(e) and "delete" not in str(e) and Path(notes).read_bytes().startswith(b"my notes"), f"someone's file is refused, never advised away: {e}")
catalog = os.path.join(tempfile.mkdtemp(), "prompts.bin")
m1 = jinfer.load(LM, prompt_cache=catalog)
kept = m1.conversation(system="You are a curt assistant. " * 10, max_tokens=2)
kept.chat("Hi").text; kept.prepare()   # the conversation keeps its finished reply
m1.close()
with jinfer.load(LM, prompt_cache=catalog) as m2:
    r = m2.conversation(system="You are a curt assistant. " * 10).chat("Hi", max_tokens=2)
    ok(r.usage.cached_tokens > 0, f"close() saves the catalog while a finished reply is still held: {r.usage}")
del kept

# media are values: strings, Paths and bytes become content parts
parts = jinfer._content(["What is this?", b"\x89PNG\r\n\x1a\n" + b"\0" * 8])
ok(parts[0] == {"type": "text", "text": "What is this?"} and parts[1]["image_url"]["url"].startswith("data:image/png;base64,"), "parts from text and PNG bytes")
wavpath = Path(tempfile.mkdtemp()) / "a.wav"; wavpath.write_bytes(b"RIFF\0\0\0\0WAVEfmt ")
ok(jinfer._part(wavpath)["input_audio"]["format"] == "wav" and jinfer._part(b"RIFF\0\0\0\0WAVE")["type"] == "input_audio", "audio parts from a Path and bytes")
try:
    jinfer._part(b"not a known format"); ok(False, "unknown bytes must be refused")
except jinfer.InvalidArgument as e:
    ok("Path" in str(e), f"unknown bytes: {e}")

skipped = []   # a model not here skips its checks, said at the end: the run fails on it, as the C suite's does

def cached(ref, **kw):
    try:
        return jinfer.load(ref, **kw)
    except jinfer.JinferError:
        print(f"skipped: {ref} is not cached")
        skipped.append(ref)
        return None

# a corrupt image is refused, never decoded into a frame nobody sent
if (vl := cached("LiquidAI/LFM2.5-VL-450M-GGUF:Q8_0", companions={"media": "LiquidAI/LFM2.5-VL-450M-GGUF/mmproj-LFM2.5-VL-450m-Q8_0.gguf"})) is not None:
    try:
        vl.chat([b"\x89PNG" + b"\0" * 20, "What is this?"], max_tokens=4).text; ok(False, "a corrupt PNG must be refused")
    except jinfer.InvalidArgument as e:
        ok("decoded" in str(e), f"corrupt image: {str(e)[:80]}")
    vl.close()

# a generation that fails raises its own error, not the result accessor's
try:
    m.chat([base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"), "What is this?"], max_tokens=4).text; ok(False, "an image to a text-only model must be refused")  # a valid 1x1 PNG
except jinfer.JinferError as e:
    ok("companion" in str(e), f"image to a text-only model: {str(e)[:70]}")

# the model outlives its handle while a reply is live
s = m.chat("Say hi.", max_tokens=4); m.close(); ok(isinstance(s.text, str), "reply after model close"); s.close()

# OpenAI surface, a migration aid
client = jinfer.OpenAI(LM)
r = client.chat.completions.create(messages=[{"role": "user", "content": "What is the capital of France? Answer in one word."}], max_tokens=8, temperature=0, n=1)
ok("Paris" in r.choices[0].message.content and r.object == "chat.completion", f"openai: {r.choices[0].message.content!r}")
deltas = [c.choices[0].delta.get("content", "") for c in client.chat.completions.create(messages=[{"role": "user", "content": "Count to three."}], max_tokens=16, stream=True)]
ok(len(deltas) >= 2 and deltas[-1] == "", f"openai stream: {deltas}")
r = client.chat.completions.create(messages=[{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "A JSON object with a city."}], response_format={"type": "json_object"}, max_completion_tokens=24, temperature=0)
ok(isinstance(json.loads(r.choices[0].message.content), dict) and r.usage.completion_tokens <= 24, f"openai json_object, developer role, max_completion_tokens: {r.choices[0].message.content!r}")
tool = {"type": "function", "function": {"name": "weather", "description": "Weather for a city.",
                                          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
chunks = list(client.chat.completions.create(messages=[{"role": "user", "content": "Weather in Oslo?"}], tools=[tool], tool_choice="required", max_tokens=48, temperature=0, stream=True))
calls = [c for c in chunks if c.choices[0].delta.get("tool_calls")]
ok(len(calls) == 1 and calls[0].choices[0].delta.tool_calls[0].function.name == "weather" and chunks[-1].choices[0].finish_reason == "tool_calls",
   f"openai stream carries the tool calls: {[c.choices[0].delta for c in chunks]}")
client.close()

# embeddings
try:
    jinfer.load(EMB).embed([1, 2]); ok(False, "non-strings must be refused")
except TypeError as e:
    ok("str" in str(e), f"embed non-str: {e}")
e = jinfer.load(EMB)
ok(isinstance(e, jinfer.Embedder) and e.dimension > 0 and not hasattr(e, "chat") and e.context_capacity == min(4096, e.max_context_length) > 0, f"{e!r}")
v = e.embed(["AI on the JVM", "the JVM thinks now", "the python shed its skin"])
def cos(a, b): return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
rows = [list(map(float, row)) for row in v]
ok(len(rows) == 3 and len(rows[0]) == e.dimension, "embed shape")
ok(cos(rows[0], rows[1]) > cos(rows[0], rows[2]), f"similar beats unrelated: {cos(rows[0], rows[1]):.3f} vs {cos(rows[0], rows[2]):.3f}")
one = e.embed("AI on the JVM")
# (1e-3: the native int8 kernels quantize activations per batch, so a row embedded alone differs
# from the same row inside a batch by ~1e-4 in cosine)
ok(len(one) == 1 and len(one[0]) == e.dimension and abs(cos(list(map(float, one[0])), rows[0]) - 1) < 1e-3, "one string is a batch of one")
ok(len(e.embed(["word " * 4000] * 3)) == 3, "texts of thousands of tokens embed whole")
# the size is count x dimension, answered before the model runs: a text the model would refuse
# does not fail the sizing call, and a size past int32 is refused rather than wrapped
with jinfer.load(EMB, context_capacity=600) as short:
    too_long = jinfer._strings(["word " * 2000, "a"], "texts")
    ok(N.lib.jinfer_embed(short._h, too_long, 2, 0, None, 0) == 2 * short.dimension and last_code() == N.OK, "sizing runs no model")
    room = (ctypes.c_float * (2 * short.dimension - 1))()
    ok(N.lib.jinfer_embed(short._h, too_long, 2, 0, room, len(room)) == 2 * short.dimension, "too little room: the size, no model run")
    out = (ctypes.c_float * (2 * short.dimension))()
    rc = N.lib.jinfer_embed(short._h, too_long, 2, 0, out, len(out)); why = N.lib.jinfer_last_error(None)
    ok(rc == N.EINVAL and b"600" in why and b"context_capacity" in why and b"contextCapacity" not in why,
       f"the run refuses the text, naming the knob as C and Python spell it: {why!r}")
n = 2**31 // e.dimension + 1
many = (ctypes.c_char_p * n)(*([b"a"] * n))
ok(N.lib.jinfer_embed(e._h, many, n, 0, None, 0) == N.EINVAL and b"2^31" in N.lib.jinfer_last_error(None), "a size past int32 is refused")
del many
try:
    e.embed("a", dimension=-1); ok(False, "a negative dimension must be refused")
except jinfer.InvalidArgument as err:
    ok("negative" in str(err), f"dimension=-1: {err}")
try:
    e.embed("hello\0 completely different text"); ok(False, "a text with a NUL must be refused, not cut there")
except jinfer.InvalidArgument as err:
    ok("NUL" in str(err), f"a NUL in a text: {err}")
try:
    e.embed("AI on the JVM", dimension=64); ok(False, "a fixed-dimension model must refuse truncation")
except jinfer.InvalidArgument as err:
    ok("fixed" in str(err), f"dimension refused with a reason: {err}")
emb_client = jinfer.OpenAI(e)
ok(len(emb_client.embeddings.create(input=["a", "b"]).data[1].embedding) == e.dimension, "openai embeddings")
e.close()

# the other kinds, when their model is already cached (offline: never download in a test)

if (rr := cached("mradermacher/Qwen3-Reranker-0.6B-GGUF:Q8_0")) is not None:
    ok(isinstance(rr, jinfer.Reranker) and rr.context_capacity == min(4096, rr.max_context_length), f"{rr!r}: the default, a reranker's too")
    scores = rr.rerank("capital of France", ["Paris is the capital of France.", "Bananas are yellow."])
    ok(scores[0] > scores[1], f"rerank order {scores}")
    ok(len(rr.rerank("q", "one document")) == 1, "one document is a list of one")
    rr.close()
wav = None
if (tts := cached("simonfxr/kokoro.cpp-GGUF:Q8_0", companions={"voice": "simonfxr/kokoro.cpp-GGUF/voices/kokoro-voice-af_heart.gguf"})) is not None:
    ok(isinstance(tts, jinfer.Speaker) and tts.sample_rate == 24000, f"{tts!r} {tts.sample_rate}")
    speech = tts.speak("Turns out, matrix multiplications can talk.", speed=1.3)
    ok(repr(speech) == "jinfer.Speech(generating)", "speech repr never blocks")
    chunks = list(speech)
    ok(repr(speech).startswith("jinfer.Speech(") and "Hz)" in repr(speech), f"speech repr: {speech!r}")
    seconds = len(speech.audio) / speech.sample_rate
    ok(len(chunks) >= 1 and 1.0 < seconds < 10 and len(speech.audio) == sum(len(c) for c in chunks), f"speech: {len(chunks)} chunks, {seconds:.1f} s")
    try:
        tts.speak("a\0b").audio; ok(False, "a NUL in speech text must be refused")
    except jinfer.InvalidArgument as e:
        ok("NUL" in str(e), f"a NUL in speech text: {e}")
    wav = os.path.join(tempfile.mkdtemp(), "speech.wav")
    speech.save(wav)
    ok(os.path.getsize(wav) > 44 + len(speech.audio), f"saved {wav}")
    tts.close()
if (asr := cached("mudler/parakeet-cpp-gguf/tdt-0.6b-v3-q8_0.gguf")) is not None:
    ok(isinstance(asr, jinfer.Transcriber) and asr.sample_rate == 16000, f"{asr!r}")
    try:
        asr.transcribe([0.0] * 100); ok(False, "pcm without a rate must be refused")
    except jinfer.InvalidArgument as e:
        ok(isinstance(e, ValueError) and isinstance(e, jinfer.JinferError), f"typed invalid argument: {e}")
    if wav:
        t = asr.transcribe(wav)   # a 24 kHz file; the library resamples
        ok("matrix" in t.text.lower() and len(t.words) >= 5 and t.words[0].end > t.words[0].start, f"transcript: {t.text}")
    asr.close()

# the library's lines reached logging.getLogger("jinfer")
ok(any("loaded" in r.getMessage() for r in records) and any(r.levelno == logging.DEBUG for r in records), f"log records {[r.getMessage() for r in records[:3]]}")
# the static libjam is found: prefill runs on the native int8 kernels, not the Java fallback
ok(any("jam providers [native" in r.getMessage() for r in records), "native jam linked in")

# cancel from another thread: the blocked step returns Cancelled, the result still counts what ran
m = jinfer.load(LM)
r = m.chat("Write a very long story about the sea.", max_tokens=400)
seen, outcome = [], []
def consume():
    try:
        for text in r:
            seen.append(text)
    except jinfer.Cancelled:
        outcome.append("cancelled")
t = threading.Thread(target=consume); t.start()
while not seen and t.is_alive(): time.sleep(0.01)
N.lib.jinfer_stream_cancel(r._ptr)
t.join(timeout=30)
ok(outcome == ["cancelled"] and seen, f"cancel from another thread: {outcome} after {len(seen)} chunks")
ok(r.finish_reason == "cancelled" and 0 < r.usage.completion_tokens <= 400 and r.usage.prompt_tokens > 0, f"result after cancel: {r.finish_reason} {r.usage}")
ok(jinfer.__version__ == "0.4.1" and N.lib.jinfer_version().decode() == "0.4.1", f"version {jinfer.__version__}")

# close() from another thread while one iterates: the iterating thread hears Cancelled, the partial result stays
r = m.chat("Write a very long story about the sea.", max_tokens=400)
seen, outcome = [], []
def consume_until_closed():
    try:
        for text in r:
            seen.append(text)
    except jinfer.Cancelled:
        outcome.append("cancelled")
t = threading.Thread(target=consume_until_closed); t.start()
while not seen and t.is_alive(): time.sleep(0.01)
r.close()
t.join(timeout=30)
ok(outcome == ["cancelled"] and r.finish_reason == "cancelled" and r.text.startswith(seen[0]) and r.usage.completion_tokens >= len(seen),
   f"close from another thread keeps the partial reply: {outcome} {r!r}")

# a closed model's weights go with it: load and close again and again, and only the open model's mappings stay
def mapped(path):
    with open("/proc/self/maps") as f:
        return sum(1 for line in f if line.split()[-1] == path)
if os.path.exists("/proc/self/maps"):
    blob = os.path.realpath(m._info["path"])  # the hub cache's snapshot links to its blob, which the mapping names
    before = mapped(blob)
    for _ in range(3):
        cycle = jinfer.load(LM); cycle.chat("Hi", max_tokens=2).text; cycle.close()
    deadline = time.monotonic() + 10  # close() collects; the runtime's cleaner thread unmaps right after
    while (after := mapped(blob)) != before and time.monotonic() < deadline:
        time.sleep(0.05)
    ok(before > 0 and after == before, f"closed models stay mapped: {before} mappings before, {after} after")

# a stream takes one call at a time: a second thread's call while a step blocks is JINFER_EBUSY
r = m.chat("Write a very long story about the sea.", max_tokens=200)
steps = []
def step_all():  # steps to the end, waiting out the main thread's steps
    while (rc := N.lib.jinfer_stream_step(r._ptr)) in (N.OK, N.EBUSY): steps.append(rc)
    steps.append(rc)
t = threading.Thread(target=step_all); t.start()
while not steps: time.sleep(0.001)
busy = [N.lib.jinfer_stream_step(r._ptr) for _ in range(50)]  # the other thread is inside a step nearly always
texts = [(N.lib.jinfer_stream_text(r._ptr), last_code()) for _ in range(2000)]
N.lib.jinfer_stream_cancel(r._ptr)  # exempt: any thread, any time
t.join(timeout=60)
ok(N.EBUSY in busy and set(busy) <= {N.EBUSY, N.OK, 1, N.ECANCELLED}, f"a concurrent step: {sorted(set(busy))}")
ok((b"", N.EBUSY) in texts and all(code in (N.OK, N.EBUSY) for _, code in texts), "a concurrent stream_text: \"\" and JINFER_EBUSY")
ok(not t.is_alive(), "the stepping thread ended")
r.close()

# a child forked once the library started is refused at once, where it would hang; the parent carries on
if hasattr(os, "fork"):
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)  # a hung child dies rather than outlive the test
        status = 0
        for call in (lambda: m.chat("Hi", max_tokens=2).text, lambda: m.tokenizer.encode("hi")):
            try:
                call(); status = 3
            except (jinfer.JinferError, toknroll.ToknrollError) as e:   # the tokenizer is toknroll's face of libjinfer
                status = status or (0 if "forked" in str(e) else 4)
        m.close()  # a free in the child does nothing, and returns
        os._exit(status)
    rc = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    ok(rc == 0, f"forked child: {'hung' if rc == -signal.SIGALRM else rc}")
    ok(m.chat("Say hi.", max_tokens=4, temperature=0).text, "the parent answers after the fork")
handle = m.tokenizer._h
m.tokenizer.close()  # the handle jinfer_model_tokenizer gave is the caller's: closing frees it
ok(N.lib.toknroll_vocabulary_size(ctypes.c_void_p(handle)) < 0, "a model tokenizer's close frees its handle")
m.close()
print(f"ok: {checks} checks, {len(skipped)} models skipped")
if skipped and not os.environ.get("CTEST_ALLOW_SKIP"):
    sys.exit("a skipped model fails the run: cache " + ", ".join(skipped) + ", or set CTEST_ALLOW_SKIP=1")
