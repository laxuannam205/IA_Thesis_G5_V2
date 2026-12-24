"""Records and replays the output of one notebook cell (printed text, tables, figures, grayscale images) — for the ① → ⑥ cells.
Also keeps the notebook output short (QUIET).

In the notebook:  dg.record.register()  then every cell starts with  %%step <name>
  • RUN_STAGE_1 = True : the cell runs normally (its output still appears immediately) and every output is copied to
    <results_dir>/notebook_outputs/<name>.json.
  • RUN_STAGE_1 = False: the cell is NOT run again (the grayscale images already exist); the saved output of that cell is replayed. So a Colab
    run that starts at ⑦ still shows every figure, table and grayscale image of ① → ⑥.
QUIET = True (2026-12-05): from the cell that calls register() on, a printed line appears in the notebook only when it is written with show(...)
(results and the name of the method applied), or holds a warning / error mark (VISIBLE). Every other printed line (paths, technical parameters,
progress, checks that passed) is hidden; in a %%step cell it is still written to notebook_outputs/<name>.json as a "detail" stream.
Tables, figures and images (display) are not affected. QUIET = False prints everything as before.
"""
import base64
import datetime
import json
import os
import pathlib
import platform
import sys

FOLDER = "notebook_outputs"
LEGACY_STEP_NAMES = {"s5_split": "s6_split", "s6_balance": "s5_balance", "s6_augment": "s7_1_augment", "s6_save_images": "s7_1_save_images"}   # %%step names before 2026-11-24 (old numbering ⑤ balance / ⑥ split / 7.1 augment)
QUIET = True
VISIBLE = ("⚠", "✖", "Traceback", "Error", " - val_macro_f1:", "best epoch")   # a printed line holding one of these always appears (warnings, errors, one line per training epoch)
_active = None      # the _Quiet stream while a cell runs (QUIET)
_depth = 0          # nesting of cells: %%step runs its body as a nested cell


class _Quiet:
    """Replaces sys.stdout while a cell runs (QUIET): a complete line appears only when show() wrote it or it holds a VISIBLE mark.
    copy(name, text), when set by a %%step cell, receives every line: name "stdout" (shown) or "detail" (hidden)."""

    def __init__(self, stream):
        self._stream, self._buf, self.copy = stream, "", None

    def _emit(self, text, visible):
        if visible:
            self._stream.write(text)
        if self.copy is not None:
            self.copy("stdout" if visible else "detail", text)

    def write(self, s):
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit(line + "\n", any(v in line for v in VISIBLE))
        return len(s)

    def finish(self):
        if self._buf:
            self._emit(self._buf, any(v in self._buf for v in VISIBLE))
            self._buf = ""

    def show(self, text):
        self.finish()
        self._emit(text, True)

    def flush(self):
        return self._stream.flush()

    def __getattr__(self, k):
        return getattr(self._stream, k)


def show(*args, sep=" ", end="\n"):
    """print() for the lines that must appear in the notebook: results and the name of the method applied."""
    text = sep.join(str(a) for a in args) + end
    if _active is not None:
        _active.show(text)
    else:
        sys.stdout.write(text)
    sys.stdout.flush()


def _start_quiet(*_):
    global _active, _depth
    _depth += 1
    if QUIET and _active is None and _depth == 1:
        _active = _Quiet(sys.stdout)
        sys.stdout = _active


def _end_quiet(*_):
    global _active, _depth
    _depth = max(0, _depth - 1)
    if _depth == 0 and _active is not None:
        _active.finish()
        if sys.stdout is _active:
            sys.stdout = _active._stream
        _active = None


class _Tee:
    """Replaces sys.stdout / sys.stderr while the cell runs: text is still printed as usual and copied at the same time."""

    def __init__(self, stream, name, copy):
        self._stream, self._name, self._copy = stream, name, copy

    def write(self, s):
        if s:
            self._copy(self._name, s)
        return self._stream.write(s)

    def flush(self):
        return self._stream.flush()

    def __getattr__(self, k):
        return getattr(self._stream, k)


def _json_data(data):
    """Images (bytes) -> base64 strings, the way nbformat stores image/png."""
    return {k: base64.b64encode(v).decode("ascii") if isinstance(v, (bytes, bytearray)) else v for k, v in (data or {}).items()}


def environment():
    return "Google Colab" if "google.colab" in sys.modules else f"local machine ({platform.system()})"


def run_and_record(ip, cell, path):
    """Runs the code of `cell` in the shell `ip`; the output appears normally and is written to the JSON file `path` (only when the cell succeeds)."""
    outputs = []

    def copy_text(name, s):
        if outputs and outputs[-1]["output_type"] == "stream" and outputs[-1]["name"] == name:
            outputs[-1]["text"] += s
        else:
            outputs.append({"output_type": "stream", "name": name, "text": s})

    def copy_display(data, metadata):
        outputs.append({"output_type": "display_data", "data": _json_data(data), "metadata": metadata or {}})

    pub, dh = ip.display_pub, ip.displayhook
    orig_pub, orig_dh = pub.publish, getattr(dh, "write_format_data", None)

    def publish(data=None, metadata=None, *a, **kw):           # display(...), plt.show(): tables, figures, images
        if not kw.get("update"):
            copy_display(data, metadata)
        return orig_pub(data, metadata, *a, **kw)

    def write_format_data(format_dict, md_dict=None):          # value of the last expression of the cell
        copy_display(format_dict, md_dict)
        return orig_dh(format_dict, md_dict)

    out, err = sys.stdout, sys.stderr
    quiet = isinstance(out, _Quiet)
    if quiet:                                                    # QUIET: the quiet stream copies every line (shown → "stdout", hidden → "detail")
        out.finish()
        out.copy = copy_text
    else:
        sys.stdout = _Tee(out, "stdout", copy_text)
    sys.stderr = _Tee(err, "stderr", copy_text)
    pub.publish = publish
    if orig_dh is not None:
        dh.write_format_data = write_format_data
    try:
        result = ip.run_cell(cell)
    finally:
        if quiet:
            out.finish()
            out.copy = None
        sys.stdout, sys.stderr = out, err
        pub.publish = orig_pub
        if orig_dh is not None:
            dh.write_format_data = orig_dh
    if result.success:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"), "environment": environment(), "quiet": quiet,
                                   "outputs": outputs}, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, path)
    result.raise_error()


def replay(ip, path):
    """Replays, in order, every output recorded in the JSON file `path`."""
    path = pathlib.Path(path)
    if not path.exists():
        show(f"⏭ This cell is not re-run (RUN_STAGE_1 = False) and there is no saved output ({path.name}) to replay.")
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    show(f"↻ Not re-run (the existing grayscale images are used): output saved at {d['time']}")
    for r in d["outputs"]:
        if r["output_type"] == "stream":
            if r["name"] == "stderr":
                sys.stderr.write(r["text"])
                sys.stderr.flush()
            elif r["name"] == "stdout" and d.get("quiet"):      # recorded with QUIET: the lines that were shown
                show(r["text"], end="")
            else:                                               # hidden lines ("detail"), or a recording made before QUIET: through the quiet filter
                sys.stdout.write(r["text"])
                sys.stdout.flush()
        else:
            sys.stdout.flush()
            sys.stderr.flush()
            ip.display_pub.publish(data=r["data"], metadata=r.get("metadata") or {})


def register(ip=None, run_flag="RUN_STAGE_1", config_var="CFG"):
    """Registers the cell magic %%step <name>: run + record when the variable `run_flag` is true, replay the saved output when it is false.
    File: <CFG.results_dir>/notebook_outputs/<name>.json (CFG is read when the cell runs)."""
    if ip is None:
        from IPython import get_ipython
        ip = get_ipython()

    def step(line, cell):
        name = line.strip()
        if not name:
            raise ValueError("Usage: %%step <step name>, e.g. %%step s2_dedup")
        ns = ip.user_ns
        path = pathlib.Path(ns[config_var].results_dir) / FOLDER / f"{name}.json"
        if ns.get(run_flag):
            run_and_record(ip, cell, path)
        else:
            if not path.exists() and name in LEGACY_STEP_NAMES:    # output recorded by a run before the step renumbering of 2026-11-24
                path = path.with_name(f"{LEGACY_STEP_NAMES[name]}.json")
            replay(ip, path)

    ip.register_magic_function(step, magic_kind="cell", magic_name="step")

    global _depth
    for event, f in getattr(ip, "_deepgray_quiet_hooks", ()):    # register() run again: drop the hooks of the earlier call
        try:
            ip.events.unregister(event, f)
        except ValueError:
            pass
    ip._deepgray_quiet_hooks = [("pre_run_cell", _start_quiet), ("post_run_cell", _end_quiet)]
    for event, f in ip._deepgray_quiet_hooks:
        ip.events.register(event, f)
    if _active is None:              # the cell calling register() is already running: its post_run_cell ends the quiet output
        _depth = 0
        _start_quiet()
