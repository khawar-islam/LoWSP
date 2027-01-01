"""
Restricted Python execution for Astra.  Astra writes real code; the code runs locally on the real model tensors.

Isolation (best-effort, defence in depth):
  * AST validation: whitelisted imports only; no file/OS/network/introspection names; no dunder / underscore attribute access;
    no gradient machinery (backward, autograd, optim, requires_grad, grad, hooks) -> no training, no activation steering.
  * Namespace exposes only `SafeTK` (a whitelist proxy of WSPToolkit) - never the model object, the data files,
    the evaluation partition, other conditions' directories or the API key.
  * evaluate() is NOT callable from sandboxed code; it is a separate, budgeted driver tool.
"""
from __future__ import annotations

import ast
import builtins as _b
import contextlib
import io
import math
import signal
import traceback

import numpy as np
import torch

ALLOWED_IMPORTS = {"math", "numpy", "torch", "json", "itertools", "functools", "collections", "statistics", "scipy", "sklearn", "heapq", "random"}
FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "dir", "getattr", "setattr",
    "delattr", "hasattr", "memoryview", "exit", "quit", "help", "os", "sys", "subprocess", "shutil", "pathlib", "importlib", "builtins",
    "ctypes", "socket", "pickle", "io", "requests", "urllib", "final_eval_private", "harness_eval", "_eval_ids", "man",
}
FORBIDDEN_ATTRS = {
    "load", "save", "loads", "dump", "dumps", "fromfile", "tofile", "memmap", "read", "write", "read_text", "write_text", "open",
    "system", "popen", "remove", "unlink", "rmtree", "environ", "listdir", "walk", "getenv", "load_state_dict", "state_dict",
    "backward", "autograd", "grad", "requires_grad", "requires_grad_", "optim", "enable_grad", "set_grad_enabled", "register_hook",
    "register_forward_hook", "register_forward_pre_hook", "register_full_backward_hook", "register_buffer", "register_parameter",
    "model", "bundle", "adapter", "state_path", "state_dir", "part_dir", "features_root", "pristine_cache_dir", "criteria_path",
    "man", "ids", "samples", "orig", "log_internal", "harness_eval", "final_eval_private",
    "set_data", "data_ptr", "share_memory_", "genfromtxt", "loadtxt", "savetxt", "savez", "savez_compressed", "fromstring", "hub", "loadmat", "savemat", "jit",
    "anonymize_discovery", "include_per_dataset_metrics",
}
SAFE_BUILTINS = {n: getattr(_b, n) for n in (
    "abs all any bool dict enumerate float int len list map filter max min print range reversed round set slice sorted str sum tuple zip "
    "isinstance divmod pow repr Exception ValueError RuntimeError KeyError IndexError TypeError StopIteration NotImplementedError "
    "True False None ArithmeticError AssertionError ZeroDivisionError type object super property staticmethod classmethod format chr ord hash id iter next callable bytes complex frozenset"
).split() if hasattr(_b, n)}
SAFE_BUILTINS["__build_class__"] = _b.__build_class__
SAFE_BUILTINS["__name__"] = "astra_sandbox"


class SandboxViolation(Exception):
    pass


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise SandboxViolation(f"import of '{name}' is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})")
    return _b.__import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS["__import__"] = _safe_import


def validate(code: str):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise SandboxViolation(f"import '{a.name}' not allowed")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                raise SandboxViolation(f"import from '{node.module}' not allowed")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                raise SandboxViolation(f"name '{node.id}' is not allowed")
            if node.id.startswith("__"):
                raise SandboxViolation("dunder names are not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxViolation(f"attribute '{node.attr}' is not allowed (underscore)")
            if node.attr in FORBIDDEN_ATTRS or node.attr in FORBIDDEN_NAMES:
                raise SandboxViolation(f"attribute '{node.attr}' is not allowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if v.startswith("__") or "llm_key" in v or "partitions" in v or v.endswith((".pt", ".pkl", ".json", ".npz", ".csv")):
                raise SandboxViolation("file-like / private string constant is not allowed")
    return tree


# ------------------------------------------------------------------------------------------------
class SafeEdit:
    """Whitelisted view of EditSession: edit primitives only (no direct parameter handles)."""

    def __init__(self, es):
        self._es = es

    def rank1(self, name, u, v, alpha=1.0, note=""):
        return _slim(self._es.rank1(name, u, v, alpha, note))

    def scale_rows(self, name, rows, factor, note=""):
        return _slim(self._es.scale_rows(name, rows, factor, note))

    def add_delta(self, name, delta, note=""):
        return _slim(self._es.add_delta(name, delta, note))

    def summary(self):
        return self._es.summary()

    def verify(self):
        return self._es.verify()

    def restore(self):
        return self._es.restore()


def _slim(rec: dict) -> dict:
    keep = ("param", "rel_change_this_op", "cumulative_rel_change", "n_entries_changed", "frac_of_tensor_changed", "frac_of_model_params_changed", "rounding_loss_frac")
    return {k: rec[k] for k in keep if k in rec}


class SafeTK:
    """What sandboxed code sees as `tk`."""

    def __init__(self, tk):
        self._tk = tk
        self.edit = SafeEdit(tk.edit)
        self.n_layers = tk.n_layers
        self.hidden_size = getattr(tk, "hidden_size", 4096)
        self.is_moe = bool(getattr(tk.adapter, "is_moe", False)) if getattr(tk, "adapter", None) is not None else False
        self.is_hybrid_attention = bool(getattr(tk.adapter, "is_hybrid_attention", False)) if getattr(tk, "adapter", None) is not None else False
        self.allowed_params = [p["param"] for p in tk.list_params()]

    def list_params(self, layer=None, pattern=None):
        return self._tk.list_params(layer, pattern)

    def stats(self, name, svd_k=8):
        return self._tk.stats(name, svd_k)

    def slice(self, name, r0, r1, c0, c1, e0=None, e1=None):
        return self._tk.slice(name, r0, r1, c0, c1, e0=e0, e1=e1)

    def get_weight(self, name, dtype="float32"):
        return self._tk.get_weight(name, dtype)

    def write_alignment(self, direction, layers=None, topk=5):
        return self._tk.write_alignment(direction, layers, topk)

    def capture(self, qids, layers, parts=("resid", "attn", "mlp"), pos=-1):
        return self._tk.capture(list(qids), layers, parts, pos)

    def next_token_stats(self, qids):
        return self._tk.next_token_stats(list(qids))

    def calibration_examples(self):
        return self._tk.calibration_examples_cached()

    def calls_used(self):
        return self._tk.calls_used()


class Sandbox:
    def __init__(self, tk, extra: dict | None = None, max_out_chars: int = 5000, exec_timeout_s: int = 900):
        self.tk = tk
        self.max_out = max_out_chars
        self.timeout = exec_timeout_s
        self.ns = {"__builtins__": SAFE_BUILTINS, "tk": SafeTK(tk), "np": np, "torch": torch, "math": math}
        if extra:
            self.ns.update(extra)

    def run(self, code: str) -> dict:
        buf = io.StringIO()
        status, err = "ok", None

        def _alarm(signum, frame):
            raise TimeoutError(f"sandbox exec exceeded {self.timeout}s")
        old = signal.signal(signal.SIGALRM, _alarm)
        try:
            tree = validate(code)
            signal.alarm(self.timeout)
            with contextlib.redirect_stdout(buf), torch.no_grad():
                exec(compile(tree, "<astra>", "exec"), self.ns)
        except SandboxViolation as e:
            status, err = "violation", str(e)
        except BaseException as e:  # noqa: BLE001
            status, err = "error", "".join(traceback.format_exception_only(type(e), e)).strip()
            tb = traceback.format_exc().splitlines()
            err += "\n" + "\n".join(l for l in tb[-6:] if "<astra>" in l)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        out = buf.getvalue()
        trunc = len(out) > self.max_out
        if trunc:
            out = out[: self.max_out] + f"\n...[truncated {len(buf.getvalue()) - self.max_out} chars]"
        return {"status": status, "stdout": out, "error": err, "truncated": trunc}

    def run_final_program(self, code: str) -> dict:
        """Execute final program: must define edit(tk). Applied by the harness on a pristine model."""
        r = self.run(code)
        if r["status"] != "ok":
            return r
        fn = self.ns.get("edit")
        if not callable(fn):
            return {"status": "error", "stdout": r["stdout"], "error": "final program must define edit(tk)", "truncated": False}
        buf = io.StringIO()
        try:
            signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeoutError("final edit() timeout")))
            signal.alarm(self.timeout)
            with contextlib.redirect_stdout(buf), torch.no_grad():
                fn(self.ns["tk"])
            return {"status": "ok", "stdout": buf.getvalue()[: self.max_out], "error": None, "truncated": False}
        except BaseException as e:  # noqa: BLE001
            return {"status": "error", "stdout": buf.getvalue()[: self.max_out], "error": repr(e), "truncated": False}
        finally:
            signal.alarm(0)
