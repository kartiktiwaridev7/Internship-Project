"""
╔══════════════════════════════════════════════════╗
║        Matrix Operations Tool                    ║
║        Tech Stack: Python · NumPy · Tkinter      ║
╚══════════════════════════════════════════════════╝
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

# ─────────────────────────────────────────────────
#  THEME
# ─────────────────────────────────────────────────
BG_DARK     = "#0d1117"
BG_PANEL    = "#161b22"
BG_INPUT    = "#21262d"
BG_RESULT   = "#0d1117"
ACCENT      = "#58a6ff"
ACCENT2     = "#3fb950"
ACCENT3     = "#f78166"
TEXT_MAIN   = "#e6edf3"
TEXT_DIM    = "#8b949e"
TEXT_HEAD   = "#58a6ff"
BORDER      = "#30363d"
BTN_BG      = "#21262d"
BTN_HOVER   = "#30363d"
BTN_ACT     = "#388bfd"
FONT_HEAD   = ("Courier New", 18, "bold")
FONT_SUB    = ("Courier New", 11, "bold")
FONT_MONO   = ("Courier New", 11)
FONT_SMALL  = ("Courier New", 9)
FONT_RESULT = ("Courier New", 12)


# ─────────────────────────────────────────────────
#  CORE MATH  (NumPy)
# ─────────────────────────────────────────────────

def parse_matrix(raw: str) -> np.ndarray:
    """Parse 'r1c1 r1c2; r2c1 r2c2' → ndarray."""
    raw = raw.strip()
    if not raw:
        raise ValueError("Matrix input is empty.")
    rows = []
    for row_str in raw.split(";"):
        vals = row_str.strip().split()
        if not vals:
            continue
        rows.append([float(v) for v in vals])
    if not rows:
        raise ValueError("No valid rows found.")
    arr = np.array(rows)
    if arr.ndim != 2:
        raise ValueError("Could not form a 2-D matrix.")
    return arr


def mat_add(A, B):
    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: {A.shape} ≠ {B.shape}. Both matrices must have equal dimensions.")
    return np.add(A, B)


def mat_sub(A, B):
    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: {A.shape} ≠ {B.shape}. Both matrices must have equal dimensions.")
    return np.subtract(A, B)


def mat_mul(A, B):
    if A.shape[1] != B.shape[0]:
        raise ValueError(
            f"Cannot multiply: A has {A.shape[1]} columns but B has {B.shape[0]} rows.\n"
            "Columns of A must equal rows of B."
        )
    return np.matmul(A, B)


def mat_transpose(M):
    return M.T


def mat_det(M):
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"Determinant needs a square matrix. Got shape {M.shape}.")
    return np.linalg.det(M)


def mat_inverse(M):
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"Inverse needs a square matrix. Got shape {M.shape}.")
    if abs(np.linalg.det(M)) < 1e-12:
        raise ValueError("Matrix is singular (det ≈ 0) — inverse does not exist.")
    return np.linalg.inv(M)


def format_matrix(M: np.ndarray) -> str:
    lines = []
    for row in M:
        cells = "  ".join(f"{v:>10.4f}" for v in row)
        lines.append(f"│  {cells}  │")
    return "\n".join(lines)


# ─────────────────────────────────────────────────
#  WIDGETS
# ─────────────────────────────────────────────────

class MatrixInput(tk.Frame):
    """A labeled matrix text-entry with live shape preview."""

    def __init__(self, parent, label, color, **kwargs):
        super().__init__(parent, bg=BG_PANEL, **kwargs)
        self.color = color

        # Header bar
        header = tk.Frame(self, bg=color, height=3)
        header.pack(fill="x")

        inner = tk.Frame(self, bg=BG_PANEL, padx=14, pady=10)
        inner.pack(fill="both", expand=True)

        lbl = tk.Label(inner, text=label, font=FONT_SUB,
                       fg=color, bg=BG_PANEL)
        lbl.pack(anchor="w")

        hint = tk.Label(inner,
                        text="Rows separated by  ;   ·   Values by spaces",
                        font=FONT_SMALL, fg=TEXT_DIM, bg=BG_PANEL)
        hint.pack(anchor="w", pady=(0, 6))

        self.text = tk.Text(inner, height=5, font=FONT_MONO,
                            bg=BG_INPUT, fg=TEXT_MAIN,
                            insertbackground=color,
                            relief="flat", bd=0,
                            selectbackground=color,
                            selectforeground=BG_DARK,
                            wrap="none")
        self.text.pack(fill="both", expand=True)

        self.shape_lbl = tk.Label(inner, text="shape: —",
                                  font=FONT_SMALL, fg=TEXT_DIM, bg=BG_PANEL)
        self.shape_lbl.pack(anchor="e", pady=(4, 0))

        self.text.bind("<KeyRelease>", self._on_key)

    def _on_key(self, _event=None):
        raw = self.get_raw()
        try:
            m = parse_matrix(raw)
            self.shape_lbl.config(text=f"shape: {m.shape[0]} × {m.shape[1]}", fg=ACCENT2)
        except Exception:
            self.shape_lbl.config(text="shape: —", fg=TEXT_DIM)

    def get_raw(self) -> str:
        return self.text.get("1.0", "end").strip()

    def get_matrix(self) -> np.ndarray:
        return parse_matrix(self.get_raw())

    def set_example(self, text: str):
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        self._on_key()


class OpButton(tk.Button):
    def __init__(self, parent, text, command, **kwargs):
        super().__init__(
            parent,
            text=text,
            command=command,
            font=FONT_MONO,
            bg=BTN_BG,
            fg=TEXT_MAIN,
            activebackground=BTN_ACT,
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=12,
            pady=8,
            **kwargs,
        )
        self.bind("<Enter>", lambda e: self.config(bg=BTN_HOVER))
        self.bind("<Leave>", lambda e: self.config(bg=BTN_BG))


class ResultPanel(tk.Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=BG_PANEL, **kwargs)

        header = tk.Frame(self, bg=ACCENT, height=3)
        header.pack(fill="x")

        inner = tk.Frame(self, bg=BG_PANEL, padx=14, pady=10)
        inner.pack(fill="both", expand=True)

        self.title_lbl = tk.Label(inner, text="RESULT",
                                   font=FONT_SUB, fg=ACCENT, bg=BG_PANEL)
        self.title_lbl.pack(anchor="w")

        self.text = tk.Text(inner, font=FONT_RESULT,
                            bg=BG_RESULT, fg=ACCENT2,
                            relief="flat", bd=0,
                            state="disabled",
                            selectbackground=ACCENT,
                            selectforeground=BG_DARK,
                            wrap="none")
        self.text.pack(fill="both", expand=True, pady=(6, 0))

        scroll = tk.Scrollbar(inner, command=self.text.yview,
                              bg=BG_PANEL, troughcolor=BG_INPUT,
                              relief="flat")
        self.text.config(yscrollcommand=scroll.set)

    def show(self, title: str, content: str, color=ACCENT2):
        self.title_lbl.config(text=title, fg=color)
        self.text.config(state="normal", fg=color)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", content)
        self.text.config(state="disabled")

    def error(self, msg: str):
        self.show("⚠  ERROR", msg, color=ACCENT3)


# ─────────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────────

class MatrixApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Matrix Operations Tool")
        self.configure(bg=BG_DARK)
        self.resizable(True, True)
        self.minsize(860, 640)

        self._build_ui()
        self._load_examples()

        # Center on screen
        self.update_idletasks()
        w, h = 980, 720
        x = (self.winfo_screenwidth() - w) // 2
        y = (self.winfo_screenheight() - h) // 2
        self.geometry(f"{w}x{h}+{x}+{y}")

    # ── UI Construction ──────────────────────────

    def _build_ui(self):
        # ── Title bar
        title_bar = tk.Frame(self, bg=BG_DARK, pady=18)
        title_bar.pack(fill="x", padx=24)

        tk.Label(title_bar, text="⬡  MATRIX OPERATIONS TOOL",
                 font=FONT_HEAD, fg=ACCENT, bg=BG_DARK).pack(side="left")

        tk.Label(title_bar, text="NumPy · Tkinter · Python",
                 font=FONT_SMALL, fg=TEXT_DIM, bg=BG_DARK).pack(side="right", anchor="s", pady=4)

        # ── Separator
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")

        # ── Main content area
        content = tk.Frame(self, bg=BG_DARK)
        content.pack(fill="both", expand=True, padx=20, pady=16)
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(1, weight=1)

        # ── Matrix Inputs (top row)
        self.input_A = MatrixInput(content, "MATRIX  A", ACCENT)
        self.input_A.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 12))

        self.input_B = MatrixInput(content, "MATRIX  B", "#d2a8ff")
        self.input_B.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=(0, 12))

        # ── Operations panel (bottom-left)
        ops_frame = tk.Frame(content, bg=BG_PANEL)
        ops_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 8))

        tk.Frame(ops_frame, bg=ACCENT3, height=3).pack(fill="x")
        ops_inner = tk.Frame(ops_frame, bg=BG_PANEL, padx=14, pady=12)
        ops_inner.pack(fill="both", expand=True)

        tk.Label(ops_inner, text="OPERATIONS", font=FONT_SUB,
                 fg=ACCENT3, bg=BG_PANEL).pack(anchor="w", pady=(0, 10))

        operations = [
            ("➕  A + B  (Addition)",       self._op_add),
            ("➖  A − B  (Subtraction)",     self._op_sub),
            ("✖   A × B  (Multiplication)", self._op_mul),
            ("↩  Transpose A",              self._op_trans_a),
            ("↩  Transpose B",              self._op_trans_b),
            ("◈  Determinant  A",           self._op_det_a),
            ("◈  Determinant  B",           self._op_det_b),
            ("⁻¹  Inverse  A",              self._op_inv_a),
            ("⁻¹  Inverse  B",              self._op_inv_b),
        ]

        for label, cmd in operations:
            btn = OpButton(ops_inner, label, cmd)
            btn.pack(fill="x", pady=3)

        # Divider
        tk.Frame(ops_inner, bg=BORDER, height=1).pack(fill="x", pady=10)

        # Clear / Example buttons
        row = tk.Frame(ops_inner, bg=BG_PANEL)
        row.pack(fill="x")
        OpButton(row, "⟳  Load Examples", self._load_examples).pack(side="left", expand=True, fill="x", padx=(0, 4))
        OpButton(row, "✕  Clear All",      self._clear_all   ).pack(side="left", expand=True, fill="x", padx=(4, 0))

        # ── Result panel (bottom-right)
        self.result = ResultPanel(content)
        self.result.grid(row=1, column=1, sticky="nsew", padx=(8, 0))

        # ── Status bar
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        self.status = tk.Label(self, text="Ready  ·  Enter matrices and choose an operation.",
                               font=FONT_SMALL, fg=TEXT_DIM, bg=BG_DARK, anchor="w", padx=22, pady=6)
        self.status.pack(fill="x")

    # ── Helpers ──────────────────────────────────

    def _status(self, msg: str):
        self.status.config(text=msg)

    def _get_A(self):
        return self.input_A.get_matrix()

    def _get_B(self):
        return self.input_B.get_matrix()

    def _show_matrix_result(self, title: str, M: np.ndarray):
        h, w = M.shape
        header = f"  Shape: {h} × {w}\n\n"
        self.result.show(f"✔  {title}", header + format_matrix(M))
        self._status(f"Done — {title}  →  {h}×{w} matrix")

    def _show_scalar_result(self, title: str, val: float):
        content = f"\n  {val:.8f}\n\n  ≈  {val:.4f}"
        self.result.show(f"✔  {title}", content, color=ACCENT)
        self._status(f"Done — {title}")

    def _run(self, fn):
        try:
            fn()
        except ValueError as e:
            self.result.error(str(e))
            self._status("Error — see result panel.")
        except Exception as e:
            self.result.error(f"Unexpected error:\n{e}")
            self._status("Unexpected error.")

    # ── Operations ───────────────────────────────

    def _op_add(self):
        def _():
            R = mat_add(self._get_A(), self._get_B())
            self._show_matrix_result("A  +  B", R)
        self._run(_)

    def _op_sub(self):
        def _():
            R = mat_sub(self._get_A(), self._get_B())
            self._show_matrix_result("A  −  B", R)
        self._run(_)

    def _op_mul(self):
        def _():
            R = mat_mul(self._get_A(), self._get_B())
            self._show_matrix_result("A  ×  B", R)
        self._run(_)

    def _op_trans_a(self):
        def _():
            R = mat_transpose(self._get_A())
            self._show_matrix_result("Transpose of A", R)
        self._run(_)

    def _op_trans_b(self):
        def _():
            R = mat_transpose(self._get_B())
            self._show_matrix_result("Transpose of B", R)
        self._run(_)

    def _op_det_a(self):
        def _():
            v = mat_det(self._get_A())
            self._show_scalar_result("det(A)", v)
        self._run(_)

    def _op_det_b(self):
        def _():
            v = mat_det(self._get_B())
            self._show_scalar_result("det(B)", v)
        self._run(_)

    def _op_inv_a(self):
        def _():
            R = mat_inverse(self._get_A())
            self._show_matrix_result("A⁻¹  (Inverse of A)", R)
        self._run(_)

    def _op_inv_b(self):
        def _():
            R = mat_inverse(self._get_B())
            self._show_matrix_result("B⁻¹  (Inverse of B)", R)
        self._run(_)

    # ── Utility ──────────────────────────────────

    def _load_examples(self):
        self.input_A.set_example("1 2 3; 4 5 6; 7 8 9")
        self.input_B.set_example("9 8 7; 6 5 4; 3 2 1")
        self.result.show("READY",
            "  Example matrices loaded!\n\n"
            "  Matrix A:\n"
            "  │  1  2  3 │\n"
            "  │  4  5  6 │\n"
            "  │  7  8  9 │\n\n"
            "  Matrix B:\n"
            "  │  9  8  7 │\n"
            "  │  6  5  4 │\n"
            "  │  3  2  1 │\n\n"
            "  ─────────────────────────────\n"
            "  Pick any operation on the left →",
            color=TEXT_DIM,
        )
        self._status("Example matrices loaded. Choose an operation.")

    def _clear_all(self):
        for inp in (self.input_A, self.input_B):
            inp.text.delete("1.0", "end")
            inp.shape_lbl.config(text="shape: —", fg=TEXT_DIM)
        self.result.show("CLEARED", "  Matrices cleared. Enter new values.", color=TEXT_DIM)
        self._status("Cleared.")


# ─────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────

if __name__ == "__main__":
    app = MatrixApp()
    app.mainloop()