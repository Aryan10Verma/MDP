"""Restricted mathematical expression parser.

User input is never passed to eval/exec or to sympy.parse_expr (which uses eval).
A small recursive-descent parser builds an AST from an explicit allowlist of
numbers, variables, constants, operators and functions. The AST is then
rendered three ways:

* LaTeX for the live preview,
* a muParser string for deal.II's FunctionParser / ParsedFunction,
* a numpy-callable for the Python stub solver and for validation sampling.

Supported syntax: + - * / ^ (or **), parentheses, implicit multiplication
("2x", "πx", "100 sin(πx)sin(πy)", "(x+1)(y+1)"), numbers in decimal or
scientific notation, constants pi / π, and the functions in FUNCTIONS.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

FUNCTIONS = {
    # name: (numpy implementation, muParser name, LaTeX command)
    "sin": (np.sin, "sin", r"\sin"),
    "cos": (np.cos, "cos", r"\cos"),
    "tan": (np.tan, "tan", r"\tan"),
    "asin": (np.arcsin, "asin", r"\arcsin"),
    "acos": (np.arccos, "acos", r"\arccos"),
    "atan": (np.arctan, "atan", r"\arctan"),
    "sinh": (np.sinh, "sinh", r"\sinh"),
    "cosh": (np.cosh, "cosh", r"\cosh"),
    "tanh": (np.tanh, "tanh", r"\tanh"),
    "exp": (np.exp, "exp", r"\exp"),
    "log": (np.log, "ln", r"\ln"),
    "ln": (np.log, "ln", r"\ln"),
    "sqrt": (np.sqrt, "sqrt", r"\sqrt"),
    "abs": (np.abs, "abs", r"\operatorname{abs}"),
}
CONSTANTS = {"pi": math.pi, "π": math.pi}
FUNCTION_HELP = ", ".join(sorted(k for k in FUNCTIONS if k != "ln")) + ", ln"


class ExpressionError(ValueError):
    pass


# ---------------------------------------------------------------- tokenizer
_TOKEN_RE = re.compile(r"""
    (?P<num>(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?)
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*|π)
  | (?P<op>\*\*|[+\-*/^(),·×])
  | (?P<ws>\s+)
""", re.VERBOSE)


@dataclass
class Tok:
    kind: str
    text: str
    pos: int


def _tokenize(src: str, variables: tuple[str, ...]) -> list[Tok]:
    toks: list[Tok] = []
    i = 0
    while i < len(src):
        m = _TOKEN_RE.match(src, i)
        if not m:
            raise ExpressionError(f"Unexpected character '{src[i]}' at position {i + 1}.")
        kind = m.lastgroup
        text = m.group()
        if kind == "name":
            toks.extend(_split_name(text, i, variables))
        elif kind == "op":
            text = {"**": "^", "·": "*", "×": "*"}.get(text, text)
            toks.append(Tok("op", text, i))
        elif kind == "num":
            toks.append(Tok("num", text, i))
        i = m.end()
    return toks


def _split_name(text: str, pos: int, variables: tuple[str, ...]) -> list[Tok]:
    if text in FUNCTIONS or text in CONSTANTS or text in variables:
        return [Tok("name", text, pos)]
    # Allow implicit products of single-letter symbols such as "xy" or "pix".
    out, j = [], 0
    while j < len(text):
        for cand in ("pi", text[j]):
            if text.startswith(cand, j) and (cand in variables or cand in CONSTANTS):
                out.append(Tok("name", cand, pos + j))
                j += len(cand)
                break
        else:
            allowed = ", ".join(variables) if variables else "none"
            raise ExpressionError(
                f"Unknown name '{text}'. Allowed variables: {allowed}; constants: pi (π); "
                f"functions: {FUNCTION_HELP}.")
    return out


# ---------------------------------------------------------------- AST
@dataclass
class Node:
    kind: str                     # num | var | const | neg | bin | call
    value: object = None
    children: list["Node"] = field(default_factory=list)


class _Parser:
    def __init__(self, toks: list[Tok]):
        self.toks = toks
        self.i = 0

    def peek(self) -> Tok | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self, text: str | None = None) -> Tok:
        t = self.peek()
        if t is None:
            raise ExpressionError("Expression ended unexpectedly.")
        if text is not None and t.text != text:
            raise ExpressionError(f"Expected '{text}' at position {t.pos + 1}, found '{t.text}'.")
        self.i += 1
        return t

    def parse(self) -> Node:
        if not self.toks:
            raise ExpressionError("Expression is empty.")
        node = self.expr()
        if self.peek() is not None:
            t = self.peek()
            raise ExpressionError(f"Unexpected '{t.text}' at position {t.pos + 1}.")
        return node

    def expr(self) -> Node:
        node = self.term()
        while (t := self.peek()) and t.text in "+-" and t.kind == "op":
            self.take()
            node = Node("bin", t.text, [node, self.term()])
        return node

    def _starts_atom(self, t: Tok | None) -> bool:
        return t is not None and (t.kind in ("num", "name") or t.text == "(")

    def term(self) -> Node:
        node = self.unary()
        while True:
            t = self.peek()
            if t and t.kind == "op" and t.text in "*/":
                self.take()
                node = Node("bin", t.text, [node, self.unary()])
            elif self._starts_atom(t):            # implicit multiplication
                node = Node("bin", "*", [node, self.power()])
            else:
                return node

    def unary(self) -> Node:
        t = self.peek()
        if t and t.kind == "op" and t.text in "+-":
            self.take()
            inner = self.unary()
            return Node("neg", None, [inner]) if t.text == "-" else inner
        return self.power()

    def power(self) -> Node:
        base = self.atom()
        t = self.peek()
        if t and t.text == "^":
            self.take()
            return Node("bin", "^", [base, self.unary()])
        return base

    def atom(self) -> Node:
        t = self.take()
        if t.kind == "num":
            return Node("num", float(t.text))
        if t.text == "(":
            node = self.expr()
            self.take(")")
            return node
        if t.kind == "name":
            if t.text in FUNCTIONS:
                if not (self.peek() and self.peek().text == "("):
                    raise ExpressionError(f"Function '{t.text}' must be followed by '(' — e.g. {t.text}(x).")
                self.take("(")
                arg = self.expr()
                if self.peek() and self.peek().text == ",":
                    raise ExpressionError(f"Function '{t.text}' takes exactly one argument.")
                self.take(")")
                return Node("call", t.text, [arg])
            if t.text in CONSTANTS:
                return Node("const", "pi")
            return Node("var", t.text)
        raise ExpressionError(f"Unexpected '{t.text}' at position {t.pos + 1}.")


# ---------------------------------------------------------------- renderers
_PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}


def _muparser(n: Node) -> str:
    if n.kind == "num":
        v = float(n.value)
        return str(int(v)) if v.is_integer() and abs(v) < 1e15 else repr(v)
    if n.kind == "var":
        return str(n.value)
    if n.kind == "const":
        return "pi"
    if n.kind == "neg":
        c = n.children[0]
        inner = _muparser(c)
        # Always parenthesize compound operands: muParser's precedence of unary
        # minus relative to ^ differs between versions.
        return f"(-{inner})" if c.kind in ("num", "var", "const", "call") else f"(-({inner}))"
    if n.kind == "call":
        return f"{FUNCTIONS[n.value][1]}({_muparser(n.children[0])})"
    op = n.value
    a, b = n.children
    left = _wrap(a, _PREC[op] + (1 if op == "^" else 0))
    right = _wrap(b, _PREC[op] + (0 if op == "^" else (1 if op in "-/" else 0)))
    return f"{left}{op}{right}" if op == "^" else f"{left} {op} {right}" if op in "+-" else f"{left}{op}{right}"


def _wrap(n: Node, min_prec: int) -> str:
    s = _muparser(n)
    if n.kind == "bin" and _PREC[n.value] < min_prec:
        return f"({s})"
    return s


def _latex(n: Node, parent_prec: int = 0) -> str:
    if n.kind == "num":
        v = n.value
        if float(v).is_integer() and abs(v) < 1e7:
            return str(int(v))
        s = f"{v:.6g}"
        if "e" in s:
            m, e = s.split("e")
            return rf"{m}\times 10^{{{int(e)}}}"
        return s
    if n.kind == "var":
        return str(n.value)
    if n.kind == "const":
        return r"\pi"
    if n.kind == "neg":
        return "-" + _latex(n.children[0], 3)
    if n.kind == "call":
        inner = _latex(n.children[0])
        name = n.value
        if name == "sqrt":
            return rf"\sqrt{{{inner}}}"
        if name == "abs":
            return rf"\left|{inner}\right|"
        if name == "exp":
            return rf"e^{{{inner}}}"
        return rf"{FUNCTIONS[name][2]}\left({inner}\right)"
    op = n.value
    a, b = n.children
    if op == "/":
        s = rf"\frac{{{_latex(a)}}}{{{_latex(b)}}}"
    elif op == "^":
        s = rf"{{{_latex(a, 4)}}}^{{{_latex(b)}}}"
    elif op == "*":
        la, lb = _latex(a, 2), _latex(b, 2)
        sep = r" \cdot " if (b.kind == "num" or (lb and lb[0].isdigit())) else r"\,"
        s = la + sep + lb
    else:
        s = f"{_latex(a, 1)} {op} {_latex(b, 2 if op == '-' else 1)}"
    return rf"\left({s}\right)" if _PREC[op] < parent_prec else s


def _evaluate(n: Node, env: dict):
    if n.kind == "num":
        return n.value
    if n.kind == "var":
        return env[n.value]
    if n.kind == "const":
        return math.pi
    if n.kind == "neg":
        return -_evaluate(n.children[0], env)
    if n.kind == "call":
        return FUNCTIONS[n.value][0](_evaluate(n.children[0], env))
    a, b = (_evaluate(c, env) for c in n.children)
    return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
            "/": lambda: a / b, "^": lambda: np.power(a, b)}[n.value]()


def _vars_used(n: Node, acc: set) -> set:
    if n.kind == "var":
        acc.add(n.value)
    for c in n.children:
        _vars_used(c, acc)
    return acc


# ---------------------------------------------------------------- public API
@dataclass
class ParsedExpression:
    source: str
    ast: Node
    variables: tuple[str, ...]

    @property
    def latex(self) -> str:
        return _latex(self.ast)

    @property
    def muparser(self) -> str:
        return _muparser(self.ast)

    @property
    def used_variables(self) -> set[str]:
        return _vars_used(self.ast, set())

    @property
    def is_constant(self) -> bool:
        return not self.used_variables

    def __call__(self, **env):
        """Evaluate with numpy arrays or scalars; returns an array broadcast to inputs."""
        with np.errstate(all="ignore"):
            val = _evaluate(self.ast, env)
        shape = np.broadcast(*[np.asarray(v) for v in env.values()]).shape if env else ()
        return np.broadcast_to(np.asarray(val, dtype=float), shape).copy() if shape else float(val)

    def constant_value(self) -> float:
        return float(_evaluate(self.ast, {}))


def parse(src: str, variables: tuple[str, ...] = ("x", "y")) -> ParsedExpression:
    if src is None or not str(src).strip():
        raise ExpressionError("Expression is empty.")
    if len(src) > 500:
        raise ExpressionError("Expression is too long (max 500 characters).")
    toks = _tokenize(str(src).strip(), variables)
    ast = _Parser(toks).parse()
    return ParsedExpression(str(src).strip(), ast, variables)


def scaled_muparser(expr: ParsedExpression, scale: float, offset: float) -> str:
    """muParser string for value_SI = scale * expr + offset (exact for unit conversion)."""
    s = expr.muparser
    if scale != 1.0:
        s = f"{scale!r}*({s})"
    if offset != 0.0:
        s = f"{s} + {offset!r}"
    return s


def sample_check(expr: ParsedExpression, domain: tuple[float, float, float, float],
                 t_values: tuple[float, ...] = (0.0,), n: int = 21) -> str | None:
    """Evaluate on a sample grid of the domain; return an error message if non-finite."""
    x0, y0, lx, ly = domain
    xs, ys = np.meshgrid(np.linspace(x0, x0 + lx, n), np.linspace(y0, y0 + ly, n))
    for t in t_values:
        env = {"x": xs, "y": ys}
        if "t" in expr.variables:
            env["t"] = np.full_like(xs, t)
        vals = expr(**env)
        bad = ~np.isfinite(vals)
        if bad.any():
            i = np.argwhere(bad)[0]
            return (f"Expression is undefined or infinite inside the domain "
                    f"(e.g. at x={xs[tuple(i)]:.4g} m, y={ys[tuple(i)]:.4g} m"
                    + (f", t={t:.4g} s" if "t" in expr.variables else "") + ").")
    return None
