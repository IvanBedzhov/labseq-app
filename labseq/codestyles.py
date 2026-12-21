"""Colour schemes for the code window that pygments does not ship (GitHub Light, VS Code Dark+)."""

from __future__ import annotations

from pygments.style import Style
from pygments.token import Comment, Keyword, Name, Number, Operator, String, Text


class GitHubLight(Style):
    name = "github-light"
    background_color = "#ffffff"
    styles = {Text: "#1f2328", Comment: "italic #6e7781", Keyword: "#cf222e", Keyword.Constant: "#0550ae",
              Name.Builtin: "#953800", Name.Function: "#8250df", Name.Class: "#953800", Name.Decorator: "#8250df",
              String: "#0a3069", Number: "#0550ae", Operator: "#cf222e", Name.Namespace: "#1f2328"}


class VSCodeDark(Style):
    name = "vscode-dark"
    background_color = "#1e1e1e"
    styles = {Text: "#d4d4d4", Name: "#9cdcfe", Comment: "#6a9955", Keyword: "#569cd6", Keyword.Namespace: "#c586c0",
              Name.Builtin: "#4ec9b0", Name.Function: "#dcdcaa", Name.Class: "#4ec9b0", Name.Decorator: "#dcdcaa",
              String: "#ce9178", Number: "#b5cea8", Operator: "#d4d4d4", Name.Namespace: "#4ec9b0"}
