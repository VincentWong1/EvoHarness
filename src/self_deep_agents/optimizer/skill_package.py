"""Skill-package loader: collapses a skills/<name>/ package directory into a
single inlined string suitable for `pm.set_inline("system", text)` injection.

A skill package layout (Anthropic Skill spec):

    skills/inventory_patrol/
    ├── SKILL.md                     # entrypoint (frontmatter + body)
    ├── references/                  # field maps, dedup rules, templates
    │   └── *.md
    ├── examples/                    # worked happy-path / edge cases
    │   └── *.md
    └── troubleshooting/             # CLI errors, boundary values
        └── *.md

The harness `PromptManager` expects a *single string* system prompt — it does
NOT walk relative-link references at runtime (the openclaw runtime does, but
this codebase's harness is a stand-in). So before the runner injects v2, we
flatten the package into one string with all sub-files inlined under section
headers that match the link names in SKILL.md.

Why concat rather than per-case dynamic inlining:
- Matches the user-confirmed "Slim SKILL.md + 全部子文件 inline 拼接" choice.
- Keeps the single-string contract that `pm.set_inline` and the router's
  `get_skill_text` both rely on — no API changes downstream.
- The trade-off (longer prompt → potentially higher decode latency) is
  observable through `wall_ms` in `training_metric` — if v2 regresses on
  latency, the metric will catch it; v2 may still win overall via higher
  recall/accuracy on hard samples.
"""

from __future__ import annotations

from pathlib import Path

SUBDIR_ORDER: tuple[str, ...] = ("references", "examples", "troubleshooting")


def is_skill_package(path: Path) -> bool:
    """True if `path` is a directory containing a SKILL.md or skill.md entry."""
    if not path.is_dir():
        return False
    return (path / "SKILL.md").exists() or (path / "skill.md").exists()


def _entry_path(pkg_dir: Path) -> Path:
    """Return the SKILL.md / skill.md entry inside a package dir."""
    for name in ("SKILL.md", "skill.md"):
        p = pkg_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no SKILL.md or skill.md inside {pkg_dir}")


def load_skill_package(pkg_dir: Path) -> str:
    """Read a skill package and return the inlined text.

    Order: SKILL.md body first, then each subdir in SUBDIR_ORDER (references →
    examples → troubleshooting), files within a subdir sorted by filename for
    deterministic output (otherwise small filesystem-order differences would
    perturb the LLM input across runs).

    Each sub-file is wrapped with a header marker so the LLM (and humans
    inspecting traces) can see the boundary:

        ## [references/napos-cli-fields.md]
        <file body>

    Frontmatter on SKILL.md is preserved verbatim (the router parses it).
    Sub-files are not expected to have frontmatter; if they do, it's left
    in place (the LLM will see it as content, which is fine — no parser
    downstream of injection cares).
    """
    pkg_dir = Path(pkg_dir)
    if not is_skill_package(pkg_dir):
        raise ValueError(f"{pkg_dir} is not a skill package")

    parts: list[str] = [_entry_path(pkg_dir).read_text(encoding="utf-8").rstrip()]

    for subdir_name in SUBDIR_ORDER:
        subdir = pkg_dir / subdir_name
        if not subdir.is_dir():
            continue
        files = sorted(p for p in subdir.iterdir() if p.is_file() and p.suffix == ".md")
        for f in files:
            rel = f.relative_to(pkg_dir).as_posix()
            body = f.read_text(encoding="utf-8").rstrip()
            parts.append(f"\n\n## [{rel}]\n\n{body}")

    return "\n".join(parts) + "\n"


def load_skill_text(path: Path) -> str:
    """Polymorphic loader: file → read; directory → load_skill_package.

    Lets callers pass either a flat .md or a package dir without branching.
    """
    path = Path(path)
    if path.is_dir():
        return load_skill_package(path)
    return path.read_text(encoding="utf-8")
