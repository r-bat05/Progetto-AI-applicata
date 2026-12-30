import re
from pathlib import Path

IGNORED_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", "assets_cache", "outputs",
    "node_modules", "data", "third_party", "vendor",
    "deliverable_html", "runs", "export_contesto",
}
EXTENSIONS = {".py", ".toml", ".md", ".yaml", ".yml", ".json"}
SPECIFIC_FILES = {".env.example", ".gitignore"}
MAX_FILE_KB = 40  # salta file di dati troppo lunghi

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parent
OUT_DIR = ROOT / "export_contesto"

GROUPS = {
    "00_shared.md": lambda rel: (
        len(rel.parts) == 1
        or (rel.parts[0] == "src" and len(rel.parts) == 2)
        or rel.parts[0] == "mocks"
    ),
    "01_modulo_A_blender.md": lambda rel: rel.parts[:2] == ("src", "blender_engine"),
    "02_modulo_B_voice.md": lambda rel: rel.parts[:2] in {("src", "voice_agent"), ("src", "tests")},
    "03_modulo_C_asset.md": lambda rel: rel.parts[:2] == ("src", "asset_pipeline"),
    "04_modulo_D_eval.md": lambda rel: rel.parts[:2] == ("src", "eval_web"),
}

def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    buckets = {name: [] for name in GROUPS}

    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.resolve() == SCRIPT_PATH:
            continue
        rel = path.relative_to(ROOT)
        if any(p in IGNORED_DIRS for p in rel.parts):
            continue
        if rel.name.startswith("contesto_progetto"):
            continue
        if path.suffix.lower() not in EXTENSIONS and path.name not in SPECIFIC_FILES:
            continue

        target = next((name for name, match in GROUPS.items() if match(rel)), None)
        if not target:
            continue

        size_kb = path.stat().st_size / 1024
        if size_kb > MAX_FILE_KB:
            buckets[target].append(f"## `{rel.as_posix()}` *(omesso: {size_kb:.0f} KB)*\n")
            continue

        text = path.read_text(encoding="utf-8", errors="replace")
        lang = "text" if path.name in SPECIFIC_FILES else (path.suffix.lstrip(".").lower() or "text")
        max_bt = max((len(m) for m in re.findall(r"`+", text)), default=0)
        fence = "`" * max(3, max_bt + 1)
        buckets[target].append(f"## `{rel.as_posix()}`\n{fence}{lang}\n{text.rstrip()}\n{fence}\n")

    for name, parts in buckets.items():
        if not parts:
            continue
        content = "\n".join(parts)
        out = OUT_DIR / name
        out.write_text(content, encoding="utf-8")
        print(f"{out.relative_to(ROOT)}: {len(content.splitlines())} righe")

if __name__ == "__main__":
    main()