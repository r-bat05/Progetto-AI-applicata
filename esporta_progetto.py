from pathlib import Path

CARTELLE_IGNORATE = {
    ".git", ".venv", "__pycache__", ".mypy_cache",
    ".pytest_cache", "assets_cache", "outputs", "node_modules"
}
ESTENSIONI_INCLUSE = {".py", ".toml", ".json", ".md", ".yaml", ".yml"}
FILE_SPECIFICI = {".env.example", ".gitignore"}
OUTPUT_FILE = Path("contesto_progetto.md")


def genera_albero(root: Path) -> str:
    righe = [f"{root.name}/"]
    for path in sorted(root.rglob("*")):
        if any(parte in CARTELLE_IGNORATE for parte in path.parts):
            continue
        profondita = len(path.relative_to(root).parts)
        rientro = "    " * (profondita - 1) + "├── "
        nome = f"{path.name}/" if path.is_dir() else path.name
        righe.append(f"{rientro}{nome}")
    return "\n".join(righe)


def main() -> None:
    root = Path.cwd()
    sezioni = [
        "# Struttura del Repository\n",
        "```text\n" + genera_albero(root) + "\n```\n",
        "# Contenuto dei File\n",
    ]

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path == OUTPUT_FILE or path.name == "esporta_progetto.py":
            continue
        if any(parte in CARTELLE_IGNORATE for parte in path.parts):
            continue
        if path.suffix not in ESTENSIONI_INCLUSE and path.name not in FILE_SPECIFICI:
            continue

        rel_path = path.relative_to(root).as_posix()
        linguaggio = path.suffix.lstrip(".") or "text"
        contenuto = path.read_text(encoding="utf-8", errors="replace")

        sezioni.append(f"## File: `{rel_path}`\n```{linguaggio}\n{contenuto}\n```\n")

    OUTPUT_FILE.write_text("\n".join(sezioni), encoding="utf-8")
    print(f"Creato {OUTPUT_FILE} con successo!")


if __name__ == "__main__":
    main()