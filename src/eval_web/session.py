"""Registratore di sessioni dimostrative: piu' turni, a voce o a testo, sulla stessa scena.

main.py esegue un solo comando, salva solo l'ultimo tentativo, non conserva l'audio e riscrive
sempre lo stesso render. Qui ogni tentativo ha la sua riga RunLog e i suoi file, cosi' Session
Explorer e Viewer 3D mostrano la sessione intera.

    <out>/<nome>/log.jsonl        una riga RunLog per tentativo
    <out>/<nome>/files/           render, glb e json di Blender
    <out>/<nome>/audio/t<T>.*     l'audio di ogni turno

Un turno fallito (errore di un modulo, VLM muto) non entra nel log e la scena resta quella
del turno precedente: si puo' ripetere il comando.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Callable, Optional

from ..contracts import SceneGraph
from .benchmark.batch_files import append_line
from .benchmark.runner import Pipeline, RunFailed, _run_turn
from .paths import rel_posix, self_ignored_dir

AUDIO_SUFFIXES = (".wav", ".mp3", ".m4a", ".flac", ".ogg")
QUIT_WORDS = ("fine", "esci")
_NAME = re.compile(r"[A-Za-z0-9_-]+")

Transcriber = Callable[[Path], str]
Progress = Callable[[str], None]


def _whisper(path: Path) -> str:
    from ..voice_agent.stt import transcribe      # solo con l'audio: serve il Modulo B
    return transcribe(path)


def _microphone(path: Path, seconds: float) -> Path:
    from ..voice_agent.stt import record_wav
    return record_wav(path, seconds)


class Recorder:
    """Stato di una sessione: scena corrente e numero dell'ultimo turno salvato."""

    def __init__(self, pipeline: Pipeline, out_dir: Path, name: str, verified: bool = True,
                 max_corrections: int = 2, transcribe: Transcriber = _whisper,
                 progress: Progress = print) -> None:
        if not _NAME.fullmatch(name):
            raise ValueError(f"--name {name!r}: usa solo lettere, cifre, - e _")
        self.folder = Path(out_dir) / name
        self.log_path = self.folder / "log.jsonl"
        if self.log_path.exists():
            raise ValueError(f"la sessione {name} esiste gia' ({self.folder}): scegli un altro nome")
        self_ignored_dir(Path(out_dir))
        (self.folder / "audio").mkdir(parents=True, exist_ok=True)
        self.pipeline, self.name, self.verified = pipeline, name, verified
        self.max_corrections, self.transcribe, self.progress = max_corrections, transcribe, progress
        pipeline.reset_scene(name)                    # memoria multi-turno del Modulo B pulita
        self.graph = SceneGraph(scene_id=name)
        self.turns = 0

    def run(self, command: str) -> None:
        """Esegue un turno. command: testo oppure percorso di un file audio.
        Solleva ValueError (input inutilizzabile) o RunFailed (turno non salvato)."""
        turn = self.turns + 1
        audio = None
        if command.lower().endswith(AUDIO_SUFFIXES):
            source = Path(command)
            if not source.is_file():
                raise ValueError(f"file audio non trovato: {command}")
            audio = self.folder / "audio" / f"t{turn}{source.suffix.lower()}"
            shutil.copyfile(source, audio)
            # si trascrive qui: pianificatore, VLM e log ricevono lo stesso testo
            command = self.transcribe(audio).strip()
            if not command:
                raise ValueError("nessuna parola riconosciuta nell'audio")
        self.progress(f"Turno {turn}: {command}")

        pending = self.folder / "turn.jsonl"           # entra nel log solo se il turno riesce
        pending.unlink(missing_ok=True)
        try:
            graph = _run_turn(self.pipeline, self.graph, turn, command, self.name, self.verified,
                              self.max_corrections, self.folder / "files", pending, self.progress,
                              rel_posix(audio) if audio else None)
            for line in pending.read_text(encoding="utf-8").splitlines():
                append_line(self.log_path, line)
        finally:
            pending.unlink(missing_ok=True)
        self.graph, self.turns = graph, turn


def _attempt(recorder: Recorder, command: str, progress: Progress) -> bool:
    try:
        recorder.run(command)
        return True
    except (ValueError, RunFailed) as exc:
        progress(f"Turno NON salvato: {exc}")
    except ImportError as exc:
        progress(f"Turno NON salvato: {exc}. Per la voce serve il Modulo B e "
                 "`uv run --extra voice`.")
    except Exception as exc:  # noqa: BLE001 - microfono o Whisper: la sessione deve continuare
        progress(f"Turno NON salvato: {type(exc).__name__}: {exc}")
    return False


def record_session(recorder: Recorder, inputs: list[str], mic_seconds: Optional[float] = None,
                   ask: Callable[[str], str] = input, progress: Progress = print,
                   record: Callable[[Path, float], Path] = _microphone) -> int:
    """Con `inputs` li esegue in ordine e si ferma al primo errore; altrimenti li chiede.
    -> 0 se ci sono turni salvati senza errori in riga, 2 altrimenti."""
    failed = False
    if inputs:
        for command in inputs:
            if not _attempt(recorder, command, progress):
                failed = True
                break
    else:
        hint = f"Invio = microfono per {mic_seconds:g} s" if mic_seconds else "Invio = fine"
        while True:
            try:
                command = ask(f"comando o file audio ({hint}, 'fine' per chiudere)> ")
            except (EOFError, KeyboardInterrupt):
                break
            command = command.strip().strip("\"'")       # percorsi trascinati nel terminale
            if command.lower() in QUIT_WORDS or (not command and not mic_seconds):
                break
            if not command:
                try:
                    progress("Parla ora...")
                    command = str(record(recorder.folder / "audio" / "mic.wav", mic_seconds))
                except Exception as exc:  # noqa: BLE001 - nessun microfono o libreria mancante
                    progress(f"Registrazione fallita: {type(exc).__name__}: {exc}")
                    continue
            _attempt(recorder, command, progress)
    (recorder.folder / "audio" / "mic.wav").unlink(missing_ok=True)
    if not recorder.turns:
        progress("Nessun turno salvato.")
        return 2
    progress(f"{recorder.turns} turni in {recorder.log_path}")
    progress(f'Pagine: uv run python -m src.eval_web site --runs "{recorder.folder}" --out data/session_site')
    return 2 if failed else 0
