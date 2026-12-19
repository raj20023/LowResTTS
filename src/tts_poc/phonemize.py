"""Phonemizer wrapper using espeak-ng (GPL-3.0-or-later) via Piper or CLI.

Note: espeak-ng is an external GPL-3.0 tool invoked via subprocess (or via
piper-tts). See LICENSES.md for commercial compliance guidance.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class PhonemeResult:
    text: str
    phonemes: str
    backend: str
    language: str


def find_espeak_ng() -> str | None:
    """Return path to espeak-ng binary if available on PATH or common install dirs."""
    found = shutil.which("espeak-ng")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\eSpeak NG\espeak-ng.exe",
        "/usr/bin/espeak-ng",
        "/usr/local/bin/espeak-ng",
    ):
        from pathlib import Path

        if Path(candidate).exists():
            return candidate
    return None


def phonemize_text(
    text: str,
    language: str = "en-us",
    backend: str = "espeak-ng",
    fallback_to_chars: bool = False,
) -> PhonemeResult:
    """Convert normalized text to IPA phonemes.

    Tries:
      1. `piper.phonemize_espeak` (bundled espeak-ng inside piper-tts)
      2. `espeak-ng` CLI binary (`--ipa -q -v <lang>`)
      3. Character fallback only if explicitly allowed (`fallback_to_chars=True`)
    """
    clean = text.strip()
    if not clean:
        return PhonemeResult(text=text, phonemes="", backend=backend, language=language)

    if backend == "espeak-ng":
        # Option 1: piper-tts bundled espeak-ng phonemizer
        try:
            from piper.phonemize_espeak import EspeakPhonemizer

            phonemizer = EspeakPhonemizer()
            sentences = phonemizer.phonemize(language, clean)
            ipa = " ".join("".join(sent) for sent in sentences).strip()
            return PhonemeResult(
                text=clean,
                phonemes=ipa,
                backend="piper.phonemize_espeak",
                language=language,
            )
        except Exception:
            pass

        # Option 2: system espeak-ng CLI
        exe = find_espeak_ng()
        if exe:
            proc = subprocess.run(
                [exe, "--ipa", "-q", "-v", language, clean],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                ipa = " ".join(proc.stdout.strip().splitlines())
                return PhonemeResult(
                    text=clean,
                    phonemes=ipa,
                    backend="espeak-ng-cli",
                    language=language,
                )

    if fallback_to_chars:
        return PhonemeResult(
            text=clean,
            phonemes=clean,
            backend="char-fallback",
            language=language,
        )

    raise RuntimeError(
        "espeak-ng phonemizer is unavailable. Install `piper-tts` or system `espeak-ng` "
        "(or set fallback_to_chars=true for dry runs)."
    )


def phonemize_batch(
    texts: list[str],
    language: str = "en-us",
    backend: str = "espeak-ng",
    fallback_to_chars: bool = False,
) -> tuple[list[str], str]:
    """Phonemize a batch of texts efficiently, reusing EspeakPhonemizer if available."""
    if not texts:
        return [], backend

    if backend == "espeak-ng":
        try:
            from piper.phonemize_espeak import EspeakPhonemizer

            phonemizer = EspeakPhonemizer()
            results = []
            for t in texts:
                clean = t.strip()
                if not clean:
                    results.append("")
                    continue
                sentences = phonemizer.phonemize(language, clean)
                results.append(" ".join("".join(sent) for sent in sentences).strip())
            return results, "piper.phonemize_espeak"
        except Exception:
            pass

    results = []
    used_backend = backend
    for t in texts:
        res = phonemize_text(
            t,
            language=language,
            backend=backend,
            fallback_to_chars=fallback_to_chars,
        )
        used_backend = res.backend
        results.append(res.phonemes)
    return results, used_backend
