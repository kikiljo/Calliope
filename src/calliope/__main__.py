from __future__ import annotations

import argparse
from pathlib import Path

from .audio import write_wav
from .core import StatefulVoiceTool, VOWEL_FORMANTS, VoiceIntent


def _build_intents(vowels: str, duration_s: float, pitch_hz: float, loudness: float, breathiness: float) -> list[VoiceIntent]:
    sequence = [char.lower() for char in vowels if char.lower() in VOWEL_FORMANTS]
    if not sequence:
        sequence = ["a"]

    per_vowel_duration_s = duration_s / len(sequence)
    return [
        VoiceIntent(
            vowel=vowel,
            pitch_hz=pitch_hz,
            loudness=loudness,
            duration_s=per_vowel_duration_s,
            breathiness=breathiness,
        )
        for vowel in sequence
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a small stateful vocal-fold synthesis demo.")
    parser.add_argument("--out", default="artifacts/calliope.wav", help="Output wav path.")
    parser.add_argument("--vowels", default="aeiou", help="Vowel sequence to phonate.")
    parser.add_argument("--duration", type=float, default=2.0, help="Total duration in seconds.")
    parser.add_argument("--pitch", type=float, default=140.0, help="Target pitch in Hz.")
    parser.add_argument("--loudness", type=float, default=0.72, help="0..1 pressure-like loudness control.")
    parser.add_argument("--breathiness", type=float, default=0.12, help="0..1 turbulent airflow control.")
    args = parser.parse_args()

    tool = StatefulVoiceTool()
    intents = _build_intents(args.vowels, args.duration, args.pitch, args.loudness, args.breathiness)
    samples = tool.synthesize(intents)
    output_path = write_wav(Path(args.out), samples, tool.sample_rate)
    print(f"wrote {output_path} ({len(samples)} samples at {tool.sample_rate} Hz)")


if __name__ == "__main__":
    main()
