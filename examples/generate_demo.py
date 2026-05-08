from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calliope import StatefulVoiceTool, VoiceIntent, write_wav


def main() -> None:
    tool = StatefulVoiceTool(seed=3)
    phrase = [
        VoiceIntent(vowel="a", pitch_hz=130.0, loudness=0.70, duration_s=0.45),
        VoiceIntent(vowel="e", pitch_hz=155.0, loudness=0.74, duration_s=0.45),
        VoiceIntent(vowel="i", pitch_hz=175.0, loudness=0.68, duration_s=0.45, breathiness=0.08),
        VoiceIntent(vowel="o", pitch_hz=145.0, loudness=0.78, duration_s=0.45),
        VoiceIntent(vowel="u", pitch_hz=120.0, loudness=0.65, duration_s=0.55, breathiness=0.18),
    ]
    samples = tool.synthesize(phrase)
    output_path = write_wav(ROOT / "artifacts" / "demo.wav", samples, tool.sample_rate)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
