from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calliope import StatefulVoiceTool, VocalFoldAction, VoiceIntent, write_wav


class StatefulVoiceToolSmokeTest(unittest.TestCase):
    def test_synthesis_updates_state_and_returns_audio(self) -> None:
        tool = StatefulVoiceTool(sample_rate=8_000, seed=1)
        samples = tool.synthesize(VoiceIntent(vowel="a", duration_s=0.1), control_dt=0.01)

        self.assertEqual(len(samples), 800)
        self.assertGreater(max(abs(sample) for sample in samples), 0.001)
        self.assertGreater(tool.state.time_s, 0.09)

    def test_write_wav_creates_readable_file(self) -> None:
        tool = StatefulVoiceTool(sample_rate=8_000, seed=2)
        samples = tool.synthesize(VoiceIntent(vowel="i", duration_s=0.05), control_dt=0.01)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = write_wav(Path(temp_dir) / "voice.wav", samples, tool.sample_rate)
            with wave.open(str(output_path), "rb") as wav_file:
                self.assertEqual(wav_file.getnchannels(), 1)
                self.assertEqual(wav_file.getframerate(), 8_000)
                self.assertEqual(wav_file.getnframes(), 400)

    def test_external_action_can_drive_state(self) -> None:
        tool = StatefulVoiceTool(sample_rate=8_000, seed=4)
        before = tool.observe()
        action = VocalFoldAction(
            target_pitch_hz=220.0,
            subglottal_pressure=0.8,
            vocal_fold_tension=0.3,
            adduction=0.78,
            aspiration=0.05,
            vowel="a",
        )

        samples = tool.apply_action(action, control_dt=0.02)

        self.assertEqual(len(samples), 160)
        self.assertGreater(tool.state.time_s, before.time_s)
        self.assertGreater(tool.state.pitch_hz, before.pitch_hz)


if __name__ == "__main__":
    unittest.main()
