# Calliope

Calliope is a minimal, stateful human-voice tool. The first goal is not text-to-speech; it is to give a model a physical-ish vocal-fold instrument that it can learn to control over time.

The current implementation is intentionally small:

- `VoiceIntent` describes what the agent wants to phonate: vowel, pitch, loudness, breathiness, and duration.
- `VocalFoldState` stores the current physical state: phase, pitch, pressure, tension, adduction, flow, and time.
- `VoicePolicy` is the decision boundary. A trained model can replace it and choose the next `VocalFoldAction` from intent plus state.
- `StatefulVoiceTool` advances the simulator one control block at a time and returns generated samples.
- `SimpleVocalFoldSynthesizer` is a placeholder vocal-fold source plus a small formant filter for `a/e/i/o/u` vowels.

## Run

This package has no runtime dependencies beyond Python 3.10+.

```powershell
$env:PYTHONPATH = "src"
python -m unittest
python -m calliope --out artifacts/calliope.wav --vowels aeiou --duration 2.0
```

Alternatively, install the checkout in editable mode with `python -m pip install -e .`, then run `calliope --out artifacts/calliope.wav`.

You can also run the demo script from the repository root:

```powershell
python examples/generate_demo.py
```

Both commands write WAV files under `artifacts/`.

## Minimal API

```python
from calliope import StatefulVoiceTool, VoiceIntent, write_wav

tool = StatefulVoiceTool()
intent = VoiceIntent(vowel="a", pitch_hz=140.0, loudness=0.7, duration_s=1.0)
samples = tool.synthesize(intent)
write_wav("artifacts/a.wav", samples, tool.sample_rate)
```

To connect a learned controller later, implement the `VoicePolicy` protocol:

```python
from calliope import VocalFoldAction, VocalFoldState, VoiceIntent

class LearnedPolicy:
	def choose_action(self, intent: VoiceIntent, state: VocalFoldState) -> VocalFoldAction:
		return VocalFoldAction(
			target_pitch_hz=140.0,
			subglottal_pressure=0.7,
			vocal_fold_tension=0.2,
			adduction=0.72,
			aspiration=0.1,
			vowel=intent.vowel,
		)
```

The training repository can treat this package as the environment/tool: observe state and audio, choose the next action, then call `step()` again.

For direct model control, bypass the heuristic policy and call `apply_action()` with the action chosen by the learner:

```python
state = tool.observe()
samples = tool.apply_action(model.choose_action(intent, state))
```

Later, `SimpleVocalFoldSynthesizer` can be replaced by a more serious open-source vocal-fold model while keeping the same state/action boundary.
