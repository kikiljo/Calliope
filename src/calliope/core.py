from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, exp, pi
from random import Random
from typing import Protocol, Sequence


VOWEL_FORMANTS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "a": ((730.0, 80.0, 1.00), (1090.0, 90.0, 0.55), (2440.0, 120.0, 0.25)),
    "e": ((530.0, 70.0, 1.00), (1840.0, 90.0, 0.50), (2480.0, 120.0, 0.22)),
    "i": ((270.0, 60.0, 1.00), (2290.0, 100.0, 0.45), (3010.0, 120.0, 0.20)),
    "o": ((570.0, 80.0, 1.00), (840.0, 80.0, 0.58), (2410.0, 120.0, 0.24)),
    "u": ((300.0, 60.0, 1.00), (870.0, 80.0, 0.55), (2240.0, 120.0, 0.22)),
}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _approach(current: float, target: float, dt: float, tau: float) -> float:
    if tau <= 0:
        return target
    alpha = _clamp(dt / tau, 0.0, 1.0)
    return current + (target - current) * alpha


def _soft_clip(value: float) -> float:
    return value / (1.0 + abs(value))


@dataclass(frozen=True)
class VoiceIntent:
    vowel: str = "a"
    pitch_hz: float = 140.0
    loudness: float = 0.7
    duration_s: float = 0.8
    breathiness: float = 0.12


@dataclass(frozen=True)
class VocalFoldAction:
    target_pitch_hz: float
    subglottal_pressure: float
    vocal_fold_tension: float
    adduction: float
    aspiration: float
    vowel: str


@dataclass
class VocalFoldState:
    phase: float = 0.0
    pitch_hz: float = 140.0
    subglottal_pressure: float = 0.45
    vocal_fold_tension: float = 0.4
    adduction: float = 0.65
    glottal_flow: float = 0.0
    time_s: float = 0.0


class VoicePolicy(Protocol):
    def choose_action(self, intent: VoiceIntent, state: VocalFoldState) -> VocalFoldAction:
        ...


class HeuristicVoicePolicy:
    def choose_action(self, intent: VoiceIntent, state: VocalFoldState) -> VocalFoldAction:
        pitch_hz = _clamp(intent.pitch_hz, 55.0, 900.0)
        loudness = _clamp(intent.loudness, 0.0, 1.0)
        breathiness = _clamp(intent.breathiness, 0.0, 1.0)
        vowel = intent.vowel.lower() if intent.vowel.lower() in VOWEL_FORMANTS else "a"

        pressure = _clamp(0.12 + loudness * 0.86, 0.02, 1.0)
        tension = _clamp((pitch_hz - 55.0) / 500.0, 0.0, 1.0)
        adduction = _clamp(0.38 + loudness * 0.48 - breathiness * 0.28, 0.05, 1.0)
        aspiration = _clamp(breathiness + (1.0 - adduction) * 0.18, 0.0, 1.0)

        return VocalFoldAction(
            target_pitch_hz=pitch_hz,
            subglottal_pressure=pressure,
            vocal_fold_tension=tension,
            adduction=adduction,
            aspiration=aspiration,
            vowel=vowel,
        )


@dataclass
class _ResonatorMemory:
    y1: float = 0.0
    y2: float = 0.0


class _VocalTractFilter:
    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.memories = [_ResonatorMemory() for _ in range(3)]

    def process(self, source: float, vowel: str) -> float:
        formants = VOWEL_FORMANTS.get(vowel, VOWEL_FORMANTS["a"])
        output = 0.0

        for memory, (frequency_hz, bandwidth_hz, gain) in zip(self.memories, formants):
            radius = exp(-pi * bandwidth_hz / self.sample_rate)
            theta = 2.0 * pi * frequency_hz / self.sample_rate
            resonated = source + 2.0 * radius * cos(theta) * memory.y1 - radius * radius * memory.y2
            memory.y2 = memory.y1
            memory.y1 = resonated
            output += resonated * (1.0 - radius) * gain

        return output * 0.45


class SimpleVocalFoldSynthesizer:
    def __init__(self, sample_rate: int = 22_050, seed: int | None = 7) -> None:
        self.sample_rate = sample_rate
        self.random = Random(seed)
        self.tract = _VocalTractFilter(sample_rate)

    def render_block(
        self,
        state: VocalFoldState,
        action: VocalFoldAction,
        duration_s: float,
    ) -> list[float]:
        sample_count = max(1, round(duration_s * self.sample_rate))
        dt = 1.0 / self.sample_rate
        samples: list[float] = []

        for _ in range(sample_count):
            state.pitch_hz = _approach(state.pitch_hz, action.target_pitch_hz, dt, 0.035)
            state.subglottal_pressure = _approach(
                state.subglottal_pressure,
                action.subglottal_pressure,
                dt,
                0.025,
            )
            state.vocal_fold_tension = _approach(
                state.vocal_fold_tension,
                action.vocal_fold_tension,
                dt,
                0.035,
            )
            state.adduction = _approach(state.adduction, action.adduction, dt, 0.02)

            open_quotient = _clamp(0.62 - state.adduction * 0.18, 0.32, 0.72)
            phase_in_cycle = state.phase % 1.0
            if phase_in_cycle < open_quotient:
                open_phase = phase_in_cycle / open_quotient
                glottal_flow = 0.5 - 0.5 * cos(2.0 * pi * open_phase)
            else:
                glottal_flow = 0.0

            flow_derivative = glottal_flow - state.glottal_flow
            state.glottal_flow = glottal_flow
            turbulence = (self.random.random() * 2.0 - 1.0) * action.aspiration * (1.0 - state.adduction)
            source = flow_derivative * state.subglottal_pressure * state.adduction * 9.5 + turbulence * 0.05
            filtered = self.tract.process(source, action.vowel)
            samples.append(_soft_clip(filtered * 3.0))

            state.phase = (state.phase + state.pitch_hz * dt) % 1.0
            state.time_s += dt

        return samples


class StatefulVoiceTool:
    def __init__(
        self,
        policy: VoicePolicy | None = None,
        sample_rate: int = 22_050,
        seed: int | None = 7,
    ) -> None:
        self.sample_rate = sample_rate
        self.seed = seed
        self.policy = policy or HeuristicVoicePolicy()
        self.state = VocalFoldState()
        self.synthesizer = SimpleVocalFoldSynthesizer(sample_rate=sample_rate, seed=seed)

    def reset(self) -> None:
        self.state = VocalFoldState()
        self.synthesizer = SimpleVocalFoldSynthesizer(sample_rate=self.sample_rate, seed=self.seed)

    def observe(self) -> VocalFoldState:
        return replace(self.state)

    def apply_action(self, action: VocalFoldAction, control_dt: float = 0.02) -> list[float]:
        return self.synthesizer.render_block(self.state, action, control_dt)

    def step(self, intent: VoiceIntent, control_dt: float = 0.02) -> tuple[VocalFoldAction, list[float]]:
        action = self.policy.choose_action(intent, self.state)
        samples = self.apply_action(action, control_dt)
        return action, samples

    def synthesize(
        self,
        intents: VoiceIntent | Sequence[VoiceIntent],
        control_dt: float = 0.02,
    ) -> list[float]:
        intent_sequence = [intents] if isinstance(intents, VoiceIntent) else list(intents)
        audio: list[float] = []

        for intent in intent_sequence:
            target_sample_count = max(0, round(intent.duration_s * self.sample_rate))
            generated_sample_count = 0
            control_sample_count = max(1, round(control_dt * self.sample_rate))

            while generated_sample_count < target_sample_count:
                block_sample_count = min(control_sample_count, target_sample_count - generated_sample_count)
                block_duration_s = block_sample_count / self.sample_rate
                _, block = self.step(intent, block_duration_s)
                audio.extend(block)
                generated_sample_count += len(block)

        return audio
