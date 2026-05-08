from __future__ import annotations

from pathlib import Path
import wave


def normalize(samples: list[float], peak: float = 0.85) -> list[float]:
    if not samples:
        return []

    scale = max(abs(sample) for sample in samples)
    if scale == 0:
        return samples[:]

    gain = peak / scale
    return [max(-1.0, min(1.0, sample * gain)) for sample in samples]


def write_wav(path: str | Path, samples: list[float], sample_rate: int) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize(samples)

    with wave.open(str(target), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        frames = bytearray()
        for sample in normalized:
            value = int(max(-1.0, min(1.0, sample)) * 32767)
            frames.extend(value.to_bytes(2, byteorder="little", signed=True))
        wav_file.writeframes(bytes(frames))

    return target
