import wave

import numpy as np

from vision_eye.ears import read_audio, resample_linear


def test_resample_linear_changes_length_while_keeping_range():
    samples = np.ones(16000, dtype=np.float32)
    down = resample_linear(samples, 16000, 8000)
    assert len(down) == 8000
    assert np.allclose(down, 1.0)


def test_read_audio_reads_pcm_wav(tmp_path):
    path = tmp_path / "tone.wav"
    frames = (np.ones(1600, dtype="<i2") * 1000).tobytes()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(frames)
    samples, sample_rate = read_audio(path)
    assert sample_rate == 16000
    assert samples.shape == (1600,)
    assert np.allclose(samples, 1000 / 32768.0)
