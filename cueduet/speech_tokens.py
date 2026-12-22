"""Canonical codec content plus optional EOS; never filter malformed content."""


def canonical_speech(tokens, backbone):
    codes = list(tokens)
    if any(type(t) is not int for t in codes):
        raise ValueError("Speech tokens must be integers")
    if backbone == "fun":
        prefix = 0
        while prefix < len(codes) and codes[prefix] == 6561:
            prefix += 1
        if prefix not in (0, 10):
            raise ValueError("Expected one 10-token Fun speech BOS group")
        codes = codes[prefix:]
        eos = 6562
        if eos in codes:
            end = codes.index(eos)
            if any(t != 6563 for t in codes[end + 1 :]):
                raise ValueError("Non-padding tokens after Fun speech EOS")
            codes = codes[: end + 1]
    elif backbone == "minicpm":
        eos = 6561
    else:
        raise ValueError("Unknown speech backbone")
    content = codes[:-1] if codes and codes[-1] == eos else codes
    if any(not 0 <= t < 6561 for t in content):
        raise ValueError("Unexpected structural token inside speech content")
    return codes


def speech_encoder(backbone, tokenizer=None):
    """Extract 25 Hz reply targets with the tokenizer used by each student."""
    import math
    from pathlib import Path

    import numpy as np
    import onnxruntime as ort
    from scipy.signal import resample_poly
    import soundfile as sf
    import torch
    import whisper

    default = {
        "minicpm": "models/MiniCPM-o-4_5/assets/token2wav/speech_tokenizer_v2_25hz.onnx",
        "fun": "models/Fun-CosyVoice3/speech_tokenizer_v3.onnx",
    }[backbone]
    path = Path(tokenizer or default)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {backbone} tokenizer at {path}. See the training guide.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.enable_mem_pattern = False
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    features, lengths = (x.name for x in session.get_inputs())

    def encode(file):
        wave, rate = sf.read(file, dtype="float32", always_2d=True)
        if not wave.size or not np.isfinite(wave).all():
            raise ValueError(f"Invalid reference audio: {file}")
        # The two training pipelines use different resamplers and chunk boundaries.
        if backbone == "minicpm":
            from torchaudio.functional import resample

            audio = resample(torch.from_numpy(wave.T.copy()), rate, 16000).mean(0, keepdim=True)
            parts = [audio]
        else:
            divisor = math.gcd(rate, 16000)
            mono = resample_poly(wave.mean(axis=1), 16000 // divisor, rate // divisor)
            audio = torch.from_numpy(mono)[None]
            parts = list(audio.split(30 * 16000, dim=1))
            if len(parts) > 1 and parts[-1].shape[1] < 16000:
                tail = torch.cat(parts[-2:], dim=1)
                mid = tail.shape[1] // 2
                parts[-2:] = [tail[:, :mid], tail[:, mid:]]
        tokens = []
        for part in parts:
            mel = whisper.log_mel_spectrogram(part, n_mels=128).numpy()
            feeds = {features: mel, lengths: np.array([mel.shape[-1]], dtype=np.int32)}
            tokens.extend(session.run(None, feeds)[0].reshape(-1).tolist())
        if not tokens or any(type(v) is not int or not 0 <= v <= 6560 for v in tokens):
            raise ValueError(f"Invalid codec output for {file}")
        return tokens

    return encode
