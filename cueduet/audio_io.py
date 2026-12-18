"""Use libsndfile for the upstream decoders' PCM audio I/O on new torchaudio."""


def use_soundfile_io():
    import soundfile as sf
    import torch
    import torchaudio

    def load(
        uri,
        frame_offset=0,
        num_frames=-1,
        normalize=True,
        channels_first=True,
        format=None,
        buffer_size=4096,
        backend=None,
    ):
        if not normalize:
            raise ValueError("The release decoder requires normalized floating-point audio")
        data, sr = sf.read(
            uri, start=frame_offset, frames=num_frames, dtype="float32", always_2d=True
        )
        return torch.from_numpy(data.T.copy() if channels_first else data.copy()), sr

    def save(
        uri,
        src,
        sample_rate,
        channels_first=True,
        format=None,
        encoding=None,
        bits_per_sample=None,
        buffer_size=4096,
        backend=None,
        compression=None,
    ):
        if encoding not in (None, "PCM_S") or bits_per_sample not in (None, 16):
            raise ValueError("The release decoder writes PCM16 waveforms")
        data = src.detach().float().cpu().numpy()
        sf.write(
            uri, data.T if channels_first else data, sample_rate, format=format, subtype="PCM_16"
        )

    # Only the decode CLI calls this. Resampling, speaker extraction, flow and
    # vocoder computations remain the official implementation.
    torchaudio.load = load
    torchaudio.save = save
