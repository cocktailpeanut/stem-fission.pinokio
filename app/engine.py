"""Low-memory inference for Stem Fission.

Two changes keep GPU memory down, and neither one changes the result:

1. Slicing. Most layers treat every band or every frame independently, so they can run on
   a few of them at a time instead of all at once.
2. Swapping. v1-Large is an encoder plus one network per stem. Only the network that is
   running stays on the GPU; the others wait in system memory.
"""

import gc
import hashlib
import re
import subprocess
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from stem_fission import MODELS, StemSeparator, encoder, separator
from stem_fission.pipeline import CHUNK_LENGTH
from stem_fission.models import WEIGHTS_URL
from stem_fission.separator import CHANNELS, SAMPLE_RATE

WEIGHTS = Path(__file__).parent / "weights"
GROUP = 12  # chunks handled between two swaps; their features wait in system memory


class Cancelled(Exception):
    pass


def _slice(module, dim, size):
    """Makes ``module`` process its input in slices of ``size`` along ``dim``."""
    forward = module.forward

    def sliced(self, x, *args):
        if x.shape[dim] <= size:
            return forward(self, x, *args)
        return torch.cat([forward(self, part, *args) for part in x.split(size, dim)], dim)

    module.forward = sliced


_slice(separator.TransformerBlock, 0, 64)
_slice(separator.SpectralAttention, 1, 64)

_resample = encoder.resample


def _resample_anywhere(audio, *args):
    # Apple GPUs lack the 64-bit floats that torchaudio builds its filter with.
    if audio.device.type == "mps":
        return _resample(audio.cpu(), *args).to(audio.device)
    return _resample(audio, *args)


encoder.resample = _resample_anywhere


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name():
    device = pick_device()
    if device.type == "cuda":
        return torch.cuda.get_device_name()
    return "Apple GPU" if device.type == "mps" else "CPU"


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def weight_files(model):
    spec = MODELS[model]
    return [spec.encoder_weights, *spec.separator_weights.values()]


def is_downloaded(model):
    return all((WEIGHTS / name).exists() for name in weight_files(model))


def download(model, progress):
    """Downloads missing weights, reporting the fraction done. File names end in their SHA-256 prefix."""
    WEIGHTS.mkdir(exist_ok=True)
    missing = [name for name in weight_files(model) if not (WEIGHTS / name).exists()]
    sizes = {}
    for name in missing:
        with urllib.request.urlopen(urllib.request.Request(f"{WEIGHTS_URL}/{name}", method="HEAD"), timeout=60) as r:
            sizes[name] = int(r.headers["Content-Length"])
    done, total = 0, sum(sizes.values())
    for name in missing:
        partial = WEIGHTS / f"{name}.part"
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(f"{WEIGHTS_URL}/{name}", timeout=60) as response, partial.open("wb") as file:
                while block := response.read(1 << 20):
                    file.write(block)
                    digest.update(block)
                    done += len(block)
                    progress(done / total)
            if not digest.hexdigest().startswith(re.search(r"-([0-9a-f]{8})\.pt$", name)[1]):
                raise RuntimeError("The model download was damaged. Please try again.")
            partial.replace(WEIGHTS / name)
        finally:
            partial.unlink(missing_ok=True)


def decode(path):
    """Reads any audio or video file with FFmpeg into a stereo waveform at the model's sample rate."""
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0"]
    command += ["-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode or not result.stdout:
        raise ValueError("That file could not be read as audio.")
    return torch.frombuffer(bytearray(result.stdout), dtype=torch.float32).view(-1, CHANNELS).T.contiguous()


class LowMemorySeparator(StemSeparator):
    """A StemSeparator whose networks take turns on the GPU."""

    @classmethod
    def load(cls, model, quality=None):
        device = pick_device()
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        self = cls.from_pretrained(model, quality=quality, device="cpu", dtype=dtype, weights_dir=WEIGHTS)
        self.gpu = device
        return self

    @property
    def device(self):
        return self.gpu

    def run(self, waveform, progress):
        """Separates a stereo waveform at 44.1 kHz. ``progress`` gets the fraction done and may raise to stop."""
        self.progress = progress
        with torch.inference_mode():
            return self.separate(waveform, SAMPLE_RATE)

    def _separate_song(self, mixture):
        # Same chunks, padding and cross-fades as StemSeparator, but a group of chunks passes
        # through one network before the next network is loaded.
        samples = mixture.shape[-1]
        hop = CHUNK_LENGTH // self.overlap
        margin = CHUNK_LENGTH - hop
        padding = margin if samples > 2 * margin else 0
        starts = range(0, padding + samples, hop)
        mixture = F.pad(mixture, (padding, padding), mode="reflect")
        length = mixture.shape[-1]

        names = [stem for stems in self.separators for stem in stems]
        total = torch.zeros(len(names), *mixture.shape)
        weight = torch.zeros(length)
        cost = 8 * self.passes  # rough time of a separator relative to the encoder
        steps, step = len(starts) * (len(self.separators) * cost + 1), 0

        for first in range(0, len(starts), GROUP):
            group = [(start, min(start + CHUNK_LENGTH, length)) for start in starts[first : first + GROUP]]
            features = []
            with self._on_gpu(self.encoder) as network:
                for start, end in group:
                    features.append(network(mixture[None, :, start:end].to(self.gpu)).cpu())
                    self.progress((step := step + 1) / steps)
            row = 0
            for stems, module in self.separators.items():
                with self._on_gpu(module) as network:
                    for (start, end), feature in zip(group, features):
                        chunk = mixture[None, :, start:end]
                        mode = "reflect" if end - start > CHUNK_LENGTH // 2 else "constant"
                        chunk = F.pad(chunk, (0, CHUNK_LENGTH - (end - start)), mode=mode).to(self.gpu)
                        estimate = network(chunk, feature.to(self.gpu), self.passes)[0, ..., : end - start]
                        window = self._window(end - start, first=start == 0, last=end == length)
                        total[row : row + len(stems), :, start:end] += (estimate * window).cpu()
                        if row == 0:
                            weight[start:end] += window.cpu()
                        self.progress((step := step + cost) / steps)
                row += len(stems)
        return dict(zip(names, (total / weight)[..., padding : padding + samples]))

    def _on_gpu(self, module):
        return _Visit(module, self.gpu)


class _Visit:
    """Keeps a network on the GPU for the duration of a ``with`` block."""

    def __init__(self, module, device):
        self.module, self.device = module, device

    def __enter__(self):
        return self.module.to(self.device)

    def __exit__(self, *_):
        if self.device.type != "cpu":
            self.module.to("cpu")
            free_memory()
