"""Per-backend runners for the systems registered in systems.py.

Each `run_*` function loads its model/engine once and yields a prediction
string for every (id, image_path) pair it is given, so a system is only
ever loaded once per evaluation run regardless of how many images it
processes.
"""

from __future__ import annotations

import glob
import os
import tempfile
import time
import uuid
from typing import Iterable, Iterator, NamedTuple

from systems import SystemSpec


class Prediction(NamedTuple):
    id: str
    prediction: str
    elapsed_sec: float


def _find_kraken_model(model_ref: str) -> str:
    """Resolve a kraken model DOI to a local .mlmodel path, downloading it
    via `kraken get` if it is not already cached."""
    cache_root = os.path.expanduser("~/Library/Application Support/htrmopo")
    hits = glob.glob(os.path.join(cache_root, "**", "*.mlmodel"), recursive=True)
    if hits:
        return hits[0]
    import subprocess
    subprocess.run(["kraken", "get", model_ref], check=True)
    hits = glob.glob(os.path.join(cache_root, "**", "*.mlmodel"), recursive=True)
    if not hits:
        raise RuntimeError(f"could not locate a kraken model after `kraken get {model_ref}`")
    return hits[0]


def run_tesseract(spec: SystemSpec, items: Iterable[tuple[str, str]]) -> Iterator[Prediction]:
    import pytesseract
    from PIL import Image

    for item_id, image_path in items:
        t0 = time.time()
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img, lang=spec.model_ref, config=f"--psm {spec.tesseract_psm}").strip()
        yield Prediction(item_id, text, time.time() - t0)


def run_kraken(spec: SystemSpec, items: Iterable[tuple[str, str]]) -> Iterator[Prediction]:
    from PIL import Image
    from kraken.containers import BBoxLine, Segmentation
    from kraken.lib import models
    from kraken import rpred

    model_path = _find_kraken_model(spec.model_ref)
    net = models.load_any(model_path)

    for item_id, image_path in items:
        t0 = time.time()
        im = Image.open(image_path)
        bounds = Segmentation(
            type="bbox",
            text_direction="horizontal-lr",
            imagename=str(image_path),
            script_detection=False,
            lines=[BBoxLine(id=f"_{uuid.uuid4()}", bbox=(0, 0, im.width, im.height))],
        )
        preds = list(rpred.rpred(net, im, bounds))
        text = preds[0].prediction if preds else ""
        yield Prediction(item_id, text, time.time() - t0)


def _pad_image(image_path: str, frac: float, out_path: str) -> str:
    """Save a copy of the image with a border of `frac` x its height on every
    side, filled with the median colour of the image's own edge pixels."""
    import numpy as np
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img)
    edge = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    fill = tuple(int(c) for c in np.median(edge, axis=0))
    border = round(img.height * frac)
    canvas = Image.new("RGB", (img.width + 2 * border, img.height + 2 * border), fill)
    canvas.paste(img, (border, border))
    canvas.save(out_path)
    return out_path


def run_mlx_vlm(spec: SystemSpec, items: Iterable[tuple[str, str]]) -> Iterator[Prediction]:
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    load_kwargs = {}
    if spec.trust_remote_code is not None:
        load_kwargs["trust_remote_code"] = spec.trust_remote_code
    model, processor = load(spec.model_ref, **load_kwargs)
    for attr, value in (spec.processor_attrs or {}).items():
        setattr(processor, attr, value)
    config = load_config(spec.model_ref)
    prompt_text = spec.prompt or ""
    prompt = apply_chat_template(processor, config, prompt_text, num_images=1)
    if spec.unescape_template_newlines:
        prompt = prompt.replace("\\n", "\n")

    with tempfile.TemporaryDirectory() as tmp_dir:
        padded_path = os.path.join(tmp_dir, "padded.png")
        for item_id, image_path in items:
            t0 = time.time()
            if spec.image_pad_frac:
                image_path = _pad_image(image_path, spec.image_pad_frac, padded_path)
            result = generate(
                model, processor, prompt, image=[image_path],
                verbose=False, max_tokens=spec.max_tokens, temperature=0.0,
            )
            yield Prediction(item_id, result.text.strip(), time.time() - t0)


def run_crnn(spec: SystemSpec, items: Iterable[tuple[str, str]]) -> Iterator[Prediction]:
    import torch
    from PIL import Image
    import crnn

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, ck = crnn.load_for_inference(spec.model_ref, device)
    charset = ck["charset"]
    lex = None
    if spec.decoder in ("lexicon", "lexicon_lm"):
        words, unigram = crnn.build_lexicon(ck)
        lex = crnn.LexiconDecoder(charset, words, unigram if spec.decoder == "lexicon_lm" else None)
    elif spec.decoder != "greedy":
        raise ValueError(f"unknown crnn decoder {spec.decoder!r}")

    for item_id, image_path in items:
        t0 = time.time()
        x = crnn.prepare_image(Image.open(image_path)).unsqueeze(0).to(device)
        with torch.no_grad():
            lp = model(x)[0].float().cpu()
        text = crnn.greedy_decode(lp, charset)
        if lex is not None:
            text = lex.decode(lp, text)
        yield Prediction(item_id, text, time.time() - t0)


def run_trocr(spec: SystemSpec, items: Iterable[tuple[str, str]]) -> Iterator[Prediction]:
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = TrOCRProcessor.from_pretrained(spec.model_ref)
    model = VisionEncoderDecoderModel.from_pretrained(spec.model_ref).to(device).eval()
    for item_id, image_path in items:
        t0 = time.time()
        px = processor(images=Image.open(image_path).convert("RGB"), return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            ids = model.generate(px, max_new_tokens=20)  # greedy, as in dataset validation
        yield Prediction(item_id, processor.batch_decode(ids, skip_special_tokens=True)[0], time.time() - t0)


BACKEND_RUNNERS = {
    "trocr": run_trocr,
    "crnn": run_crnn,
    "tesseract": run_tesseract,
    "kraken": run_kraken,
    "mlx_vlm": run_mlx_vlm,
}


def run_system(spec: SystemSpec, items: list[tuple[str, str]]) -> Iterator[Prediction]:
    runner = BACKEND_RUNNERS[spec.backend]
    yield from runner(spec, items)
