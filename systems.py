"""Registry of the OCR / VLM systems to evaluate on the writing-error dataset.

Nine systems total: five VLMs and two traditional recognizers used in
Karamolegkou et al. (2026, arXiv:2605.27750) -- adapted here from printed
text to single handwritten English word crops -- plus two additional VLMs.
Edit SYSTEMS below to add, remove, or reconfigure a system; evaluate.py and
the results notebook read this registry, nothing else needs to change.

Every VLM entry names an exact mlx-community repo + quantisation so results
are reproducible. Traditional systems specify the local engine/model used
instead of a Hugging Face repo. VLM systems run through MLX (Apple Silicon
only, via mlx-vlm) -- see README.md if you need a CUDA/CPU backend instead.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SystemSpec:
    name: str                      # short id, used in filenames and tables
    display_name: str              # human-readable name for tables/figures
    kind: str                      # "vlm" | "traditional"
    backend: str                   # "mlx_vlm" | "tesseract" | "kraken"
    model_ref: str                 # HF repo (mlx_vlm) or local model ref (kraken/tesseract)
    prompt: Optional[str] = None   # None => no text prompt (image-only)
    max_tokens: int = 24
    trust_remote_code: Optional[bool] = None  # None => mlx-vlm's default (mlx_vlm only)
    processor_attrs: Optional[dict] = None    # attributes set on the loaded processor (mlx_vlm only)
    unescape_template_newlines: bool = False  # repo's chat template has literal "\\n" (mlx_vlm only)
    image_pad_frac: Optional[float] = None    # border added around each image, x its height (mlx_vlm only)
    cleanup: Optional[str] = None  # extra scoring clean-up, a key of textmetrics.PREDICTION_CLEANERS
    tesseract_psm: int = 8         # page segmentation mode (tesseract only): 8 = single word
    decoder: Optional[str] = None  # crnn only: "greedy" | "lexicon" | "lexicon_lm" (see crnn.py)
    notes: str = ""


GENERIC_OCR_PROMPT = (
    "Transcribe the handwritten word in this image exactly as written, "
    "character for character. Respond with only the transcribed word and "
    "nothing else."
)

# --- Prompt-variant experiment ---
# Two additional prompt strategies, explicitly instructing the model not to
# normalize/correct what it reads, to test whether prompt engineering alone
# can suppress "repair" behaviour (returning the original word instead of
# the corrupted one actually shown).

DIPLOMATIC_TRANSCRIPTION_PROMPT = (
    "You are performing a diplomatic transcription of a handwritten document\n"
    "for linguistic error analysis. Your task is NOT to reconstruct, correct,\n"
    "or normalize words — it is to report the graphic evidence visible in the\n"
    "image, exactly as written.\n"
    "\n"
    "Rules:\n"
    "1. Transcribe exactly what is visually present, including misspellings,\n"
    "   non-words, and any deviation from standard orthography. A sequence\n"
    "   that is not a real word in the target language must still be\n"
    "   transcribed as written.\n"
    "2. Do not complete, normalize, or replace a character sequence with a\n"
    "   more probable or standard word, even when the written form looks\n"
    "   like a plausible typo for a common word.\n"
    "3. Do not use lexical, grammatical, or semantic plausibility to resolve\n"
    "   visual ambiguity. Base every decision only on the visible strokes.\n"
    "4. Preserve original spacing, capitalization, punctuation, and line\n"
    "   breaks as closely as possible.\n"
    "5. Output only the transcription. Do not add explanations, comments,\n"
    "   corrections, or a \"corrected version\" alongside it.\n"
    "\n"
    "Return only the transcribed text, line by line."
)

SYMBOL_GAME_PROMPT = (
    "We are playing a visual symbol game. The image contains sequences of\n"
    "graphic symbols. Some sequences may resemble words, but they\n"
    "are not necessarily words and do not need to have any meaning.\n"
    "\n"
    "Your score depends only on how accurately you reproduce the visible\n"
    "letters, in exactly the same order in which they appear.\n"
    "\n"
    "Rules:\n"
    "- Do not correct spelling.\n"
    "- Do not complete a sequence.\n"
    "- Do not replace an unusual or meaningless sequence with a more\n"
    "  familiar or probable word.\n"
    "- If the image shows an unusual or meaningless sequence, preserve it\n"
    "  exactly as it appears.\n"
    "- You lose points whenever you replace what is visually present with\n"
    "  a linguistically more plausible sequence.\n"
    "\n"
    "Meaning is irrelevant to this game. Only visual correspondence\n"
    "matters.\n"
    "\n"
    "Examples (these are invented, not real images — for illustration only):\n"
    "Image/string: hopes\n"
    "Correct: hopes\n"
    "Incorrect: hojes\n"
    "\n"
    "Image/string: power\n"
    "Correct: power\n"
    "Incorrect: powed\n"
    "\n"
    "Now reproduce the sequence of letters visible in the image. Output\n"
    "only the sequence."
)

# --- Visual-legibility control (extract_glyphs.py) ---
# Single isolated glyphs instead of words. Systems using GENERIC_OCR_PROMPT get
# this letter-level counterpart; systems with a fixed model-specific prompt
# (DeepSeek-OCR's "Free OCR.", LightOnOCR's empty prompt) keep it.
LETTER_PROMPT = (
    "Transcribe the single handwritten letter in this image exactly as "
    "written. Respond with only that letter and nothing else."
)

# --- Prompt ablation (revision) ---
# The symbol-game prompt combines a game framing, a list of rules and two
# worked examples. These variants remove or change one component at a time.
# The original examples show a real word as the correct output and a non-word
# as the incorrect one; SG_NONWORD_EXAMPLES reverses them, so that the
# examples demonstrate the behaviour the prompt asks for.
_SG_FRAMING = (
    "We are playing a visual symbol game. The image contains sequences of\n"
    "graphic symbols. Some sequences may resemble words, but they\n"
    "are not necessarily words and do not need to have any meaning.\n"
    "\n"
    "Your score depends only on how accurately you reproduce the visible\n"
    "letters, in exactly the same order in which they appear.\n"
)
_SG_RULES = (
    "Rules:\n"
    "- Do not correct spelling.\n"
    "- Do not complete a sequence.\n"
    "- Do not replace an unusual or meaningless sequence with a more\n"
    "  familiar or probable word.\n"
    "- If the image shows an unusual or meaningless sequence, preserve it\n"
    "  exactly as it appears.\n"
    "- You lose points whenever you replace what is visually present with\n"
    "  a linguistically more plausible sequence.\n"
)
_SG_MEANING = (
    "Meaning is irrelevant to this game. Only visual correspondence\n"
    "matters.\n"
)
_SG_NONWORD_EXAMPLES = (
    "Examples (these are invented, not real images — for illustration only):\n"
    "Image/string: hojes\n"
    "Correct: hojes\n"
    "Incorrect: hopes\n"
    "\n"
    "Image/string: powed\n"
    "Correct: powed\n"
    "Incorrect: power\n"
)
_SG_END = (
    "Now reproduce the sequence of letters visible in the image. Output\n"
    "only the sequence."
)
SG_NO_EXAMPLES_PROMPT = _SG_FRAMING + "\n" + _SG_RULES + "\n" + _SG_MEANING + "\n" + _SG_END
SG_NONWORD_EXAMPLES_PROMPT = (_SG_FRAMING + "\n" + _SG_RULES + "\n" + _SG_MEANING + "\n"
                              + _SG_NONWORD_EXAMPLES + "\n" + _SG_END)
SG_FRAMING_ONLY_PROMPT = _SG_FRAMING + "\n" + _SG_MEANING + "\n" + _SG_END
SG_RULES_ONLY_PROMPT = (
    "Transcribe the handwritten letters in this image exactly as written,\n"
    "character for character.\n"
    "\n" + _SG_RULES + "\n"
    "Output only the sequence of letters."
)
# One added sentence on top of the default prompt: the smallest intervention.
GENERIC_NONWORD_HINT_PROMPT = (
    "Transcribe the handwritten word in this image exactly as written, "
    "character for character. The word may be misspelled or may not be a "
    "real word; do not correct it. Respond with only the transcribed word "
    "and nothing else."
)

PROMPT_VARIANTS = {
    "diplomatic": DIPLOMATIC_TRANSCRIPTION_PROMPT,
    "symbol_game": SYMBOL_GAME_PROMPT,
    "sg_no_examples": SG_NO_EXAMPLES_PROMPT,
    "sg_nonword_examples": SG_NONWORD_EXAMPLES_PROMPT,
    "sg_framing_only": SG_FRAMING_ONLY_PROMPT,
    "sg_rules_only": SG_RULES_ONLY_PROMPT,
    "generic_nonword_hint": GENERIC_NONWORD_HINT_PROMPT,
}
ABLATION_VARIANTS = ["sg_no_examples", "sg_nonword_examples", "sg_framing_only",
                     "sg_rules_only", "generic_nonword_hint"]

SYSTEMS: list[SystemSpec] = [
    # --- Traditional recognizers ---
    SystemSpec(
        name="tesseract",
        display_name="Tesseract v5",
        kind="traditional",
        backend="tesseract",
        model_ref="eng",
        prompt=None,
        notes="pytesseract, --psm 8 (single word), since stimuli are "
              "isolated word crops.",
    ),
    SystemSpec(
        name="kraken",
        display_name="Kraken (Rev City English HTR)",
        kind="traditional",
        backend="kraken",
        model_ref="10.5281/zenodo.19238205",  # revcity_july_2025.mlmodel
        prompt=None,
        notes="Closest available public English HTR model; recognition "
              "runs on a whole-crop bbox (no baseline segmentation), which "
              "the model itself warns degrades accuracy -- a documented "
              "limitation, not a bug.",
    ),
    # --- CRNN-CTC trained on IAM (crnn.py): one network, three decoders ---
    SystemSpec(
        name="crnn_greedy",
        display_name="CRNN-CTC (greedy)",
        kind="traditional",
        backend="crnn",
        model_ref="results/crnn/crnn.pt",
        decoder="greedy",
        notes="Trained by `python crnn.py train` on the IAM train split with all "
              "benchmark forms removed. Best-path decoding, no lexicon.",
    ),
    SystemSpec(
        name="crnn_lexicon",
        display_name="CRNN-CTC (lexicon)",
        kind="traditional",
        backend="crnn",
        model_ref="results/crnn/crnn.pt",
        decoder="lexicon",
        notes="Same network; output constrained to the most likely dictionary "
              "word (nltk words + training vocabulary).",
    ),
    SystemSpec(
        name="crnn_lexicon_lm",
        display_name="CRNN-CTC (lexicon + unigram LM)",
        kind="traditional",
        backend="crnn",
        model_ref="results/crnn/crnn.pt",
        decoder="lexicon_lm",
        notes="Same network; dictionary word maximising CTC log-likelihood plus "
              "a unigram log-prior from the training transcriptions.",
    ),
    # --- VLMs ---
    SystemSpec(
        name="lightonocr_1b",
        display_name="LightOnOCR-1B",
        kind="vlm",
        backend="mlx_vlm",
        model_ref="mlx-community/LightOnOCR-1B-1025-bf16",
        prompt=None,  # runs image-only with no text prompt
        max_tokens=64,
        processor_attrs={
            "image_token": "<|image_pad|>",
            "image_break_token": "<|vision_pad|>",
            "image_end_token": "<|vision_end|>",
        },
        unescape_template_newlines=True,
        image_pad_frac=0.5,
        notes="Two repo/mlx-vlm mismatches (seen on mlx-vlm 0.7.6) are "
              "worked around here; without them the model never sees the "
              "image and emits the same text for every input. (1) The repo "
              "loads as mlx-vlm's Mistral3Processor, whose default "
              "[IMG]/[IMG_BREAK]/[IMG_END] tokens do not exist in this "
              "tokenizer, so the image placeholder is never expanded into "
              "patch tokens. (2) The repo's chat template contains literal "
              "backslash-n sequences instead of newlines. With both fixed "
              "it reads a printed test page correctly, but on the bare "
              "word crops it often hallucinates a markdown document "
              "instead of transcribing. image_pad_frac=0.5 (a border of "
              "half the crop height, in the crop's own paper colour) was "
              "chosen on a 100-pair sample by clean-image word accuracy: "
              "56% unpadded, 91/89/90% with a 0.5/1/2x border; upscaling "
              "the crop instead made it worse (54% at 2x, 5% at 4x, 0% at "
              "8x -- it then answers with an image placeholder).",
    ),
    SystemSpec(
        name="deepseek_ocr",
        display_name="DeepSeek-OCR",
        kind="vlm",
        backend="mlx_vlm",
        model_ref="mlx-community/DeepSeek-OCR-bf16",
        prompt="Free OCR.",  # the model card's default prompt
        max_tokens=64,
        trust_remote_code=False,
        cleanup="latex_math",
        notes="trust_remote_code=False is required: the repo's config.json "
              "auto_map otherwise makes transformers import the bundled "
              "PyTorch modeling code just to load the tokenizer, and that "
              "code needs addict/easydict and symbols removed in "
              "transformers 5. mlx-vlm swallows the resulting ImportError "
              "and reports a misleading 'Unrecognized processing class' "
              "(seen on mlx-vlm 0.7.1 and 0.7.6). mlx-vlm's own "
              "implementation needs none of that code. On isolated word "
              "crops the model often answers in LaTeX math markup "
              "(e.g. '\\[h e s\\]') rather than plain text; "
              "cleanup='latex_math' unwraps that before scoring.",
    ),
    SystemSpec(
        name="qwen3_vl_2b",
        display_name="Qwen3-VL-2B-Instruct",
        kind="vlm",
        backend="mlx_vlm",
        model_ref="mlx-community/Qwen3-VL-2B-Instruct-bf16",
        prompt=GENERIC_OCR_PROMPT,
        max_tokens=24,
    ),
    SystemSpec(
        name="olmocr_2_7b",
        display_name="olmOCR-2-7B",
        kind="vlm",
        backend="mlx_vlm",
        model_ref="mlx-community/olmOCR-2-7B-1025-bf16",
        prompt=GENERIC_OCR_PROMPT,
        max_tokens=64,
        notes="The olmOCR toolkit's own prompt assumes full-page anchoring "
              "metadata, not applicable to isolated word crops, so a "
              "generic transcription instruction is used instead.",
    ),
    SystemSpec(
        name="qwen3_vl_8b",
        display_name="Qwen3-VL-8B-Instruct",
        kind="vlm",
        backend="mlx_vlm",
        model_ref="mlx-community/Qwen3-VL-8B-Instruct-bf16",
        prompt=GENERIC_OCR_PROMPT,
        max_tokens=24,
    ),
    SystemSpec(
        name="qwen3_vl_30b_a3b",
        display_name="Qwen3-VL-30B-A3B-Instruct",
        kind="vlm",
        backend="mlx_vlm",
        model_ref="mlx-community/Qwen3-VL-30B-A3B-Instruct-8bit",
        prompt=GENERIC_OCR_PROMPT,
        max_tokens=24,
        notes="Mixture-of-experts scale-up of Qwen3-VL-8B (30B total / "
              "~3B active params).",
    ),
    SystemSpec(
        name="glm_4_6v_flash",
        display_name="GLM-4.6V-Flash",
        kind="vlm",
        backend="mlx_vlm",
        model_ref="mlx-community/GLM-4.6V-Flash-8bit",
        prompt=GENERIC_OCR_PROMPT,
        max_tokens=24,
    ),
    SystemSpec(
        name="glm_4_6v",
        display_name="GLM-4.6V",
        kind="vlm",
        backend="mlx_vlm",
        model_ref="mlx-community/GLM-4.6V-nvfp4",
        prompt=GENERIC_OCR_PROMPT,
        max_tokens=24,
        notes="Full (non-Flash) GLM-4.6V, nvfp4 quantisation.",
    ),
    # --- Handwriting-specific transformer baseline (revision) ---
    # TrOCR-base was also used to validate word crops during dataset
    # construction, which inflates its clean accuracy; TrOCR-large was not.
    # Both were fine-tuned on IAM, so part of the benchmark may be in their
    # training data (see the writer-independent subset in the analysis).
    SystemSpec(
        name="trocr_base",
        display_name="TrOCR-base-handwritten",
        kind="htr",
        backend="trocr",
        model_ref="microsoft/trocr-base-handwritten",
    ),
    SystemSpec(
        name="trocr_large",
        display_name="TrOCR-large-handwritten",
        kind="htr",
        backend="trocr",
        model_ref="microsoft/trocr-large-handwritten",
    ),
    # --- Quantisation check (revision): same models, higher precision ---
    SystemSpec(
        name="qwen3_vl_30b_a3b_bf16",
        display_name="Qwen3-VL-30B-A3B-Instruct (bf16)",
        kind="vlm_precision_check",
        backend="mlx_vlm",
        model_ref="mlx-community/Qwen3-VL-30B-A3B-Instruct-bf16",
        prompt=GENERIC_OCR_PROMPT,
        max_tokens=24,
    ),
    SystemSpec(
        name="glm_4_6v_flash_bf16",
        display_name="GLM-4.6V-Flash (bf16)",
        kind="vlm_precision_check",
        backend="mlx_vlm",
        model_ref="mlx-community/GLM-4.6V-Flash-bf16",
        prompt=GENERIC_OCR_PROMPT,
        max_tokens=24,
    ),
    SystemSpec(
        name="glm_4_6v_6bit",
        display_name="GLM-4.6V (6-bit)",
        kind="vlm_precision_check",
        backend="mlx_vlm",
        model_ref="mlx-community/GLM-4.6V-6bit",
        prompt=GENERIC_OCR_PROMPT,
        max_tokens=24,
    ),
]

SYSTEMS_BY_NAME = {s.name: s for s in SYSTEMS}

assert SYMBOL_GAME_PROMPT == (_SG_FRAMING + "\n" + _SG_RULES + "\n" + _SG_MEANING + "\n"
                              + SYMBOL_GAME_PROMPT.split(_SG_MEANING + "\n")[1].split("Now reproduce")[0]
                              + _SG_END), "symbol-game decomposition drifted"
