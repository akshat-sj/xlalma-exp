"""Pair configuration: 12 non-English-centric pairs, 24 directions."""

# X-ALMA language groups (from modeling_xalma.py)
GROUP2LANG = {
    1: ["da", "nl", "de", "is", "no", "sv", "af"],          # Germanic
    2: ["ca", "ro", "gl", "it", "pt", "es"],                # Romance
    3: ["bg", "mk", "sr", "uk", "ru"],                      # Slavic E/S
    4: ["id", "ms", "th", "vi", "mg", "fr"],                # SE Asian (+ fr)
    5: ["hu", "el", "cs", "pl", "lt", "lv"],                # Central/E Euro
    6: ["ka", "zh", "ja", "ko", "fi", "et"],                # Eurasian mix
    7: ["gu", "hi", "mr", "ne", "ur"],                      # Indo-Aryan
    8: ["az", "kk", "ky", "tr", "uz", "ar", "he", "fa"],    # Turkic/Semitic
}
LANG2GROUP = {lang: group for group, langs in GROUP2LANG.items() for lang in langs}

LANG_NAME = {
    "en": "English",
    "es": "Spanish", "pt": "Portuguese", "ca": "Catalan", "it": "Italian", "ro": "Romanian", "gl": "Galician",
    "de": "German", "nl": "Dutch", "da": "Danish", "sv": "Swedish", "is": "Icelandic", "no": "Norwegian", "af": "Afrikaans",
    "ru": "Russian", "uk": "Ukrainian", "bg": "Bulgarian", "mk": "Macedonian", "sr": "Serbian",
    "hi": "Hindi", "mr": "Marathi", "gu": "Gujarati", "ne": "Nepali", "ur": "Urdu",
    "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "fi": "Finnish", "et": "Estonian", "ka": "Georgian",
    "ar": "Arabic", "he": "Hebrew", "tr": "Turkish", "fa": "Persian", "az": "Azerbaijani", "kk": "Kazakh", "ky": "Kyrgyz", "uz": "Uzbek",
    "fr": "French", "id": "Indonesian", "ms": "Malay", "th": "Thai", "vi": "Vietnamese", "mg": "Malagasy",
    "cs": "Czech", "pl": "Polish", "hu": "Hungarian", "el": "Greek", "lt": "Lithuanian", "lv": "Latvian",
}

# Same-group pairs: src/tgt share a LoRA module — tests whether single-module mode works
# at all when prompted off-distribution (training was xx↔en only).
SAME_GROUP_PAIRS = [
    ("es", "pt"),   # G2: high-resource Romance
    ("da", "sv"),   # G1: high-resource Germanic
    ("de", "nl"),   # G1
    ("hi", "mr"),   # G7: Indo-Aryan
    ("ja", "ko"),   # G6: Eurasian mix, distant scripts
    ("ru", "uk"),   # G3: Slavic
]

# Cross-group pairs: src/tgt in different modules — the composition question.
CROSS_GROUP_PAIRS = [
    ("hi", "zh"),   # G7 → G6
    ("es", "ar"),   # G2 → G8
    ("de", "ja"),   # G1 → G6
    ("ru", "tr"),   # G3 → G8
    ("ja", "hi"),   # G6 → G7
    ("ar", "ru"),   # G8 → G3
]

def all_directions():
    """Each pair contributes 2 directions (a→b and b→a)."""
    for src, tgt in SAME_GROUP_PAIRS + CROSS_GROUP_PAIRS:
        yield (src, tgt)
        yield (tgt, src)

def is_same_group(src, tgt):
    return LANG2GROUP[src] == LANG2GROUP[tgt]
