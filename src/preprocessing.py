"""Preprocessing teks Bahasa Indonesia untuk topic modeling hoaks Komdigi.

Modul ini sengaja dibuat transparan: setiap tahap dapat ditampilkan di
notebook dan Streamlit, sehingga pilihan preprocessing dapat dijelaskan
saat presentasi.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from functools import lru_cache

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


# Kata-kata templat artikel klarifikasi Komdigi. Kata-kata ini sangat sering
# muncul karena format artikel, bukan karena membedakan isi topik. Daftar ini
# dipisahkan dari stopword umum agar alasannya mudah diaudit.
DOMAIN_STOPWORDS = {
    "penjelasan",
    "beredar",
    "faktanya",
    "dilansir",
    "dikutip",
    "melansir",
    "link",
    "counter",
    "unggahan",
    "narasi",
    "klaim",
    "hoaks",
    "tidak",
    "benar",
    "penelusuran",
    "dilakukan",
    "menyatakan",
    "menyebutkan",
    "mengatakan",
    "terkait",
    "melalui",
    "menggunakan",
    "merupakan",
    "menjadi",
    "informasi",
    "tersebut",
    "hasil",
    "resmi",
    "pihak",
}

# Normalisasi ringan untuk singkatan/istilah yang sering muncul. Kamus ini
# tidak mengubah makna dokumen, hanya menyatukan variasi penulisan.
SLANG_MAP = {
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "krn": "karena",
    "tdk": "tidak",
    "gak": "tidak",
    "nggak": "tidak",
    "sdh": "sudah",
    "blm": "belum",
    "bkn": "bukan",
    "info": "informasi",
    "medsos": "media sosial",
    "wa": "whatsapp",
    "fb": "facebook",
    "ig": "instagram",
}


@dataclass(frozen=True)
class PreprocessingConfig:
    remove_link_counter: bool = True
    remove_html: bool = True
    remove_url: bool = True
    remove_mention_hashtag: bool = True
    remove_number: bool = True
    remove_punctuation: bool = True
    remove_emoji: bool = True
    case_folding: bool = True
    normalize_slang: bool = True
    remove_stopwords: bool = True
    remove_domain_stopwords: bool = True
    stemming: bool = False
    min_token_length: int = 3


@lru_cache(maxsize=1)
def indonesian_stopwords() -> frozenset[str]:
    return frozenset(StopWordRemoverFactory().get_stop_words())


@lru_cache(maxsize=1)
def _stemmer():
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=100_000)
def stem_word(word: str) -> str:
    return _stemmer().stem(word)


def preprocessing_stages(
    text: object, config: PreprocessingConfig | None = None
) -> list[tuple[str, str]]:
    """Kembalikan hasil setiap tahap preprocessing untuk keperluan audit."""
    config = config or PreprocessingConfig()
    current = "" if text is None else str(text)
    stages: list[tuple[str, str]] = [("Teks asli", current)]

    if config.remove_link_counter:
        # Bagian Link Counter berisi URL sumber dan bukan isi klarifikasi.
        current = re.split(r"Link Counter\s*:", current, flags=re.IGNORECASE)[0]
        stages.append(("Hapus bagian Link Counter", current.strip()))

    if config.remove_html:
        current = html.unescape(current)
        current = re.sub(r"<script.*?</script>|<style.*?</style>", " ", current, flags=re.I | re.S)
        current = re.sub(r"<[^>]+>", " ", current)
        stages.append(("Hapus HTML", current))

    if config.remove_url:
        current = re.sub(r"https?://\S+|www\.\S+", " ", current, flags=re.I)
        stages.append(("Hapus URL", current))

    if config.case_folding:
        current = current.lower()
        stages.append(("Case folding", current))

    if config.remove_mention_hashtag:
        current = re.sub(r"[@#][\w]+", " ", current)
        stages.append(("Hapus mention dan hashtag", current))

    if config.remove_emoji:
        current = re.sub(
            "["
            "\U0001F300-\U0001FAFF"
            "\U00002600-\U000027BF"
            "\U0001F000-\U0001F02F"
            "]+",
            " ",
            current,
        )
        stages.append(("Hapus emoji", current))

    if config.remove_number:
        current = re.sub(r"\d+(?:[.,]\d+)?", " ", current)
        stages.append(("Hapus angka", current))

    if config.remove_punctuation:
        current = re.sub(r"[^a-z\s]", " ", current)
        stages.append(("Hapus tanda baca", current))

    current = re.sub(r"\s+", " ", current).strip()
    stages.append(("Normalisasi spasi", current))
    return stages


def tokenize(
    text: object, config: PreprocessingConfig | None = None
) -> list[str]:
    """Ubah satu dokumen menjadi token siap topic modeling."""
    config = config or PreprocessingConfig()
    cleaned = preprocessing_stages(text, config)[-1][1]
    tokens = cleaned.split()

    if config.normalize_slang:
        normalized: list[str] = []
        for token in tokens:
            normalized.extend(SLANG_MAP.get(token, token).split())
        tokens = normalized

    stopwords: set[str] = set()
    if config.remove_stopwords:
        stopwords.update(indonesian_stopwords())
    if config.remove_domain_stopwords:
        stopwords.update(DOMAIN_STOPWORDS)

    result: list[str] = []
    for token in tokens:
        if len(token) < config.min_token_length or token in stopwords:
            continue
        if config.stemming:
            token = stem_word(token)
        if len(token) >= config.min_token_length and token not in stopwords:
            result.append(token)
    return result


def tokenize_many(
    texts, config: PreprocessingConfig | None = None
) -> list[list[str]]:
    config = config or PreprocessingConfig()
    return [tokenize(text, config) for text in texts]
