"""Pure-Python Qwen2 byte-level BPE tokenizer for Qwen3.8-27B (zero external dependencies)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import operator
from pathlib import Path
import re
import unicodedata

ENDOFTEXT_TOKEN_ID = 248044
IM_START_TOKEN_ID = 248045
IM_END_TOKEN_ID = 248046
THINK_START_TOKEN_ID = 248068
THINK_END_TOKEN_ID = 248069

DEFAULT_SPECIAL_TOKENS: dict[int, str] = {
    248044: "<|endoftext|>",
    248045: "<|im_start|>",
    248046: "<|im_end|>",
    248068: "<think>",
    248069: "</think>",
}


def bytes_to_unicode() -> dict[int, str]:
    """Return GPT-2 / Qwen2 bijection from raw byte (0..255) to printable Unicode char."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_ENCODER: dict[int, str] = bytes_to_unicode()
_BYTE_DECODER: dict[str, int] = {v: k for k, v in _BYTE_ENCODER.items()}

_CONTRACTION_SUFFIXES_2 = frozenset(("'s", "'t", "'m", "'d"))
_CONTRACTION_SUFFIXES_3 = frozenset(("'re", "'ve", "'ll"))


def _is_letter_or_mark(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "M")


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_punct_other(ch: str) -> bool:
    return not ch.isspace() and not _is_letter_or_mark(ch) and not _is_number(ch)


def qwen2_pretokenize(text: str) -> list[str]:
    """Pure-Python exact implementation of Qwen2 `pretokenize_regex` without `regex` pkg.

    Equivalent to:
      (?i:'s|'t|'re|'ve|'m|'ll|'d)
      | [^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+
      | \\p{N}
      | ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*
      | \\s*[\\r\\n]+
      | \\s+(?!\\S)
      | \\s+
    """
    tokens: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]

        # 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == "'":
            if i + 3 <= n and text[i : i + 3].lower() in _CONTRACTION_SUFFIXES_3:
                tokens.append(text[i : i + 3])
                i += 3
                continue
            if i + 2 <= n and text[i : i + 2].lower() in _CONTRACTION_SUFFIXES_2:
                tokens.append(text[i : i + 2])
                i += 2
                continue

        # 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if _is_letter_or_mark(ch):
            j = i + 1
            while j < n and _is_letter_or_mark(text[j]):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue
        if (
            ch not in ("\r", "\n")
            and not _is_letter(ch)
            and not _is_number(ch)
            and i + 1 < n
            and _is_letter_or_mark(text[i + 1])
        ):
            j = i + 2
            while j < n and _is_letter_or_mark(text[j]):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        # 3. \p{N}
        if _is_number(ch):
            tokens.append(ch)
            i += 1
            continue

        # 4. ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if _is_punct_other(ch):
            j = i + 1
            while j < n and _is_punct_other(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue
        if ch == " " and i + 1 < n and _is_punct_other(text[i + 1]):
            j = i + 2
            while j < n and _is_punct_other(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        # 5, 6, 7. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
        if ch.isspace():
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            # Branch 5: \s*[\r\n]+ (greedy up to the last \r or \n in the whitespace run)
            last_nl = -1
            for k in range(i, j):
                if text[k] in ("\r", "\n"):
                    last_nl = k
            if last_nl != -1:
                tokens.append(text[i : last_nl + 1])
                i = last_nl + 1
                continue
            # Branch 6: \s+(?!\S)
            if j == n:
                tokens.append(text[i:j])
                i = j
                continue
            if j - i >= 2:
                tokens.append(text[i : j - 1])
                i = j - 1
                continue
            # Branch 7: \s+
            tokens.append(text[i:j])
            i = j
            continue

        # Fallback for any unexpected character
        tokens.append(ch)
        i += 1
    return tokens


def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    if len(word) < 2:
        return pairs
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


def _parse_merge_entry(entry: str | Sequence[str]) -> tuple[str, str]:
    if isinstance(entry, str):
        parts = entry.split(" ")
        if len(parts) != 2:
            raise ValueError(f"Invalid BPE merge line {entry!r}")
        return parts[0], parts[1]
    if len(entry) != 2:
        raise ValueError(f"Invalid BPE merge entry {entry!r}")
    return str(entry[0]), str(entry[1])


@dataclass
class Qwen38Tokenizer:
    """Pure-Python Qwen2 byte-level BPE tokenizer matching Qwen3.8-27B configuration."""

    vocab: dict[str, int]
    id_to_token: dict[int, str]
    bpe_ranks: dict[tuple[str, str], int]
    added_tokens: dict[str, int] = field(default_factory=dict)
    special_token_ids: frozenset[int] = field(default_factory=frozenset)
    eos_token_ids: tuple[int, ...] = (IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID)
    pad_token_id: int = ENDOFTEXT_TOKEN_ID
    bos_token_id: int | None = None
    _bpe_cache: dict[str, tuple[str, ...]] = field(default_factory=dict, repr=False)
    _added_pattern: re.Pattern[str] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._id_to_added = {tid: tok for tok, tid in self.added_tokens.items()}
        for tok, tid in self.added_tokens.items():
            if tid not in self.id_to_token:
                self.id_to_token[tid] = tok
        if self.added_tokens:
            ordered = sorted(self.added_tokens.keys(), key=len, reverse=True)
            self._added_pattern = re.compile("(" + "|".join(re.escape(t) for t in ordered) + ")")

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @classmethod
    def from_vocab_merges(
        cls,
        vocab: Mapping[str, int],
        merges: Iterable[str | Sequence[str]],
        *,
        added_tokens: Mapping[str, int] | None = None,
        special_tokens: Iterable[str] | None = None,
        eos_token_ids: tuple[int, ...] = (IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID),
        pad_token_id: int = ENDOFTEXT_TOKEN_ID,
        bos_token_id: int | None = None,
    ) -> Qwen38Tokenizer:
        vocab_map = {str(k): int(v) for k, v in vocab.items()}
        id_to_tok = {v: k for k, v in vocab_map.items()}
        bpe_ranks: dict[tuple[str, str], int] = {}
        rank = 0
        for item in merges:
            if isinstance(item, str) and (not item or item.startswith("#version:")):
                continue
            pair = _parse_merge_entry(item)
            bpe_ranks[pair] = rank
            rank += 1
        added_map = {str(k): int(v) for k, v in (added_tokens or {}).items()}
        for tok, tid in added_map.items():
            id_to_tok[tid] = tok
        if special_tokens is not None:
            special_ids = frozenset(
                added_map[t] for t in special_tokens if t in added_map
            ) | frozenset(eos_token_ids)
        else:
            special_ids = frozenset(added_map.values()) | frozenset(eos_token_ids)
        return cls(
            vocab=vocab_map,
            id_to_token=id_to_tok,
            bpe_ranks=bpe_ranks,
            added_tokens=added_map,
            special_token_ids=special_ids,
            eos_token_ids=eos_token_ids,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
        )

    @classmethod
    def from_files(
        cls,
        tokenizer_json_path: str | Path,
        tokenizer_config_path: str | Path | None = None,
    ) -> Qwen38Tokenizer:
        """Load Qwen3.8 tokenizer from HuggingFace `tokenizer.json` and optional `tokenizer_config.json`."""
        tj = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
        model = tj["model"]
        vocab = {str(k): int(v) for k, v in model["vocab"].items()}
        merges = model["merges"]
        added_tokens: dict[str, int] = {}
        special_names: set[str] = set()
        for entry in tj.get("added_tokens", []):
            content = str(entry["content"])
            tid = int(entry["id"])
            added_tokens[content] = tid
            if entry.get("special", False):
                special_names.add(content)

        eos_ids = [IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID]
        pad_id = ENDOFTEXT_TOKEN_ID
        bos_id: int | None = None
        if tokenizer_config_path is not None:
            tc = json.loads(Path(tokenizer_config_path).read_text(encoding="utf-8"))
            decoder = tc.get("added_tokens_decoder", {})
            for sid, info in decoder.items():
                content = str(info["content"])
                added_tokens[content] = int(sid)
                if info.get("special", False):
                    special_names.add(content)
            eos_tok = tc.get("eos_token")
            pad_tok = tc.get("pad_token")
            bos_tok = tc.get("bos_token")
            if isinstance(eos_tok, str) and eos_tok in added_tokens:
                eos_id = added_tokens[eos_tok]
                if eos_id not in eos_ids:
                    eos_ids.insert(0, eos_id)
            if isinstance(pad_tok, str) and pad_tok in added_tokens:
                pad_id = added_tokens[pad_tok]
            if isinstance(bos_tok, str) and bos_tok in added_tokens:
                bos_id = added_tokens[bos_tok]

        return cls.from_vocab_merges(
            vocab=vocab,
            merges=merges,
            added_tokens=added_tokens,
            special_tokens=special_names,
            eos_token_ids=tuple(eos_ids),
            pad_token_id=pad_id,
            bos_token_id=bos_id,
        )

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        pairs = _get_pairs(word)
        while pairs:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, 10**18))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            idx = 0
            while idx < len(word):
                if idx < len(word) - 1 and word[idx] == first and word[idx + 1] == second:
                    new_word.append(first + second)
                    idx += 2
                else:
                    new_word.append(word[idx])
                    idx += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        self._bpe_cache[token] = word
        return word

    def encode(self, text: str, *, allow_special_tokens: bool = True) -> list[int]:
        """Encode UTF-8 text to token IDs using Qwen2 byte-level BPE."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if not text:
            return []

        chunks: list[tuple[bool, str]]
        if allow_special_tokens and self._added_pattern is not None:
            parts = self._added_pattern.split(text)
            chunks = [(part in self.added_tokens, part) for part in parts if part]
        else:
            chunks = [(False, text)]

        ids: list[int] = []
        for is_added, chunk in chunks:
            if is_added:
                ids.append(self.added_tokens[chunk])
                continue
            for pre_tok in qwen2_pretokenize(chunk):
                byte_encoded = "".join(_BYTE_ENCODER[b] for b in pre_tok.encode("utf-8"))
                for piece in self._bpe(byte_encoded):
                    tid = self.vocab.get(piece)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        # Byte-level BPE fallback: decompose unknown piece into single byte tokens.
                        for ch in piece:
                            if ch in self.vocab:
                                ids.append(self.vocab[ch])
                            else:
                                raise KeyError(f"BPE piece {piece!r} (char {ch!r}) not in vocab")
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode token IDs back to UTF-8 text."""
        out_parts: list[str] = []
        byte_buf: list[int] = []

        def _flush_bytes() -> None:
            if byte_buf:
                out_parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw_id in token_ids:
            if isinstance(raw_id, bool) or isinstance(raw_id, float):
                raise TypeError(
                    f"token_ids must contain integer IDs, got {type(raw_id).__name__}"
                )
            tid = operator.index(raw_id)
            if skip_special_tokens and tid in self.special_token_ids:
                continue
            if tid in self._id_to_added:
                _flush_bytes()
                out_parts.append(self._id_to_added[tid])
                continue
            tok = self.id_to_token.get(tid)
            if tok is None:
                raise KeyError(f"Unknown token id {tid}")
            for ch in tok:
                b = _BYTE_DECODER.get(ch)
                if b is None:
                    _flush_bytes()
                    out_parts.append(ch)
                else:
                    byte_buf.append(b)
        _flush_bytes()
        return "".join(out_parts)


def format_chat_prompt(
    user_prompt: str,
    *,
    system_prompt: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Format a single-turn chat prompt matching Qwen3.8 `tokenizer_config.json` template."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return format_chat_messages(messages, enable_thinking=enable_thinking)


def format_chat_messages(
    messages: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool = False,
) -> str:
    """Format multi-turn OpenAI-style chat messages matching Qwen3.8 ChatML template."""
    if not messages:
        raise ValueError("messages must be non-empty")
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported chat role {role!r}")
        if not isinstance(content, str):
            raise TypeError(f"Message content must be str, got {type(content).__name__}")
        parts.append(f"<|im_start|>{role}\n{content.strip()}<|im_end|>\n")
    if messages[-1].get("role") != "assistant":
        parts.append("<|im_start|>assistant\n")
        parts.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
    return "".join(parts)


class IncrementalTokenDecoder:
    """Streaming token-by-token UTF-8 decoder preserving split multi-byte characters."""

    def __init__(self, tokenizer: Qwen38Tokenizer, *, skip_special_tokens: bool = True) -> None:
        self._tokenizer = tokenizer
        self._skip_special_tokens = bool(skip_special_tokens)
        self._pending_bytes = bytearray()

    @staticmethod
    def _utf8_complete_prefix_len(buf: bytes | bytearray) -> int:
        """Return byte length of the longest prefix ending on complete UTF-8 codepoints."""
        n = len(buf)
        if n == 0:
            return 0
        # Inspect up to the last 3 bytes for an incomplete multi-byte UTF-8 sequence.
        tail_start = max(0, n - 4)
        for i in range(n - 1, tail_start - 1, -1):
            b = buf[i]
            if b < 0x80:
                return i + 1
            if (b & 0xC0) != 0x80:
                # Leading byte of a 2, 3, or 4-byte UTF-8 sequence.
                if (b & 0xE0) == 0xC0:
                    expected = 2
                elif (b & 0xF0) == 0xE0:
                    expected = 3
                elif (b & 0xF8) == 0xF0:
                    expected = 4
                else:
                    return n
                if n - i < expected:
                    return i
                return n
        return n

    def push_token(self, token_id: int) -> str:
        """Decode one token ID incrementally and return newly completed UTF-8 text."""
        if isinstance(token_id, bool) or isinstance(token_id, float):
            raise TypeError(f"token_id must be int, got {type(token_id).__name__}")
        tid = operator.index(token_id)
        if self._skip_special_tokens and tid in self._tokenizer.special_token_ids:
            return ""
        if tid in self._tokenizer._id_to_added:
            prefix = self.flush()
            return prefix + self._tokenizer._id_to_added[tid]
        tok = self._tokenizer.id_to_token.get(tid)
        if tok is None:
            raise KeyError(f"Unknown token id {tid}")

        out_parts: list[str] = []
        for ch in tok:
            b = _BYTE_DECODER.get(ch)
            if b is None:
                if self._pending_bytes:
                    out_parts.append(self.flush())
                out_parts.append(ch)
            else:
                self._pending_bytes.append(b)
        split_at = self._utf8_complete_prefix_len(self._pending_bytes)
        if split_at > 0:
            ready = bytes(self._pending_bytes[:split_at])
            del self._pending_bytes[:split_at]
            out_parts.append(ready.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def flush(self) -> str:
        """Flush any trailing buffered bytes with replacement on truncation."""
        if not self._pending_bytes:
            return ""
        text = bytes(self._pending_bytes).decode("utf-8", errors="replace")
        self._pending_bytes.clear()
        return text


__all__ = [
    "DEFAULT_SPECIAL_TOKENS",
    "ENDOFTEXT_TOKEN_ID",
    "IM_END_TOKEN_ID",
    "IM_START_TOKEN_ID",
    "IncrementalTokenDecoder",
    "Qwen38Tokenizer",
    "THINK_END_TOKEN_ID",
    "THINK_START_TOKEN_ID",
    "bytes_to_unicode",
    "format_chat_messages",
    "format_chat_prompt",
    "qwen2_pretokenize",
]
