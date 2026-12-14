"""Text features that can change the meaning of an otherwise similar record."""
import re
from unicodedata import normalize


_DATE = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_NUMBER = re.compile(
    r"[+−-]?\d+(?:,\d{3})*(?:\.\d+)?"
    r"|[零〇一二两三四五六七八九十百千万亿]+(?=[年月日号万亿元])"
)
_CORRECTION_WORD = re.compile(
    r"不再|不要|没有|别再|不能|不会|并非|改成|改为|不是|"
    r"不|没|别|未|无|前天|昨天|今天|明天|后天|昨日|今日|明日"
    r"|\b(?:not|no|never|cannot|\w+n['’]t)\b"
)


def correction_signature(text):
    text = normalize("NFKC", text).casefold()
    # Treat separator-only changes in a complete date as formatting.
    text = _DATE.sub(r"\1年\2月\3日", text)
    numbers = tuple(match[0].replace(",", "").replace("−", "-")
                    for match in _NUMBER.finditer(text))
    words = tuple(match[0].replace("’", "'") for match in _CORRECTION_WORD.finditer(text))
    return numbers, words
