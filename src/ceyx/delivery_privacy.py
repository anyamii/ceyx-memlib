"""Dependency-free delivery classifier shared with the relay."""
import hashlib
from pathlib import Path
import re
from unicodedata import normalize

RULES_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

SENSITIVE = re.compile(r'SEX|\u4eb2\u5bc6|做爱|性爱', re.I)
_WORK_INTIMACY = re.compile(r'\u4eb2\u5bc6(?:过滤|不主动|词表|标记|闸)')


def has_sensitive_text(text):
    return bool(SENSITIVE.search(_WORK_INTIMACY.sub(' ', text)))


def is_intimate(row):
    """Honor existing labels and the frozen P16 masked-summary marker."""
    return (row.get("domain") == "intimacy"
            or row.get("intimacy") == "intimate"
            or (row.get("summary") or "").strip() == "\u4eb2\u5bc6内容")


_STICKER = re.compile(r':[\w+.-]+:')
_PRIVATE_INTERACTION = re.compile(
    r'做爱|性爱|高潮|阴茎|阴道|乳头|射精|骚话|调教|性交|自慰|性行为|\bsex\b'
    r'|脱光|裸睡|裸身|裸体|光着(?:身子|身|睡)|敏感点'
    r'|咬.{0,4}(?:屁股|耳朵|脖子|尾巴)|屁股.{0,6}(?:拍|巴掌)|(?:拍|打).{0,4}屁股'
    r'|(?:后背|腰|大腿|胸口).{0,12}(?:往下摸|一路摸|抚摸)'
    r'|(?:舔|揉|摸|含住).{0,4}(?:乳房|胸部|阴部|下唇|乳头)|舌头探进', re.I)


def _without_stickers(text):
    parts = []
    end = 0
    for match in _STICKER.finditer(text):
        if match.start() < end:
            continue
        parts.append(text[end:match.start()])
        parts.append(' ')
        end = match.end()
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
        if text[start:start + 1] == '(':
            depth = 1
            for i in range(start + 1, len(text)):
                depth += (text[i] == '(') - (text[i] == ')')
                if depth == 0:
                    end = i + 1
                    break
    return ''.join(parts) + text[end:]


def delivery_intimacy(row):
    """Honor frozen privacy labels and inspect every text field that can reach delivery."""
    if is_intimate(row):
        return True
    for key in ('quote', 'title', 'section_title', 'summary'):
        text = _without_stickers(normalize('NFKC', row.get(key) or ''))
        if _PRIVATE_INTERACTION.search(text) or has_sensitive_text(text):
            return True
    return False
