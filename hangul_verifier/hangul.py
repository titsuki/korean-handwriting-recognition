"""Unicode-stable syllable representation shared by every execution path."""
import unicodedata


class InputError(ValueError):
    def __init__(self, code, message, field='expected_char', status=422):
        super().__init__(message)
        self.code, self.message, self.field, self.status = code, message, field, status


def normalize_expected(value):
    if not isinstance(value,str) or not 1 <= len(value) <= 64:
        raise InputError('invalid_expected_char','期待する文字にはハングルの完成音節1文字を指定してください。')
    value=unicodedata.normalize('NFC',value)
    if len(value)!=1 or not 0xAC00 <= ord(value) <= 0xD7A3:
        raise InputError('invalid_expected_char','期待する文字にはハングルの完成音節1文字を指定してください。')
    return value


def decompose(value):
    s=ord(normalize_expected(value))-0xAC00
    return s//588,(s%588)//28,s%28


def compose(cho,jung,jong):
    if not (0<=cho<19 and 0<=jung<21 and 0<=jong<28):
        raise ValueError('Invalid Hangul component indices')
    return chr(0xAC00+cho*588+jung*28+jong)


def component_distance(a,b):
    return sum(x!=y for x,y in zip(decompose(a),decompose(b)))
