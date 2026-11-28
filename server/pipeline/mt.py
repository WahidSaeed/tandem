import re

from openai import OpenAI

from .prompt import SYSTEM_PROMPT, WAIT, build_input

_PREFIX = re.compile(r"^\s*(translation|übersetzung|here is the translation)\s*:\s*", re.I)


def clean(text: str) -> str:
    """Last-resort cleanup of chatty model output. The distilled model should not need it;
    eval.py scores the RAW output so this does not hide base-model failures."""
    text = (text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if WAIT in text:
        return WAIT
    text = _PREFIX.sub("", text).splitlines()[0].strip() if text else ""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”„":
        text = text[1:-1].strip()
    return text


class MT:
    def __init__(self, s):
        self.s = s
        self.client = OpenAI(base_url=s.mt_base_url, api_key=s.mt_api_key)

    def raw(self, user_input: str, model: str | None = None) -> str:
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if self.s.mt_disable_thinking else None
        resp = self.client.chat.completions.create(
            model=model or self.s.mt_model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": user_input}],
            temperature=0.0,
            max_tokens=self.s.mt_max_tokens,
            extra_body=extra,
        )
        return resp.choices[0].message.content or ""

    def translate(self, direction: str, said_so_far: str, translated_so_far: str,
                  pending: str, final: bool) -> str:
        out = clean(self.raw(build_input(direction, said_so_far, translated_so_far, pending, final)))
        if final and out == WAIT:
            return ""
        return out
