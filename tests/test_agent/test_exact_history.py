"""exact_history: each turn's prompt extends what the model saw and sampled, token for token."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slime.agent.adapters.common import _render_token_ids  # noqa: E402
from slime.agent.adapters.openai import OpenAIAdapter  # noqa: E402
from slime.agent.trajectory import TrajectoryManager, TurnRecord  # noqa: E402
from slime.utils.types import Sample  # noqa: E402

NUM_GPUS = 0
SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]


class ChatMLTokenizer:
    """Whitespace tokenizer with a ChatML template that, like many reasoning templates, drops the
    reasoning of earlier assistant turns when it re-renders a conversation."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {t: i for i, t in enumerate(SPECIAL)}
        self.all_special_ids = list(range(len(SPECIAL)))

    def _id(self, w: str) -> int:
        return self.vocab.setdefault(w, len(self.vocab))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        for t in SPECIAL:
            text = text.replace(t, f" {t} ")
        return [self._id(w) for w in text.replace("\n", " \n ").split(" ") if w]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv[i] for i in ids)

    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=True):
        text = ""
        for m in messages:
            content = m["content"]
            if m["role"] == "assistant" and "</think>" in content:
                content = "<think></think>" + content.split("</think>", 1)[1]  # reasoning stripped
            text += f"<|im_start|>{m['role']}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n<think>\n"
        return self.encode(text)


def _turn(adapter, sid, messages, reply_text, *, finished=True):
    prompt = adapter._prompt_ids(sid, messages, None)
    out = adapter.tokenizer.encode(reply_text + ("<|im_end|>" if finished else ""))
    adapter._remember(sid, messages, prompt, out)
    return prompt, out


def test_second_turn_extends_first_turn_tokens_exactly():
    tok = ChatMLTokenizer()
    ad = OpenAIAdapter(tokenizer=tok, sglang_url="http://x", exact_history=True)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    p1, o1 = _turn(ad, "s", msgs, "plan it </think> run ls")
    assert p1 == _render_token_ids(msgs, tok, tools=None)

    msgs2 = msgs + [
        {"role": "assistant", "content": "plan it </think> run ls<|im_end|>"},
        {"role": "user", "content": "out"},
    ]
    p2, _ = _turn(ad, "s", msgs2, "done")
    assert p2[: len(p1) + len(o1)] == p1 + o1  # reasoning ("plan it") kept, nothing re-rendered
    assert tok.decode(p2[len(p1) + len(o1) :]) == tok.decode(
        tok.encode("\n<|im_start|>user\nout<|im_end|>\n<|im_start|>assistant\n<think>\n")
    )
    # the plain re-render strips the reasoning: what the model would see without exact_history
    assert p2 != _render_token_ids(msgs2, tok, tools=None)


def test_agent_that_drops_the_failed_reply_still_extends():
    """A harness may leave a rejected reply out of its history and send only the feedback."""
    tok = ChatMLTokenizer()
    ad = OpenAIAdapter(tokenizer=tok, sglang_url="http://x", exact_history=True)
    msgs = [{"role": "user", "content": "task"}]
    p1, o1 = _turn(ad, "s", msgs, "no action")
    p2, _ = _turn(ad, "s", msgs + [{"role": "user", "content": "format error"}], "x")
    assert p2[: len(p1) + len(o1)] == p1 + o1


def test_cut_turn_gets_its_end_token():
    tok = ChatMLTokenizer()
    ad = OpenAIAdapter(tokenizer=tok, sglang_url="http://x", exact_history=True)
    msgs = [{"role": "user", "content": "task"}]
    p1, o1 = _turn(ad, "s", msgs, "long thought", finished=False)
    p2, _ = _turn(ad, "s", msgs + [{"role": "user", "content": "too long"}], "x")
    assert p2[: len(p1) + len(o1)] == p1 + o1
    assert p2[len(p1) + len(o1)] == tok.vocab["<|im_end|>"]


def test_edited_history_falls_back_to_render():
    tok = ChatMLTokenizer()
    ad = OpenAIAdapter(tokenizer=tok, sglang_url="http://x", exact_history=True)
    _turn(ad, "s", [{"role": "user", "content": "task"}], "a")
    edited = [{"role": "user", "content": "other task"}, {"role": "user", "content": "b"}]
    assert ad._prompt_ids("s", edited, None) == _render_token_ids(edited, tok, tools=None)


def test_off_by_default_renders_every_turn():
    tok = ChatMLTokenizer()
    ad = OpenAIAdapter(tokenizer=tok, sglang_url="http://x")
    msgs = [{"role": "user", "content": "task"}]
    _turn(ad, "s", msgs, "plan </think> a")
    msgs2 = msgs + [{"role": "assistant", "content": "plan </think> a"}, {"role": "user", "content": "o"}]
    assert ad._prompt_ids("s", msgs2, None) == _render_token_ids(msgs2, tok, tools=None)


def test_exact_turns_make_one_training_sample():
    tok = ChatMLTokenizer()
    ad = OpenAIAdapter(tokenizer=tok, sglang_url="http://x", exact_history=True)
    mgr = TrajectoryManager()
    msgs = [{"role": "user", "content": "task"}]
    for i in range(4):
        p, o = _turn(ad, "s", msgs, f"think{i} </think> act{i}")
        reply = {"role": "assistant", "content": f"think{i} </think> act{i}"}
        mgr.record_turn("s", turn=TurnRecord(p, o, "stop", [0.0] * len(o)), prompt_messages=msgs, response_message=reply)
        msgs = msgs + [reply, {"role": "user", "content": f"obs{i}"}]
    samples = mgr.get_trajectory("s", base_sample=Sample(index=0))
    assert len(samples) == 1
    assert sum(samples[0].loss_mask) == sum(len(tok.encode(f"think{i} </think> act{i}<|im_end|>")) for i in range(4))


def test_dropped_reply_branches_merge_into_one_sample():
    """mini-swe-agent drops a rejected reply from its messages: the message tree branches, but the
    tokens still extend, so merge_prefix_samples returns one sample training both replies."""
    from slime.agent.adapters.common import merge_prefix_samples

    tok = ChatMLTokenizer()
    ad = OpenAIAdapter(tokenizer=tok, sglang_url="http://x", exact_history=True)
    mgr = TrajectoryManager()
    msgs = [{"role": "user", "content": "task"}]
    p1, o1 = _turn(ad, "s", msgs, "bad two actions")
    mgr.record_turn("s", turn=TurnRecord(p1, o1, "stop", [-0.1] * len(o1)), prompt_messages=msgs,
                    response_message={"role": "assistant", "content": "bad two actions"})
    msgs2 = msgs + [{"role": "user", "content": "format error"}]  # rejected reply left out
    p2, o2 = _turn(ad, "s", msgs2, "good action")
    mgr.record_turn("s", turn=TurnRecord(p2, o2, "stop", [-0.2] * len(o2)), prompt_messages=msgs2,
                    response_message={"role": "assistant", "content": "good action"})
    samples = mgr.get_trajectory("s", base_sample=Sample(index=0))
    assert len(samples) == 2  # the message tree alone gives two segments

    merged = merge_prefix_samples(samples)
    assert merged is not None
    assert merged.tokens == p2 + o2
    assert sum(merged.loss_mask) == len(o1) + len(o2)  # both sampled replies trained
    start = len(merged.tokens) - merged.response_length
    trained = [merged.tokens[start + j] for j, m in enumerate(merged.loss_mask) if m]
    assert trained == o1 + o2
    assert sorted(set(merged.rollout_log_probs) - {0.0}) == [-0.2, -0.1]


def test_merge_refuses_non_prefix_segments():
    from slime.agent.adapters.common import merge_prefix_samples

    a = Sample(index=0, tokens=[1, 2, 3], response_length=1, loss_mask=[1], rollout_log_probs=[-0.1])
    b = Sample(index=0, tokens=[1, 9, 3, 4], response_length=2, loss_mask=[0, 1], rollout_log_probs=[0.0, -0.1])
    assert merge_prefix_samples([a, b]) is None
