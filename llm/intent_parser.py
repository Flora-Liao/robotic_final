"""Intent -> target object classes with a small local LLM (shared by the benchmark and the ROS node).

parse(text) -> {"intent": "navigate"|"none", "affordance": str, "candidates": [class, ...] (most preferred first),
                "reply_arrive": str}
Only classes from CLASSES are allowed (= semantic_vocab.yaml canonical classes).
"""
import json
import re
import time

CLASSES = ['chair', 'sofa', 'bed', 'bench', 'table', 'cabinet', 'refrigerator',
           'water_dispenser', 'kettle', 'bottle', 'cup']

SYSTEM = f"""You are the intent parser of an indoor service robot. The robot can only drive to objects of these classes:
{', '.join(CLASSES)}.
Given what the user says (Chinese or English), decide which object(s) would satisfy the need and answer with ONE JSON
object only, no other text:
{{"intent": "navigate" or "none",
  "affordance": short description of the needed function (e.g. "可坐或可躺", "可取水"),
  "candidates": list of classes from the allowed list, best first (most suitable / easiest to find first),
  "reply_arrive": one short friendly sentence in Traditional Chinese the robot says when it has ARRIVED next to the
                  object. The robot only guides the user there: describe where the thing is / invite the user to use
                  it; never claim the robot did the task (NOT "水裝好了", "我幫你放好了")}}
Rules:
- Use ONLY the allowed class names, spelled exactly. Never invent classes.
- If the user names an object directly, put that class first.
- If the user states a need (tired, thirsty, ...), list every allowed class that satisfies it, best first.
- If the user rejects something ("不要沙發"), do not include it.
- Storing / putting things away -> cabinet. Sleeping -> bed first. Somewhere to write, eat or put things down -> table.
- If no allowed class can help (or it is not a request to go somewhere), use intent "none" and an empty candidates list,
  and reply_arrive explains politely that the robot cannot help with that. Do not guess unrelated objects
  (e.g. washing hands or a toilet is NOT a water dispenser or cabinet)."""

FEWSHOT = [
    ("帶我去冰箱", {"intent": "navigate", "affordance": "冰箱", "candidates": ["refrigerator"],
                  "reply_arrive": "冰箱在這裡。"}),
    ("I want to rest for a bit", {"intent": "navigate", "affordance": "可坐或可躺",
                                  "candidates": ["sofa", "bed", "chair", "bench"],
                                  "reply_arrive": "我帶你過來了，請在這邊休息一下。"}),
    ("我想喝水", {"intent": "navigate", "affordance": "可取水",
                "candidates": ["water_dispenser", "kettle", "bottle", "cup"],
                "reply_arrive": "水在這邊，你可以裝水了。"}),
    ("幫我關窗戶", {"intent": "none", "affordance": "", "candidates": [],
                  "reply_arrive": "抱歉，我沒辦法幫忙關窗戶。"}),
]


def build_messages(text):
    msgs = [{"role": "system", "content": SYSTEM}]
    for u, a in FEWSHOT:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": json.dumps(a, ensure_ascii=False)})
    msgs.append({"role": "user", "content": text})
    return msgs


def extract_json(raw):
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def sanitize(d):
    """Keep only allowed classes (dedup, order kept); fill missing fields."""
    if not isinstance(d, dict):
        return None
    c = [x for x in d.get('candidates', []) if isinstance(x, str)]
    c = [x.strip().lower().replace(' ', '_') for x in c]
    c = list(dict.fromkeys(x for x in c if x in CLASSES))
    return {"intent": "navigate" if c else "none", "affordance": str(d.get('affordance', '')),
            "candidates": c, "reply_arrive": str(d.get('reply_arrive', ''))}


class LLMIntentParser:
    def __init__(self, model_id, device='cuda', max_new_tokens=160):
        import torch
        torch.cuda.init()
        import transformers as T
        self.torch = torch
        self.model_id = model_id
        self.max_new = max_new_tokens
        t = time.time()
        self.tok = T.AutoTokenizer.from_pretrained(model_id)
        model = None
        for cls_name in ('AutoModelForCausalLM', 'AutoModelForMultimodalLM', 'AutoModelForImageTextToText'):
            cls = getattr(T, cls_name, None)
            if cls is None:
                continue
            try:
                model = cls.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device)
                break
            except (ValueError, KeyError):
                continue
        if model is None:
            raise RuntimeError(f'cannot load {model_id}')
        self.model = model.eval()
        self.load_s = time.time() - t

    def raw(self, text):
        msgs = build_messages(text)
        kw = {}
        try:   # Qwen3 / 3.5: disable "thinking" for fast, direct JSON
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors='pt').to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id, **kw)
        return self.tok.decode(out[0][ids['input_ids'].shape[1]:], skip_special_tokens=True)

    def parse(self, text):
        t = time.time()
        r = self.raw(text)
        d = sanitize(extract_json(r))
        return d, r, time.time() - t
