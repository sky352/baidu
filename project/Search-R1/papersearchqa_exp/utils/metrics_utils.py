import math
import re
import string


def normalize_answer(s: str):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    norm_pred = normalize_answer(prediction)
    return any(normalize_answer(ga) == norm_pred for ga in golden_answers)


def f1_score(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    pred_tokens = normalize_answer(prediction).split()
    best_f1 = 0.0
    for ga in golden_answers:
        ga_tokens = normalize_answer(ga).split()
        common = set(pred_tokens) & set(ga_tokens)
        if not common:
            continue
        precision = len(common) / len(pred_tokens) if pred_tokens else 0.0
        recall = len(common) / len(ga_tokens) if ga_tokens else 0.0
        if precision + recall == 0:
            continue
        best_f1 = max(best_f1, 2 * precision * recall / (precision + recall))
    return best_f1


def strip_information_blocks(text: str):
    return re.sub(r"<information>.*?</information>", "", text, flags=re.DOTALL)


def extract_think_text(text: str):
    matches = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    return "\n".join(match.strip() for match in matches if match.strip())


def count_tokens(text: str, tokenizer):
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def compute_generated_tokens(text: str, tokenizer):
    return count_tokens(strip_information_blocks(text), tokenizer)


def compute_reasoning_tokens(text: str, tokenizer):
    return count_tokens(extract_think_text(text), tokenizer)


def compute_cost(num_searches, num_docs_accessed, reasoning_tokens, w_search, w_docs, w_reasoning):
    return (
        w_search * num_searches
        + w_docs * num_docs_accessed
        + w_reasoning * reasoning_tokens
    )


def compute_efficiency(f1, cost):
    if cost <= 0:
        return float(f1)
    denom = math.log1p(cost)
    if denom <= 0:
        return float(f1)
    return float(f1) / denom
