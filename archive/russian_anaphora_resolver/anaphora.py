#!/usr/bin/python
#coding: utf-8
# An@phora resolution
from .lemmatizer import lemmatizer_treetagger
from .lemmatizer import GetGroups
import os

def resolve_anaphora(text: str, window: int = 23):
    """
    Rule-based Russian anaphora resolution.
    Returns a list of dicts with keys:
    - anaphora_token
    - anaphora_offset
    - anaphora_length
    - anaphora_type
    - antecedent_token
    - antecedent_offset
    - antecedent_length
    """
    pronouns = []
    reflexives = []
    relatives = []

    base_dir = os.path.dirname(__file__)

    with open(os.path.join(base_dir, 'prons.txt'), 'r', encoding='utf-8') as f:
        for line in f:
            pronouns.append(line.strip())

    with open(os.path.join(base_dir, 'reflexives.txt'), 'r', encoding='utf-8') as f:
        for line in f:
            reflexives.append(line.strip())

    with open(os.path.join(base_dir, 'relatives.txt'), 'r', encoding='utf-8') as f:
        for line in f:
            relatives.append(line.strip())

    # DEBUG prints for loaded resource words
    print("DEBUG pronouns:", pronouns)
    print("DEBUG reflexives:", reflexives)
    print("DEBUG relatives:", relatives)

    anaphora_count = 0
    curOffset = 0
    results = []

    res = text.replace(' ее', ' её')
    processed, text_len, word_feats = lemmatizer_treetagger(text)
    # DEBUG print for lemmatizer output
    print("DEBUG processed:", processed)
    words = []

    for i in processed:
        found = False
        token, lemma, tag, prob, offset = i[:5]
        words.append(i)
        # DEBUG print for each token processed
        print("DEBUG token, lemma, tag, offset:", token, lemma, tag, offset)
        if len(words) > window:
            dif = len(words) - window
            words = words[dif:]
        if lemma in pronouns:
            ab = GetGroups(words)
            previous_nouns = [word for word in ab if word[2].startswith('N') and not '.' in word[0] or word[2].startswith('F') or word[2].startswith('C')]
            if lemma == "его" and tag.startswith('R'):
                clause = 0
                for w in reversed(previous_nouns):
                    if w[2].startswith('F') or w[2].startswith('C'):
                        clause = 1
                        continue
                    if clause == 1 and w[2].startswith('N'):
                        if w[2][4] != "F" and w[2][3] == tag[2]:
                            anaphora_count += 1
                            antecedent = (w[0], w[4], w[5])
                            anaphora = (token, offset, len(token), 'pronoun', anaphora_count)
                            results.append({
                                "anaphora_token": token,
                                "anaphora_offset": offset,
                                "anaphora_length": len(token),
                                "anaphora_type": 'pronoun',
                                "antecedent_token": w[0],
                                "antecedent_offset": w[4],
                                "antecedent_length": w[5],
                            })
                            break
                continue
            elif lemma == "он" or lemma == "она" or lemma == 'они' or lemma == 'их' or lemma == 'оно':
                if token == "Ним":
                    continue
                if tag[3] == "F":
                    clause = 0
                    for w in reversed(previous_nouns):
                        if w[2].startswith('F') or w[2].startswith('C'):
                            clause = 1
                            continue
                        if clause == 1 and w[2].startswith('N'):
                            if w[2][4] == "F":
                                if w[2][2] == "N" and w[2][5] == "A" and w[2][3] == tag[2]:
                                    anaphora_count += 1
                                    antecedent = (w[0], w[4], w[5])
                                    anaphora = (token, offset, len(token), 'pronoun', anaphora_count)
                                    results.append({
                                        "anaphora_token": token,
                                        "anaphora_offset": offset,
                                        "anaphora_length": len(token),
                                        "anaphora_type": 'pronoun',
                                        "antecedent_token": w[0],
                                        "antecedent_offset": w[4],
                                        "antecedent_length": w[5],
                                    })
                                    found = True
                                    break
                    if found == False:
                        clause = 0
                        for w in reversed(previous_nouns):
                            if w[2].startswith('F') or w[2].startswith('C'):
                                clause = 1
                                continue
                            if clause == 1 and w[2].startswith('N'):
                                if w[2][4] == "F" and w[2][3] == tag[2]:
                                    anaphora_count += 1
                                    antecedent = (w[0], w[4], w[5])
                                    anaphora = (token, offset, len(token), 'pronoun', anaphora_count)
                                    results.append({
                                        "anaphora_token": token,
                                        "anaphora_offset": offset,
                                        "anaphora_length": len(token),
                                        "anaphora_type": 'pronoun',
                                        "antecedent_token": w[0],
                                        "antecedent_offset": w[4],
                                        "antecedent_length": w[5],
                                    })
                                    break
                if tag[3] != "F":
                    clause = 0
                    for w in reversed(previous_nouns):
                        if w[2].startswith('F') or w[2].startswith('C'):
                            clause = 1
                            continue
                        if clause == 1 and w[2].startswith('N'):
                            # TreeTagger-compatible noun–pronoun agreement check
                            if (
                                w[2].startswith("N")
                                and tag.startswith("PRON")
                                and word_feats.get(w[4], {}).get("gender") == word_feats.get(offset, {}).get("gender")
                                and word_feats.get(w[4], {}).get("number") == word_feats.get(offset, {}).get("number")
                            ):
                                if tag[1] == "N" and tag[2] == "S" and w[2][4] != tag[3] and w[2][4] != "C":
                                    continue
                                anaphora_count += 1
                                antecedent = (w[0], w[4], w[5])
                                anaphora = (token, offset, len(token), 'pronoun', anaphora_count)
                                results.append({
                                    "anaphora_token": token,
                                    "anaphora_offset": offset,
                                    "anaphora_length": len(token),
                                    "anaphora_type": 'pronoun',
                                    "antecedent_token": w[0],
                                    "antecedent_offset": w[4],
                                    "antecedent_length": w[5],
                                })
                                found = True
                                break
                    if found == False:
                        clause = 0
                        for w in reversed(previous_nouns):
                            if w[2].startswith('F') or w[2].startswith('C'):
                                clause = 1
                                continue
                            if clause == 1 and w[2].startswith('N'):
                                if w[2][3] == tag[2]:
                                    if tag[2] == 'S' and w[2][4] == "F":
                                        continue
                                    if tag[1] == "N" and tag[2] == "S" and w[2][4] != tag[3] and w[2][4] != "C":
                                        continue
                                    anaphora_count += 1
                                    antecedent = (w[0], w[4], w[5])
                                    anaphora = (token, offset, len(token), 'pronoun', anaphora_count)
                                    results.append({
                                        "anaphora_token": token,
                                        "anaphora_offset": offset,
                                        "anaphora_length": len(token),
                                        "anaphora_type": 'pronoun',
                                        "antecedent_token": w[0],
                                        "antecedent_offset": w[4],
                                        "antecedent_length": w[5],
                                    })
                                    break
                continue

            elif lemma == "мой":
                previous_pronouns = [word for word in ab if word[2].startswith('E') and word[2][5] == "1" and not '.' in word[0]]
                for w in reversed(previous_pronouns):
                    if tag[2] == "S" and w[2][2] == "P":
                        continue
                    anaphora_count += 1
                    antecedent = (w[0], w[4], w[5])
                    anaphora = (token, offset, len(token), 'pronoun', anaphora_count)
                    results.append({
                        "anaphora_token": token,
                        "anaphora_offset": offset,
                        "anaphora_length": len(token),
                        "anaphora_type": 'pronoun',
                        "antecedent_token": w[0],
                        "antecedent_offset": w[4],
                        "antecedent_length": w[5],
                    })
                    break
                continue

            else:
                for w in reversed(previous_nouns):
                    if w[2][3] == 'P' and tag[2] == 'P':
                        anaphora_count += 1
                        antecedent = (w[0], w[4], w[5])
                        anaphora = (token, offset, len(token), 'pronoun', anaphora_count)
                        results.append({
                            "anaphora_token": token,
                            "anaphora_offset": offset,
                            "anaphora_length": len(token),
                            "anaphora_type": 'pronoun',
                            "antecedent_token": w[0],
                            "antecedent_offset": w[4],
                            "antecedent_length": w[5],
                        })
                        break
                    if w[2][3] == 'S' and tag[2] == 'S':
                        if w[2][4] == "F" and tag[3] == "F":
                            anaphora_count += 1
                            antecedent = (w[0], w[4], w[5])
                            anaphora = (token, offset, len(token), 'pronoun', anaphora_count)
                            results.append({
                                "anaphora_token": token,
                                "anaphora_offset": offset,
                                "anaphora_length": len(token),
                                "anaphora_type": 'pronoun',
                                "antecedent_token": w[0],
                                "antecedent_offset": w[4],
                                "antecedent_length": w[5],
                            })
                            break
                        if w[2][4] != "F" and tag[3] != "F":
                            anaphora_count += 1
                            antecedent = (w[0], w[4], w[5])
                            anaphora = (token, offset, len(token), 'pronoun', anaphora_count)
                            results.append({
                                "anaphora_token": token,
                                "anaphora_offset": offset,
                                "anaphora_length": len(token),
                                "anaphora_type": 'pronoun',
                                "antecedent_token": w[0],
                                "antecedent_offset": w[4],
                                "antecedent_length": w[5],
                            })
                            break

        elif lemma in reflexives:
            ab = GetGroups(words)
            previous_nouns = [word for word in ab if word[2].startswith('N') or word[2].startswith('E') and not '.' in word[0]]
            if lemma == "себе":
                if len(words) >= 2 and words[-2][1] == 'сам':
                    continue
                previous_nouns = previous_nouns[:-1]
                for w in reversed(previous_nouns):
                    if w[0] != "что" and w[0] != "Что":
                        anaphora_count += 1
                        antecedent = (w[0], w[4], w[5])
                        anaphora = (token, offset, len(token), 'reflexive', anaphora_count)
                        results.append({
                            "anaphora_token": token,
                            "anaphora_offset": offset,
                            "anaphora_length": len(token),
                            "anaphora_type": 'reflexive',
                            "antecedent_token": w[0],
                            "antecedent_offset": w[4],
                            "antecedent_length": w[5],
                        })
                        break
            elif lemma == "свой":
                for w in reversed(previous_nouns):
                    # безопасная проверка: работаем только с именными группами
                    if w[2] == "NP":
                        if w[0] != "что" and w[0] != "Что":
                            anaphora_count += 1
                            antecedent = (w[0], w[4], w[5])
                            results.append({
                                "anaphora_token": token,
                                "anaphora_offset": offset,
                                "anaphora_length": len(token),
                                "anaphora_type": 'reflexive',
                                "antecedent_token": w[0],
                                "antecedent_offset": w[4],
                                "antecedent_length": w[5],
                            })
                            break

        elif lemma in relatives:
            ab = GetGroups(words)
            previous_nouns = [word for word in ab if word[2].startswith('N') or word[2].startswith('Fc')]
            comma = 0
            for w in reversed(previous_nouns):
                if w[0] == ',':
                    comma = 1
                    continue
                if comma == 1:
                    if w[2].startswith('N'):
                        if w[2][3] == 'P':
                            if tag[2] == 'P' or token == "которым":
                                anaphora_count += 1
                                antecedent = (w[0], w[4], w[5])
                                anaphora = (token, offset, len(token), 'relative', anaphora_count)
                                results.append({
                                    "anaphora_token": token,
                                    "anaphora_offset": offset,
                                    "anaphora_length": len(token),
                                    "anaphora_type": 'relative',
                                    "antecedent_token": w[0],
                                    "antecedent_offset": w[4],
                                    "antecedent_length": w[5],
                                })
                                break
                        if w[2][3] == 'S' and tag[2] == 'S':
                            if w[2][4] == "F" and tag[3] == "F":
                                anaphora_count += 1
                                antecedent = (w[0], w[4], w[5])
                                anaphora = (token, offset, len(token), 'relative', anaphora_count)
                                results.append({
                                    "anaphora_token": token,
                                    "anaphora_offset": offset,
                                    "anaphora_length": len(token),
                                    "anaphora_type": 'relative',
                                    "antecedent_token": w[0],
                                    "antecedent_offset": w[4],
                                    "antecedent_length": w[5],
                                })
                                break
                            if w[2][4] != "F" and tag[3] != "F":
                                anaphora_count += 1
                                antecedent = (w[0], w[4], w[5])
                                anaphora = (token, offset, len(token), 'relative', anaphora_count)
                                results.append({
                                    "anaphora_token": token,
                                    "anaphora_offset": offset,
                                    "anaphora_length": len(token),
                                    "anaphora_type": 'relative',
                                    "antecedent_token": w[0],
                                    "antecedent_offset": w[4],
                                    "antecedent_length": w[5],
                                })
                                break

    return results

if __name__ == "__main__":
    raise RuntimeError("This module is import-only. Use the resolve_anaphora() function.")