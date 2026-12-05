import re
from prepare import tag_with_treetagger


def treetagger_to_words(text):
    """
    Преобразует вывод TreeTagger в формат words,
    ожидаемый rule-based алгоритмом Ионова.
    """
    tagged = tag_with_treetagger(text, lang="ru")

    words = []
    offset = 0

    for token, pos, lemma in tagged:
        match = re.search(re.escape(token), text[offset:])
        if not match:
            continue

        token_offset = offset + match.start()
        offset = token_offset + len(token)

        words.append([
            token,     # wordform
            lemma,     # lemma
            pos,       # tag (ПОКА сыро)
            1.0,       # prob
            token_offset
        ])

    return words