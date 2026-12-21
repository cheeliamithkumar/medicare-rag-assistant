from rag.ingest import clean_text, is_table_of_contents, split_words


def test_split_words_overlap():
    words = " ".join(str(i) for i in range(10))
    pieces = split_words(words, size=4, overlap=1)
    assert pieces[0] == "0 1 2 3"
    assert pieces[1].startswith("3")  # 1 word of overlap
    assert pieces[-1].split()[-1] == "9"  # nothing is lost at the end


def test_split_words_short_text_is_one_chunk():
    assert split_words("a b c", size=10, overlap=2) == ["a b c"]


def test_clean_text_joins_hyphenated_words():
    assert clean_text("medi-\ncare   plan") == "medicare plan"


def test_contents_page_detected():
    toc = " ".join(f"Topic {i} .............. {i}" for i in range(6))
    assert is_table_of_contents(toc)
    assert not is_table_of_contents("Part D covers prescription drugs. Plans have a formulary.")
