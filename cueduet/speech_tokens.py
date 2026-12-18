"""Canonical codec content plus optional EOS; never filter malformed content."""


def canonical_speech(tokens, backbone):
    codes = list(tokens)
    if any(type(t) is not int for t in codes):
        raise ValueError("Speech tokens must be integers")
    if backbone == "fun":
        prefix = 0
        while prefix < len(codes) and codes[prefix] == 6561:
            prefix += 1
        if prefix not in (0, 10):
            raise ValueError("Expected one 10-token Fun speech BOS group")
        codes = codes[prefix:]
        eos = 6562
        if eos in codes:
            end = codes.index(eos)
            if any(t != 6563 for t in codes[end + 1 :]):
                raise ValueError("Non-padding tokens after Fun speech EOS")
            codes = codes[: end + 1]
    elif backbone == "minicpm":
        eos = 6561
    else:
        raise ValueError("Unknown speech backbone")
    content = codes[:-1] if codes and codes[-1] == eos else codes
    if any(not 0 <= t < 6561 for t in content):
        raise ValueError("Unexpected structural token inside speech content")
    return codes
