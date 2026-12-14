"""Мост TokenEnforcer -> MLX logits processor без зависимости от PyTorch.
Алгоритм построения tokenizer data следует интеграции transformers проекта
https://github.com/noamgat/lm-format-enforcer (MIT).
"""


def tokenizer_data(tokenizer):
    from lmformatenforcer import TokenEnforcerTokenizerData

    # MLX wrapper exposes its underlying HF tokenizer through _tokenizer.
    hf = tokenizer._tokenizer
    zero = hf.encode("0", add_special_tokens=False)[-1]
    special = set(hf.all_special_ids)
    regular = []
    for i in range(len(hf)):
        if i in special:
            continue
        after = hf.decode([zero, i])[1:]
        single = hf.decode([i])
        regular.append((i, after, len(after) > len(single)))
    eos = list(tokenizer.eos_token_ids)
    return TokenEnforcerTokenizerData(
        regular, lambda ids: hf.decode(ids).rstrip("�"), eos, False, len(hf)
    )


def make_processor(data, schema):
    import mlx.core as mx
    from lmformatenforcer import JsonSchemaParser, TokenEnforcer
    from lmformatenforcer.characterlevelparser import CharacterLevelParserConfig

    enforcer = TokenEnforcer(
        data,
        JsonSchemaParser(
            schema, config=CharacterLevelParserConfig(alphabet=data.tokenizer_alphabet)
        ),
    )

    def process(history, logits):
        allowed = enforcer.get_allowed_tokens(history.tolist()).allowed_tokens
        mask = mx.full(logits.shape, -float("inf"), dtype=logits.dtype)
        mask[..., mx.array(allowed)] = 0
        return logits + mask

    return process
