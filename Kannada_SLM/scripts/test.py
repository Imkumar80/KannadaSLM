from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("rumik-ai/rumik-oss-1", trust_remote_code=True)
print(len(tok))                      # 277404
print(tok.convert_ids_to_tokens([261008, 277391, 277392]))
print(len(tok.get_added_vocab()))    # should be ~16400+ (mostly audio units)

added = tok.get_added_vocab()
control_tokens = {k: v for k, v in added.items() if not (k.startswith("<") and k[1:-1].replace("_","").isdigit())}
print(len(control_tokens))
for k in sorted(control_tokens, key=lambda x: added[x]):
    print(added[k], k)