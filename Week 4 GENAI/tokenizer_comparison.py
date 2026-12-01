from transformers import AutoTokenizer

TOKENIZERS = {
    "BPE - GPT-2": "gpt2",
    "WordPiece - Multilingual BERT": "bert-base-multilingual-cased",
    "SentencePiece - XLM-R": "xlm-roberta-base",
}

TEXTS = {
    "English": "Artificial intelligence is changing the world.",
    "Telugu": "కృత్రిమ మేధస్సు ప్రపంచాన్ని మారుస్తోంది.",
    "Hindi": "कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है।",
}


def main():
    tokenizers = {}
    for name, model_id in TOKENIZERS.items():
        print(f"Loading {name}...")
        tokenizers[name] = AutoTokenizer.from_pretrained(model_id)

    for language, sentence in TEXTS.items():
        print()
        print(f"LANGUAGE: {language}")
        print(f"INPUT TEXT: {sentence}")

        for name, tokenizer in tokenizers.items():
            token_ids = tokenizer(sentence, add_special_tokens=True)["input_ids"]
            tokens = tokenizer.convert_ids_to_tokens(token_ids)

            print()
            print(name)
            print("Tokens     :", tokens)
            print("Token IDs  :", token_ids)
            print("Token count:", len(token_ids))


if __name__ == "__main__":
    main()