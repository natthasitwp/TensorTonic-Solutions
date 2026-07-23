import numpy as np
from typing import List, Dict

class SimpleTokenizer:
    """
    A word-level tokenizer with special tokens.
    """
    
    def __init__(self):
        self.word_to_id: Dict[str, int] = {}
        self.id_to_word: Dict[int, str] = {}
        self.vocab_size = 0
        
        # Special tokens
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
    
    def build_vocab(self, texts: List[str]) -> None:
        """
        Build vocabulary from a list of texts.
        Add special tokens first, then unique words.
        """
        # YOUR CODE HERE
        self.word_to_id[self.pad_token] = 0
        self.word_to_id[self.unk_token] = 1
        self.word_to_id[self.bos_token] = 2
        self.word_to_id[self.eos_token] = 3
        tokens = []
        
        lowered_texts = [text.lower() for text in texts]
        for text in  lowered_texts:
            tokens.extend(text.split())
        unique_token = sorted(set(tokens))

        self.word_to_id =self.word_to_id | { token:idx for idx,token in enumerate(unique_token,start=4)}
        self.id_to_word = { v: k for k, v in self.word_to_id.items()}
        self.vocab_size = len(self.word_to_id)
    
    def encode(self, text: str) -> List[int]:
        """
        Convert text to list of token IDs.
        Use UNK for unknown words.
        """
        # YOUR CODE HERE
        result = []

        for token in text.split():
            value = self.word_to_id.get(token.lower(),self.word_to_id[self.unk_token])
            result.append(value)
        
        return result
        
    
    def decode(self, ids: List[int]) -> str:
        """
        Convert list of token IDs back to text.
        """
        # YOUR CODE HERE
        result = []

        for id in ids:
            value = self.id_to_word.get(id,self.unk_token)
            result.append(value)
        
        return " ".join(result)
        
