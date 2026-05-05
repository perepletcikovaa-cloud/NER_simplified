#!/usr/bin/env python3
"""
Обучение BiLSTM-CRF на упрощённых данных NEREL (5 классов).

Классы:
- O
- B-PERSON, I-PERSON
- B-ORG, I-ORG

Архитектура:
- Word Embeddings (300d)
- CharCNN (50d, фильтры 3,4,5)
- Capitalization Features (5d)
- BiLSTM (2 слоя, 256 hidden)
- CRF

Улучшения по сравнению с оригиналом:
- Меньше классов → лучше точность на каждом
- Увеличен dropout для борьбы с переобучением
- Label smoothing не нужен (мало классов)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import Counter, defaultdict
import json
import re
import os
from typing import List, Tuple, Dict
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm


# ============================================================================
# 1. ТОКЕНИЗАЦИЯ И ЗАГРУЗКА ДАННЫХ
# ============================================================================

class ImprovedTokenizer:
    """Токенизатор с правильной обработкой пунктуации"""
    
    @staticmethod
    def tokenize(text: str) -> List[Tuple[str, int, int]]:
        """Возвращает список (токен, start_pos, end_pos)"""
        tokens = []
        pattern = r'\S+'
        
        for match in re.finditer(pattern, text):
            token = match.group()
            start = match.start()
            end = match.end()
            
            if len(token) > 1:
                # Пунктуация в конце
                punct_match = re.match(r'(.*?)([.,!?;:]+)$', token)
                if punct_match:
                    word, punct = punct_match.groups()
                    if word:
                        tokens.append((word, start, start + len(word)))
                    tokens.append((punct, start + len(word), end))
                    continue
                
                # Пунктуация в начале
                punct_match = re.match(r'^([.,!?;:]+)(.*)', token)
                if punct_match:
                    punct, word = punct_match.groups()
                    tokens.append((punct, start, start + len(punct)))
                    if word:
                        tokens.append((word, start + len(punct), end))
                    continue
            
            tokens.append((token, start, end))
        
        return tokens


class SimplifiedNERELLoader:
    """Загрузчик упрощённых данных NEREL"""
    
    def __init__(self):
        self.tokenizer = ImprovedTokenizer()
    
    def parse_entity_positions(self, pos_string: str) -> List[Tuple[int, int]]:
        """Парсит позиции сущностей"""
        ranges = []
        try:
            if ';' in pos_string:
                parts = pos_string.replace(';', ' ').split()
                for i in range(0, len(parts) - 1, 2):
                    ranges.append((int(parts[i]), int(parts[i + 1])))
            else:
                parts = pos_string.split()
                if len(parts) >= 2:
                    ranges.append((int(parts[0]), int(parts[1])))
        except (ValueError, IndexError):
            pass
        return ranges
    
    def load_data(self, filepath: str) -> List[Tuple[List[str], List[str]]]:
        """Загрузка данных из упрощённого NEREL"""
        data = []
        
        print(f"Загрузка {filepath}...")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                try:
                    item = json.loads(line)
                    text = item.get('text', '')
                    
                    if not text.strip() or len(text) > 15000:
                        continue
                    
                    token_data = self.tokenizer.tokenize(text)
                    if not token_data:
                        continue
                    
                    tokens = [t[0] for t in token_data]
                    token_positions = [(t[1], t[2]) for t in token_data]
                    tags = ['O'] * len(tokens)
                    
                    # Обработка сущностей
                    for entity_str in item.get('entities', []):
                        try:
                            parts = entity_str.split('\t')
                            if len(parts) >= 2:
                                type_and_pos = parts[1].split(maxsplit=1)
                                if len(type_and_pos) >= 2:
                                    entity_type = type_and_pos[0]
                                    positions_str = type_and_pos[1]
                                    
                                    for ent_start, ent_end in self.parse_entity_positions(positions_str):
                                        # Находим токены, попадающие в сущность
                                        entity_tokens = []
                                        for idx, (tok_start, tok_end) in enumerate(token_positions):
                                            if (tok_start >= ent_start and tok_end <= ent_end) or \
                                               (ent_start >= tok_start and ent_start < tok_end) or \
                                               (ent_end > tok_start and ent_end <= tok_end) or \
                                               (tok_start <= ent_start and tok_end >= ent_end):
                                                entity_tokens.append(idx)
                                        
                                        if entity_tokens:
                                            entity_tokens = sorted(set(entity_tokens))
                                            for i, idx in enumerate(entity_tokens):
                                                if tags[idx] == 'O':
                                                    prefix = 'B-' if i == 0 else 'I-'
                                                    tags[idx] = f'{prefix}{entity_type}'
                        except (ValueError, IndexError):
                            continue
                    
                    # Разбиваем длинные последовательности
                    if len(tokens) <= 256:
                        data.append((tokens, tags))
                    else:
                        for i in range(0, len(tokens), 256):
                            chunk_tokens = tokens[i:i + 256]
                            chunk_tags = tags[i:i + 256]
                            if chunk_tokens:
                                data.append((chunk_tokens, chunk_tags))
                
                except (json.JSONDecodeError, Exception):
                    continue
        
        # Статистика
        tag_counts = Counter()
        for _, tags in data:
            tag_counts.update(tags)
        
        print(f"  ✓ Загружено {len(data)} примеров")
        print(f"  Теги: {dict(tag_counts)}")
        
        return data


# ============================================================================
# 2. СЛОВАРЬ И DATASET
# ============================================================================

class Vocabulary:
    """Словарь токенов, тегов и символов"""
    
    def __init__(self, min_freq: int = 1):
        self.token2idx = {"<PAD>": 0, "<UNK>": 1}
        self.tag2idx = {"<PAD>": 0}
        self.char2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2token = {0: "<PAD>", 1: "<UNK>"}
        self.idx2tag = {0: "<PAD>"}
        self.idx2char = {0: "<PAD>", 1: "<UNK>"}
        self.min_freq = min_freq
    
    def build_vocab(self, data: List[Tuple[List[str], List[str]]]):
        """Построение словарей"""
        token_counter = Counter()
        tag_counter = Counter()
        char_set = set()
        
        for tokens, tags in data:
            token_counter.update(tokens)
            tag_counter.update(tags)
            for token in tokens:
                char_set.update(token)
        
        # Токены
        for token, count in token_counter.items():
            if count >= self.min_freq and token not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[token] = idx
                self.idx2token[idx] = token
        
        # Теги (сортируем для воспроизводимости)
        for tag in sorted(tag_counter.keys()):
            if tag not in self.tag2idx:
                idx = len(self.tag2idx)
                self.tag2idx[tag] = idx
                self.idx2tag[idx] = tag
        
        # Символы
        for char in sorted(char_set):
            if char not in self.char2idx:
                idx = len(self.char2idx)
                self.char2idx[char] = idx
                self.idx2char[idx] = char
        
        print(f"Словарь: {len(self.token2idx)} токенов, {len(self.tag2idx)} тегов, {len(self.char2idx)} символов")
        print(f"Теги: {list(self.tag2idx.keys())}")
    
    def save(self, filepath: str):
        """Сохранение словаря в JSON"""
        data = {
            'token2idx': self.token2idx,
            'tag2idx': self.tag2idx,
            'char2idx': self.char2idx,
            'idx2token': {str(k): v for k, v in self.idx2token.items()},
            'idx2tag': {str(k): v for k, v in self.idx2tag.items()},
            'idx2char': {str(k): v for k, v in self.idx2char.items()},
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Словарь сохранён: {filepath}")


class NERDataset(Dataset):
    """Dataset для NER"""
    
    def __init__(self, data: List[Tuple[List[str], List[str]]], vocab: Vocabulary, max_char_len: int = 20):
        self.data = data
        self.vocab = vocab
        self.max_char_len = max_char_len
    
    def _get_char_ids(self, token: str) -> List[int]:
        char_ids = [self.vocab.char2idx.get(c, 1) for c in token[:self.max_char_len]]
        while len(char_ids) < self.max_char_len:
            char_ids.append(0)
        return char_ids
    
    def _get_cap_features(self, token: str) -> List[float]:
        """Признаки капитализации (5 элементов)"""
        if not token:
            return [0.0] * 5
        
        has_letter = any(c.isalpha() for c in token)
        all_upper = has_letter and all(c.isupper() for c in token if c.isalpha())
        all_lower = has_letter and all(c.islower() for c in token if c.isalpha())
        
        return [
            float(token[0].isupper()),      # Первая буква заглавная
            float(all_upper),                # Все заглавные
            float(all_lower),                # Все строчные
            float(any(c.isdigit() for c in token)),  # Содержит цифры
            float(any(not c.isalnum() for c in token)),  # Содержит спецсимволы
        ]
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        tokens, tags = self.data[idx]
        
        token_ids = [self.vocab.token2idx.get(t, 1) for t in tokens]
        tag_ids = [self.vocab.tag2idx.get(t, 0) for t in tags]
        char_ids = [self._get_char_ids(t) for t in tokens]
        cap_features = [self._get_cap_features(t) for t in tokens]
        
        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(tag_ids, dtype=torch.long),
            torch.tensor(char_ids, dtype=torch.long),
            torch.tensor(cap_features, dtype=torch.float),
            len(tokens)
        )


def collate_fn(batch):
    """Создание батчей с паддингом"""
    token_ids, tag_ids, char_ids, cap_features, lengths = zip(*batch)
    
    max_len = max(lengths)
    max_char_len = char_ids[0].shape[1]
    
    padded_tokens = []
    padded_tags = []
    padded_chars = []
    padded_caps = []
    masks = []
    
    for tokens, tags, chars, caps, length in zip(token_ids, tag_ids, char_ids, cap_features, lengths):
        pad_len = max_len - length
        
        padded_tokens.append(torch.cat([tokens, torch.zeros(pad_len, dtype=torch.long)]))
        padded_tags.append(torch.cat([tags, torch.zeros(pad_len, dtype=torch.long)]))
        padded_chars.append(torch.cat([chars, torch.zeros(pad_len, max_char_len, dtype=torch.long)]))
        padded_caps.append(torch.cat([caps, torch.zeros(pad_len, 5)]))
        masks.append(torch.cat([torch.ones(length), torch.zeros(pad_len)]))
    
    return (
        torch.stack(padded_tokens),
        torch.stack(padded_tags),
        torch.stack(padded_chars),
        torch.stack(padded_caps),
        torch.stack(masks).bool(),
        torch.tensor(lengths)
    )


# ============================================================================
# 3. МОДЕЛЬ BiLSTM-CRF
# ============================================================================

class CharCNN(nn.Module):
    """CNN для символьных признаков"""
    
    def __init__(self, num_chars: int, char_dim: int = 50, num_filters: int = 100):
        super().__init__()
        self.embedding = nn.Embedding(num_chars, char_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(char_dim, num_filters, k) for k in [3, 4, 5]
        ])
        self.output_dim = num_filters * 3
    
    def forward(self, char_ids):
        batch, seq_len, max_char = char_ids.shape
        char_ids = char_ids.view(-1, max_char)
        
        x = self.embedding(char_ids)  # [batch*seq, max_char, char_dim]
        x = x.transpose(1, 2)  # [batch*seq, char_dim, max_char]
        
        conv_outs = [torch.relu(conv(x)).max(dim=2)[0] for conv in self.convs]
        x = torch.cat(conv_outs, dim=1)  # [batch*seq, num_filters*3]
        
        return x.view(batch, seq_len, -1)


class CRF(nn.Module):
    """Conditional Random Field"""
    
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        
        # Запрещаем переходы в <PAD>
        self.transitions.data[:, 0] = -10000
        self.transitions.data[0, :] = -10000
    
    def forward(self, emissions, mask):
        """Forward algorithm для partition function"""
        batch, seq_len, num_tags = emissions.shape
        alpha = emissions[:, 0]
        
        for i in range(1, seq_len):
            emit = emissions[:, i].unsqueeze(1)  # [batch, 1, tags]
            trans = self.transitions.unsqueeze(0)  # [1, tags, tags]
            next_alpha = alpha.unsqueeze(2) + trans + emit  # [batch, tags, tags]
            next_alpha = torch.logsumexp(next_alpha, dim=1)
            alpha = torch.where(mask[:, i].unsqueeze(1), next_alpha, alpha)
        
        return torch.logsumexp(alpha, dim=1)
    
    def score(self, emissions, tags, mask):
        """Вычисление score для заданной последовательности тегов"""
        batch, seq_len, _ = emissions.shape
        
        # Emission scores
        score = torch.gather(emissions, 2, tags.unsqueeze(2)).squeeze(2)
        score = (score * mask).sum(dim=1)
        
        # Transition scores
        for i in range(seq_len - 1):
            curr_tag = tags[:, i]
            next_tag = tags[:, i + 1]
            trans_score = self.transitions[curr_tag, next_tag]
            score += trans_score * mask[:, i + 1]
        
        return score
    
    def decode(self, emissions, mask):
        """Viterbi decoding"""
        batch, seq_len, num_tags = emissions.shape
        score = emissions[:, 0]
        history = []
        
        for i in range(1, seq_len):
            emit = emissions[:, i].unsqueeze(1)
            trans = self.transitions.unsqueeze(0)
            next_score = score.unsqueeze(2) + trans + emit
            next_score, indices = next_score.max(dim=1)
            score = torch.where(mask[:, i].unsqueeze(1), next_score, score)
            history.append(indices)
        
        # Backtrack
        best_tags = []
        _, best_last = score.max(dim=1)
        best_tags.append(best_last)
        
        for indices in reversed(history):
            best_last = indices.gather(1, best_last.unsqueeze(1)).squeeze(1)
            best_tags.append(best_last)
        
        best_tags.reverse()
        return torch.stack(best_tags, dim=1)


class BiLSTM_CRF(nn.Module):
    """BiLSTM-CRF для NER"""
    
    def __init__(self, vocab_size: int, num_tags: int, num_chars: int,
                 embed_dim: int = 300, char_dim: int = 50, hidden_dim: int = 256,
                 num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.char_cnn = CharCNN(num_chars, char_dim)
        
        # Размер входа: word_emb + char_cnn + cap_features
        input_dim = embed_dim + self.char_cnn.output_dim + 5
        
        self.dropout = nn.Dropout(dropout)
        
        self.lstm = nn.LSTM(
            input_dim, hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.hidden2tag = nn.Linear(hidden_dim * 2, num_tags)
        self.crf = CRF(num_tags)
    
    def _get_lstm_features(self, tokens, char_ids, cap_features):
        """Получение эмиссий от BiLSTM"""
        word_emb = self.embedding(tokens)
        char_emb = self.char_cnn(char_ids)
        
        x = torch.cat([word_emb, char_emb, cap_features], dim=2)
        x = self.dropout(x)
        
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout(lstm_out)
        
        emissions = self.hidden2tag(lstm_out)
        return emissions
    
    def forward(self, tokens, char_ids, cap_features, tags, mask):
        """Forward pass: возвращает negative log-likelihood"""
        emissions = self._get_lstm_features(tokens, char_ids, cap_features)
        
        # CRF loss
        forward_score = self.crf(emissions, mask)
        gold_score = self.crf.score(emissions, tags, mask)
        
        return (forward_score - gold_score).mean()
    
    def predict(self, tokens, char_ids, cap_features, mask):
        """Предсказание: Viterbi decoding"""
        emissions = self._get_lstm_features(tokens, char_ids, cap_features)
        return self.crf.decode(emissions, mask)


# ============================================================================
# 4. ТРЕНЕР
# ============================================================================

class Trainer:
    """Тренер модели"""
    
    def __init__(self, model: BiLSTM_CRF, vocab: Vocabulary, device: str = 'cpu'):
        self.model = model.to(device)
        self.vocab = vocab
        self.device = device
    
    def train(self, train_loader, dev_loader, epochs: int = 30, lr: float = 0.001, patience: int = 5):
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
        
        best_f1 = 0
        no_improve = 0
        
        for epoch in range(1, epochs + 1):
            # Train
            self.model.train()
            total_loss = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
            for batch in pbar:
                tokens, tags, chars, caps, mask, lengths = [x.to(self.device) for x in batch]
                
                optimizer.zero_grad()
                loss = self.model(tokens, chars, caps, tags, mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_loss = total_loss / len(train_loader)
            
            # Evaluate
            f1, report = self.evaluate(dev_loader)
            scheduler.step(f1)
            
            print(f"Epoch {epoch}: loss={avg_loss:.4f}, dev_f1={f1:.4f}")
            
            if f1 > best_f1:
                best_f1 = f1
                no_improve = 0
                self.save_model('best_model_simplified.pt')
                print(f"  ✓ Новый лучший результат! F1={f1:.4f}")
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping after {epoch} epochs")
                    break
        
        return best_f1
    
    def evaluate(self, loader) -> Tuple[float, str]:
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in loader:
                tokens, tags, chars, caps, mask, lengths = [x.to(self.device) for x in batch]
                
                preds = self.model.predict(tokens, chars, caps, mask)
                
                for i, length in enumerate(lengths):
                    pred_tags = preds[i, :length].cpu().numpy()
                    gold_tags = tags[i, :length].cpu().numpy()
                    
                    all_preds.extend([self.vocab.idx2tag[t] for t in pred_tags])
                    all_labels.extend([self.vocab.idx2tag[t] for t in gold_tags])
        
        # Фильтруем O и PAD для расчёта F1
        entity_preds = [p for p, g in zip(all_preds, all_labels) if g != 'O' and g != '<PAD>']
        entity_labels = [g for g in all_labels if g != 'O' and g != '<PAD>']
        
        if entity_labels:
            f1 = f1_score(entity_labels, entity_preds, average='weighted', zero_division=0)
        else:
            f1 = 0.0
        
        # Полный отчёт
        labels = [t for t in self.vocab.tag2idx.keys() if t not in ['O', '<PAD>']]
        report = classification_report(all_labels, all_preds, labels=labels, zero_division=0)
        
        return f1, report
    
    def save_model(self, filepath: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'vocab': {
                'token2idx': self.vocab.token2idx,
                'tag2idx': self.vocab.tag2idx,
                'char2idx': self.vocab.char2idx,
                'idx2token': self.vocab.idx2token,
                'idx2tag': self.vocab.idx2tag,
                'idx2char': self.vocab.idx2char,
            }
        }, filepath)
        print(f"Модель сохранена: {filepath}")
    
    def load_model(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Модель загружена: {filepath}")


# ============================================================================
# 5. MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("ОБУЧЕНИЕ BiLSTM-CRF НА УПРОЩЁННЫХ ДАННЫХ NEREL")
    print("=" * 60)
    
    # Настройки
    BATCH_SIZE = 32
    EPOCHS = 30
    LR = 0.001
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    DATA_DIR = "./nerel_simplified"
    
    print(f"\nУстройство: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    
    # Загрузка данных
    print("\n" + "-" * 60)
    print("1. ЗАГРУЗКА ДАННЫХ")
    print("-" * 60)
    
    loader = SimplifiedNERELLoader()
    
    train_data = loader.load_data(f"{DATA_DIR}/train.jsonl")
    dev_data = loader.load_data(f"{DATA_DIR}/dev.jsonl")
    test_data = loader.load_data(f"{DATA_DIR}/test.jsonl")
    
    if not train_data:
        print("ОШИБКА: Данные не найдены!")
        print(f"Сначала запустите: python 01_simplify_nerel.py")
        return
    
    # Словарь
    print("\n" + "-" * 60)
    print("2. ПОСТРОЕНИЕ СЛОВАРЯ")
    print("-" * 60)
    
    vocab = Vocabulary(min_freq=2)
    vocab.build_vocab(train_data)
    vocab.save("vocabulary_simplified.json")
    
    # Datasets
    train_dataset = NERDataset(train_data, vocab)
    dev_dataset = NERDataset(dev_data, vocab)
    test_dataset = NERDataset(test_data, vocab)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # Модель
    print("\n" + "-" * 60)
    print("3. СОЗДАНИЕ МОДЕЛИ")
    print("-" * 60)
    
    model = BiLSTM_CRF(
        vocab_size=len(vocab.token2idx),
        num_tags=len(vocab.tag2idx),
        num_chars=len(vocab.char2idx),
        embed_dim=300,
        char_dim=50,
        hidden_dim=256,
        num_layers=2,
        dropout=0.5
    )
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Параметров: {num_params:,}")
    
    # Обучение
    print("\n" + "-" * 60)
    print("4. ОБУЧЕНИЕ")
    print("-" * 60)
    
    trainer = Trainer(model, vocab, device=DEVICE)
    best_f1 = trainer.train(train_loader, dev_loader, epochs=EPOCHS, lr=LR, patience=5)
    
    # Финальная оценка
    print("\n" + "-" * 60)
    print("5. ФИНАЛЬНАЯ ОЦЕНКА НА ТЕСТЕ")
    print("-" * 60)
    
    trainer.load_model('best_model_simplified.pt')
    test_f1, test_report = trainer.evaluate(test_loader)
    
    print(f"\nTest F1: {test_f1:.4f}")
    print("\nClassification Report:")
    print(test_report)
    
    # Примеры
    print("\n" + "-" * 60)
    print("6. ПРИМЕРЫ ПРЕДСКАЗАНИЙ")
    print("-" * 60)
    
    test_texts = [
        "Иванов Иван Петрович работает в ООО Ромашка",
        "Директор ПАО Газпром Алексей Миллер выступил на форуме",
        "Президент России Владимир Путин встретился с главой МИД",
        "Компания АО КБП разработала новое изделие",
    ]
    
    tokenizer = ImprovedTokenizer()
    model.eval()
    
    for text in test_texts:
        print(f"\nТекст: {text}")
        
        token_data = tokenizer.tokenize(text)
        tokens = [t[0] for t in token_data]
        
        token_ids = torch.tensor([[vocab.token2idx.get(t, 1) for t in tokens]]).to(DEVICE)
        char_ids = torch.tensor([[[vocab.char2idx.get(c, 1) for c in t[:20]] + [0] * (20 - len(t[:20])) for t in tokens]]).to(DEVICE)
        
        cap_features = []
        for t in tokens:
            if t:
                has_letter = any(c.isalpha() for c in t)
                all_upper = has_letter and all(c.isupper() for c in t if c.isalpha())
                all_lower = has_letter and all(c.islower() for c in t if c.isalpha())
                cap_features.append([
                    float(t[0].isupper()),
                    float(all_upper),
                    float(all_lower),
                    float(any(c.isdigit() for c in t)),
                    float(any(not c.isalnum() for c in t)),
                ])
            else:
                cap_features.append([0.0] * 5)
        
        cap_tensor = torch.tensor([cap_features], dtype=torch.float).to(DEVICE)
        mask = torch.ones(1, len(tokens), dtype=torch.bool).to(DEVICE)
        
        with torch.no_grad():
            preds = model.predict(token_ids, char_ids, cap_tensor, mask)
        
        pred_tags = [vocab.idx2tag[idx.item()] for idx in preds[0]]
        
        entities = []
        for token, tag in zip(tokens, pred_tags):
            if tag != 'O':
                entities.append(f"{token}({tag})")
        
        print(f"Сущности: {', '.join(entities) if entities else 'не найдено'}")
    
    print("\n" + "=" * 60)
    print("ГОТОВО!")
    print(f"Лучшая модель: best_model_simplified.pt")
    print(f"Best Dev F1: {best_f1:.4f}")
    print(f"Test F1: {test_f1:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
