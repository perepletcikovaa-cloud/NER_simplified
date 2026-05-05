#!/usr/bin/env python3
"""
Fine-tuning NER модели на данных из технической документации.

Загружает уже обученную модель и дообучает её на новых примерах,
чтобы модель лучше работала на техдокументации (ТЗ, паспорта, спецификации).

Использование:
    python 05_finetune.py --base-model best_model_simplified.pt --dataset tech_docs_ner_dataset.jsonl
"""

import json
import re
import os
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm
from collections import Counter


# ============================================================================
# 1. ЗАГРУЗКА И ПАРСИНГ ДАТАСЕТА
# ============================================================================

def load_finetune_dataset(filepath: str) -> List[Dict]:
    """
    Загружает датасет для fine-tuning.
    
    Формат:
    {"text": "Руководитель проекта: Иванов Иван Петрович", "entities": [[22, 42, "PERSON"]]}
    """
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                data.append(item)
            except json.JSONDecodeError as e:
                print(f"Ошибка в строке {line_num}: {e}")
                continue
    
    print(f"Загружено {len(data)} примеров")
    return data


class SimpleTokenizer:
    """Токенизатор, совместимый с основной моделью."""
    
    @staticmethod
    def tokenize(text: str) -> List[Tuple[str, int, int]]:
        """Возвращает список (token, start, end)."""
        tokens = []
        for match in re.finditer(r'\S+', text):
            token = match.group()
            start = match.start()
            end = match.end()
            
            if len(token) > 1:
                # Отделяем пунктуацию в конце
                punct_match = re.match(r'^(.*?)([.,!?;:»]+)$', token)
                if punct_match:
                    word, punct = punct_match.groups()
                    if word:
                        tokens.append((word, start, start + len(word)))
                    tokens.append((punct, start + len(word), end))
                    continue
                
                # Отделяем пунктуацию в начале
                punct_match = re.match(r'^([«.,!?;:]+)(.*)', token)
                if punct_match:
                    punct, word = punct_match.groups()
                    tokens.append((punct, start, start + len(punct)))
                    if word:
                        tokens.append((word, start + len(punct), end))
                    continue
            
            tokens.append((token, start, end))
        
        return tokens


def convert_to_bio(text: str, entities: List[List]) -> List[Tuple[str, str]]:
    """
    Конвертирует текст и список сущностей в BIO-разметку.
    
    entities: [[start, end, type], ...]
    
    Возвращает: [(token, tag), ...]
    """
    tokens = SimpleTokenizer.tokenize(text)
    
    if not tokens:
        return []
    
    # Создаём маппинг позиций токенов
    token_tags = ['O'] * len(tokens)
    
    for entity in entities:
        if len(entity) != 3:
            continue
        
        ent_start, ent_end, ent_type = entity
        
        # Находим токены, попадающие в сущность
        entity_started = False
        for i, (tok_text, tok_start, tok_end) in enumerate(tokens):
            # Токен внутри сущности
            if tok_start >= ent_start and tok_end <= ent_end:
                if not entity_started:
                    token_tags[i] = f'B-{ent_type}'
                    entity_started = True
                else:
                    token_tags[i] = f'I-{ent_type}'
            # Токен частично пересекается с сущностью
            elif tok_start < ent_end and tok_end > ent_start:
                if not entity_started:
                    token_tags[i] = f'B-{ent_type}'
                    entity_started = True
                else:
                    token_tags[i] = f'I-{ent_type}'
    
    return [(tok[0], tag) for tok, tag in zip(tokens, token_tags)]


def prepare_finetune_data(raw_data: List[Dict]) -> List[Tuple[List[str], List[str]]]:
    """
    Подготавливает данные для обучения.
    
    Возвращает: [(tokens, tags), ...]
    """
    prepared = []
    
    for item in raw_data:
        text = item['text']
        entities = item.get('entities', [])
        
        bio_data = convert_to_bio(text, entities)
        
        if bio_data:
            tokens = [t[0] for t in bio_data]
            tags = [t[1] for t in bio_data]
            prepared.append((tokens, tags))
    
    return prepared


# ============================================================================
# 2. DATASET ДЛЯ FINE-TUNING
# ============================================================================

class FinetuneDataset(Dataset):
    """Dataset для fine-tuning."""
    
    def __init__(self, data: List[Tuple[List[str], List[str]]], vocab: Dict, max_char_len: int = 20):
        self.data = data
        self.vocab = vocab
        self.max_char_len = max_char_len
    
    def __len__(self):
        return len(self.data)
    
    def _get_char_ids(self, token: str) -> List[int]:
        """Получает индексы символов."""
        char_ids = []
        for c in token[:self.max_char_len]:
            char_ids.append(self.vocab['char2idx'].get(c, 1))  # 1 = UNK
        
        # Паддинг
        while len(char_ids) < self.max_char_len:
            char_ids.append(0)
        
        return char_ids
    
    def _get_cap_features(self, token: str) -> List[float]:
        """Извлекает признаки капитализации."""
        if not token:
            return [0.0] * 5
        
        has_letter = any(c.isalpha() for c in token)
        
        return [
            1.0 if token[0].isupper() else 0.0,
            1.0 if has_letter and all(c.isupper() for c in token if c.isalpha()) else 0.0,
            1.0 if has_letter and all(c.islower() for c in token if c.isalpha()) else 0.0,
            1.0 if any(c.isdigit() for c in token) else 0.0,
            1.0 if any(not c.isalnum() for c in token) else 0.0,
        ]
    
    def __getitem__(self, idx):
        tokens, tags = self.data[idx]
        
        token_ids = [self.vocab['token2idx'].get(t, 1) for t in tokens]
        tag_ids = [self.vocab['tag2idx'].get(t, 0) for t in tags]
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
    """Создание батчей с паддингом."""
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
# 3. ЗАГРУЗКА БАЗОВОЙ МОДЕЛИ
# ============================================================================

def load_base_model(model_path: str, device: str = 'cpu'):
    """
    Загружает базовую модель для fine-tuning.
    """
    from train_simplified import BiLSTM_CRF
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    vocab = checkpoint['vocab']
    model_state = checkpoint['model_state_dict']
    
    # Параметры модели
    vocab_size = model_state['embedding.weight'].shape[0]
    embed_dim = model_state['embedding.weight'].shape[1]
    num_tags = model_state['hidden2tag.bias'].shape[0]
    num_chars = model_state['char_cnn.embedding.weight'].shape[0]
    char_dim = model_state['char_cnn.embedding.weight'].shape[1]
    hidden_dim = model_state['lstm.weight_hh_l0'].shape[1]
    
    # Определяем число слоёв
    num_layers = 1
    for key in model_state.keys():
        if 'lstm.weight_hh_l' in key:
            layer_num = int(key.split('_l')[1].split('_')[0])
            num_layers = max(num_layers, layer_num + 1)
    # НЕ делим на 2! bidirectional не удваивает число слоёв
    
    print(f"Загружена модель:")
    print(f"  Vocab size: {vocab_size}")
    print(f"  Embed dim: {embed_dim}")
    print(f"  Num tags: {num_tags}")
    print(f"  Num chars: {num_chars}")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  LSTM layers: {num_layers}")
    
    model = BiLSTM_CRF(
        vocab_size=vocab_size,
        num_tags=num_tags,
        num_chars=num_chars,
        embed_dim=embed_dim,
        char_dim=char_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=0.3  # Меньший dropout для fine-tuning
    )
    
    model.load_state_dict(model_state)
    model.to(device)
    
    return model, vocab


# ============================================================================
# 4. FINE-TUNING
# ============================================================================

def finetune(
    model,
    train_loader: DataLoader,
    vocab: Dict,
    device: str,
    epochs: int = 10,
    lr: float = 0.0005,  # Меньший learning rate для fine-tuning
    patience: int = 3
):
    """
    Fine-tuning модели на новых данных.
    """
    model.train()
    
    # Замораживаем эмбеддинги (опционально)
    # model.embedding.weight.requires_grad = False
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=0.01
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    
    best_loss = float('inf')
    no_improve = 0
    
    for epoch in range(epochs):
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch in pbar:
            token_ids, tag_ids, char_ids, cap_features, mask, lengths = batch
            
            token_ids = token_ids.to(device)
            tag_ids = tag_ids.to(device)
            char_ids = char_ids.to(device)
            cap_features = cap_features.to(device)
            mask = mask.to(device)
            
            optimizer.zero_grad()
            
            loss = model(token_ids, char_ids, cap_features, tag_ids, mask)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(train_loader)
        scheduler.step(avg_loss)
        
        print(f"Epoch {epoch+1}: avg_loss={avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            no_improve = 0
            # Сохраняем лучшую модель
            torch.save({
                'model_state_dict': model.state_dict(),
                'vocab': vocab,
                'epoch': epoch,
                'loss': best_loss
            }, 'best_model_finetuned.pt')
            print(f"  ✓ Модель сохранена: best_model_finetuned.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping after {epoch+1} epochs")
                break
    
    return model


# ============================================================================
# 5. ТЕСТИРОВАНИЕ
# ============================================================================

def test_model(model, vocab, device: str):
    """Тестирование модели на примерах."""
    model.eval()
    
    test_texts = [
        "ТЕХНИЧЕСКОЕ ЗАДАНИЕ",
        "ОБЩИЕ СВЕДЕНИЯ",
        "ПРИМЕНЯЕМЫЕ ИЗДЕЛИЯ",
        "Руководитель проекта: Иванов Иван Петрович",
        "Заказчик: ПАО Газпром",
        "Головной исполнитель: ООО Ромашка",
        "DevOps инженер: Волков Андрей Николаевич",
        "Плата управления",
        "Блок питания",
        "АО Конструкторское бюро приборостроения",
        "Согласовано с Министерством промышленности и торговли Российской Федерации",
    ]
    
    print("\n" + "=" * 60)
    print("ТЕСТИРОВАНИЕ МОДЕЛИ")
    print("=" * 60)
    
    idx2tag = {int(k): v for k, v in vocab['idx2tag'].items()}
    
    for text in test_texts:
        tokens_data = SimpleTokenizer.tokenize(text)
        tokens = [t[0] for t in tokens_data]
        
        if not tokens:
            continue
        
        # Подготовка входов
        token_ids = [vocab['token2idx'].get(t, 1) for t in tokens]
        
        char_ids = []
        for t in tokens:
            chars = [vocab['char2idx'].get(c, 1) for c in t[:20]]
            chars += [0] * (20 - len(chars))
            char_ids.append(chars)
        
        cap_features = []
        for t in tokens:
            has_letter = any(c.isalpha() for c in t)
            cap_features.append([
                1.0 if t[0].isupper() else 0.0,
                1.0 if has_letter and all(c.isupper() for c in t if c.isalpha()) else 0.0,
                1.0 if has_letter and all(c.islower() for c in t if c.isalpha()) else 0.0,
                1.0 if any(c.isdigit() for c in t) else 0.0,
                1.0 if any(not c.isalnum() for c in t) else 0.0,
            ])
        
        token_tensor = torch.tensor([token_ids], dtype=torch.long).to(device)
        char_tensor = torch.tensor([char_ids], dtype=torch.long).to(device)
        cap_tensor = torch.tensor([cap_features], dtype=torch.float).to(device)
        mask = torch.ones(1, len(tokens), dtype=torch.bool).to(device)
        
        with torch.no_grad():
            preds = model.predict(token_tensor, char_tensor, cap_tensor, mask)
        
        pred_tags = [idx2tag[p.item()] for p in preds[0]]
        
        # Вывод
        print(f"\nТекст: {text}")
        entities = [(tok, tag) for tok, tag in zip(tokens, pred_tags) if tag != 'O']
        if entities:
            for tok, tag in entities:
                print(f"  {tok}: {tag}")
        else:
            print("  (сущности не найдены) ✓" if not any(t != 'O' for t in pred_tags) else "")


# ============================================================================
# 6. MAIN
# ============================================================================

def print_dataset_stats(data: List[Dict]):
    """Выводит статистику датасета."""
    total = len(data)
    with_entities = sum(1 for d in data if d.get('entities'))
    without_entities = total - with_entities
    
    entity_counts = Counter()
    for d in data:
        for ent in d.get('entities', []):
            if len(ent) >= 3:
                entity_counts[ent[2]] += 1
    
    print("\n" + "=" * 60)
    print("СТАТИСТИКА ДАТАСЕТА")
    print("=" * 60)
    print(f"Всего примеров: {total}")
    print(f"  С сущностями: {with_entities}")
    print(f"  Без сущностей (негативные): {without_entities}")
    print(f"\nТипы сущностей:")
    for ent_type, count in entity_counts.most_common():
        print(f"  {ent_type}: {count}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tuning NER модели")
    parser.add_argument('--base-model', default='best_model_simplified.pt', help='Путь к базовой модели')
    parser.add_argument('--dataset', default='tech_docs_ner_dataset.jsonl', help='Путь к датасету')
    parser.add_argument('--epochs', type=int, default=15, help='Число эпох')
    parser.add_argument('--lr', type=float, default=0.0003, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=16, help='Размер батча')
    parser.add_argument('--device', default='cpu', help='Устройство (cpu/cuda)')
    
    args = parser.parse_args()
    
    # Определяем устройство
    if args.device == 'cuda' and torch.cuda.is_available():
        device = 'cuda'
    elif args.device == 'mps' and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    
    print(f"Устройство: {device}")
    
    # Загружаем датасет
    print(f"\nЗагрузка датасета: {args.dataset}")
    raw_data = load_finetune_dataset(args.dataset)
    print_dataset_stats(raw_data)
    
    # Подготавливаем данные
    print("\nПодготовка данных...")
    prepared_data = prepare_finetune_data(raw_data)
    print(f"Подготовлено {len(prepared_data)} примеров")
    
    # Загружаем базовую модель
    print(f"\nЗагрузка базовой модели: {args.base_model}")
    model, vocab = load_base_model(args.base_model, device)
    
    # Создаём DataLoader
    dataset = FinetuneDataset(prepared_data, vocab)
    
    # Перемешиваем и создаём загрузчик
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    
    # Fine-tuning
    print("\n" + "=" * 60)
    print("FINE-TUNING")
    print("=" * 60)
    
    model = finetune(
        model=model,
        train_loader=train_loader,
        vocab=vocab,
        device=device,
        epochs=args.epochs,
        lr=args.lr
    )
    
    # Загружаем лучшую модель и тестируем
    checkpoint = torch.load('best_model_finetuned.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_model(model, vocab, device)
    
    print("\n" + "=" * 60)
    print("FINE-TUNING ЗАВЕРШЁН")
    print("=" * 60)
    print("\nФайлы:")
    print("  • best_model_finetuned.pt — дообученная модель")
    print("\nСледующий шаг:")
    print("  python 03_export_onnx.py --model best_model_finetuned.pt --output ./onnx_export")


if __name__ == "__main__":
    main()
