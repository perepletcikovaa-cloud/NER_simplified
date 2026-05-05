#!/usr/bin/env python3
"""
Тестирование качества NER модели на проблемных примерах.
Сравнивает результаты до и после переобучения.
"""

import torch
import json
import re
from typing import List, Tuple


class ImprovedTokenizer:
    @staticmethod
    def tokenize(text: str) -> List[Tuple[str, int, int]]:
        tokens = []
        pattern = r'\S+'
        for match in re.finditer(pattern, text):
            token = match.group()
            start = match.start()
            end = match.end()
            
            if len(token) > 1:
                punct_match = re.match(r'(.*?)([.,!?;:]+)$', token)
                if punct_match:
                    word, punct = punct_match.groups()
                    if word:
                        tokens.append((word, start, start + len(word)))
                    tokens.append((punct, start + len(word), end))
                    continue
                
                punct_match = re.match(r'^([.,!?;:]+)(.*)', token)
                if punct_match:
                    punct, word = punct_match.groups()
                    tokens.append((punct, start, start + len(punct)))
                    if word:
                        tokens.append((word, start + len(punct), end))
                    continue
            
            tokens.append((token, start, end))
        
        return tokens


def load_model(model_path: str, device: str = 'cpu'):
    """Загружает модель и возвращает predictor"""
    checkpoint = torch.load(model_path, map_location=device)
    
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
    num_layers = num_layers // 2
    
    # Импортируем модель
    from train_simplified import BiLSTM_CRF
    
    model = BiLSTM_CRF(
        vocab_size=vocab_size,
        num_tags=num_tags,
        num_chars=num_chars,
        embed_dim=embed_dim,
        char_dim=char_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=0.0
    )
    
    model.load_state_dict(model_state)
    model.to(device)
    model.eval()
    
    return model, vocab, device


def predict(model, vocab, text: str, device: str) -> List[Tuple[str, str]]:
    """Предсказание тегов для текста"""
    tokenizer = ImprovedTokenizer()
    token_data = tokenizer.tokenize(text)
    tokens = [t[0] for t in token_data]
    
    if not tokens:
        return []
    
    # Подготовка входов
    token_ids = [vocab['token2idx'].get(t, 1) for t in tokens]
    
    max_char_len = 20
    char_ids = []
    for t in tokens:
        chars = [vocab['char2idx'].get(c, 1) for c in t[:max_char_len]]
        chars += [0] * (max_char_len - len(chars))
        char_ids.append(chars)
    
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
    
    token_tensor = torch.tensor([token_ids], dtype=torch.long).to(device)
    char_tensor = torch.tensor([char_ids], dtype=torch.long).to(device)
    cap_tensor = torch.tensor([cap_features], dtype=torch.float).to(device)
    mask = torch.ones(1, len(tokens), dtype=torch.bool).to(device)
    
    with torch.no_grad():
        preds = model.predict(token_tensor, char_tensor, cap_tensor, mask)
    
    # Преобразуем idx в теги
    idx2tag = {int(k): v for k, v in vocab['idx2tag'].items()}
    pred_tags = [idx2tag[idx.item()] for idx in preds[0]]
    
    return list(zip(tokens, pred_tags))


def print_predictions(text: str, predictions: List[Tuple[str, str]]):
    """Красивый вывод предсказаний"""
    print(f"Текст: {text}")
    
    entities = [(tok, tag) for tok, tag in predictions if tag != 'O']
    
    if entities:
        for tok, tag in entities:
            print(f"  {tok}: {tag}")
    else:
        print("  (сущности не найдены)")
    print()


def run_quality_test(model_path: str):
    """Запуск тестов качества"""
    print("=" * 70)
    print("ТЕСТИРОВАНИЕ КАЧЕСТВА NER МОДЕЛИ")
    print("=" * 70)
    
    print(f"\nЗагрузка модели: {model_path}")
    
    try:
        model, vocab, device = load_model(model_path)
        print(f"✓ Модель загружена")
        print(f"  Теги: {list(vocab['tag2idx'].keys())}")
    except Exception as e:
        print(f"✗ Ошибка загрузки: {e}")
        return
    
    # Проблемные примеры из оригинального теста
    test_texts = [
        # Заголовки (должны быть O)
        "ТЕХНИЧЕСКОЕ ЗАДАНИЕ",
        
        # ФИО в контексте (должны быть PERSON)
        "Руководитель проекта: Иванов Иван Петрович",
        "Ведущий разработчик: Петров Сергей Александрович, email: petrov@company.ru",
        
        # Организации с префиксами (должны быть ORG)
        "Заказчик: ПАО Газпром",
        "Головной исполнитель: ООО Ромашка",
        "АО Конструкторское бюро приборостроения",
        
        # Сложные случаи
        "Согласовано с Министерством промышленности и торговли Российской Федерации.",
        "Экспертиза проведена специалистами Российской академии наук.",
        
        # Контактные данные (должны быть O или отдельный тип)
        "Техническая поддержка: support@abv-gd.ru",
        "Горячая линия: +7 (800) 555-35-35",
        
        # Профессии (должны быть O, не ORG)
        "DevOps инженер",
        
        # Дополнительные тесты
        "Директор ООО Ромашка Иванов Иван Петрович подписал договор.",
        "В разработке участвовали: Сидоров А.А., Петров Б.Б., Козлова В.В.",
        "Компания Apple представила новый iPhone",
        "Президент России Владимир Путин выступил на форуме",
    ]
    
    print("\n" + "-" * 70)
    print("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")
    print("-" * 70 + "\n")
    
    for text in test_texts:
        predictions = predict(model, vocab, text, device)
        print_predictions(text, predictions)
    
    # Статистика
    print("-" * 70)
    print("ОЖИДАЕМЫЕ РЕЗУЛЬТАТЫ (для проверки качества):")
    print("-" * 70)
    
    expected = {
        "ТЕХНИЧЕСКОЕ ЗАДАНИЕ": "Всё O (заголовок)",
        "Руководитель проекта: Иванов Иван Петрович": "Иванов Иван Петрович → PERSON",
        "ПАО Газпром": "ПАО Газпром → ORG",
        "ООО Ромашка": "ООО Ромашка → ORG",
        "Головной исполнитель": "Всё O (не организация)",
        "Техническая поддержка": "Всё O (не организация)",
        "DevOps инженер": "Всё O (не организация, не человек)",
        "email адреса": "O (обрабатываются Regex)",
    }
    
    for case, expected_result in expected.items():
        print(f"  • {case}: {expected_result}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Тест качества NER модели")
    parser.add_argument('--model', default='best_model_simplified.pt', help='Путь к модели')
    
    args = parser.parse_args()
    
    run_quality_test(args.model)
