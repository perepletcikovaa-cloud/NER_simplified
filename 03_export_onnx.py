#!/usr/bin/env python3
"""
Экспорт обученной BiLSTM-CRF модели в ONNX формат.

Создаёт 3 файла:
1. ner_bilstm.onnx - BiLSTM модель (emissions)
2. vocabulary.json - словари токенов, тегов, символов
3. crf_transitions.json - матрица переходов CRF

Важно: CRF экспортируется отдельно, так как ONNX плохо поддерживает
       динамический Viterbi decoding.
"""

import torch
import torch.nn as nn
import json
import os
import numpy as np


class BiLSTMForExport(nn.Module):
    """
    BiLSTM часть модели для экспорта в ONNX.
    Возвращает emissions (логиты для каждого тега).
    CRF decoding выполняется отдельно в C#.
    """
    
    def __init__(self, original_model):
        super().__init__()
        self.embedding = original_model.embedding
        self.char_cnn = original_model.char_cnn
        self.lstm = original_model.lstm
        self.hidden2tag = original_model.hidden2tag
        
        # Отключаем dropout для инференса
        self.lstm.dropout = 0
        for name, module in self.named_modules():
            if isinstance(module, nn.Dropout):
                module.p = 0
    
    def forward(self, token_ids, char_ids, cap_features):
        """
        Args:
            token_ids: [batch, seq_len]
            char_ids: [batch, seq_len, max_char_len]
            cap_features: [batch, seq_len, 5]
        
        Returns:
            emissions: [batch, seq_len, num_tags]
        """
        # Word embeddings
        word_emb = self.embedding(token_ids)
        
        # Char CNN
        batch_size, seq_len, max_char_len = char_ids.shape
        char_ids_flat = char_ids.view(-1, max_char_len)
        char_emb = self.char_cnn.embedding(char_ids_flat)
        char_emb = char_emb.transpose(1, 2)
        
        conv_outputs = []
        for conv in self.char_cnn.convs:
            conv_out = torch.relu(conv(char_emb))
            pooled = torch.max(conv_out, dim=2)[0]
            conv_outputs.append(pooled)
        
        char_features = torch.cat(conv_outputs, dim=1)
        char_features = char_features.view(batch_size, seq_len, -1)
        
        # Concatenate all features
        x = torch.cat([word_emb, char_features, cap_features], dim=2)
        
        # BiLSTM
        lstm_out, _ = self.lstm(x)
        
        # Project to tag space
        emissions = self.hidden2tag(lstm_out)
        
        return emissions


def export_model(model_path: str, output_dir: str, device: str = 'cpu'):
    """
    Экспортирует модель в ONNX формат.
    
    Args:
        model_path: Путь к .pt файлу модели
        output_dir: Директория для сохранения файлов
        device: Устройство (cpu/cuda)
    """
    print("=" * 60)
    print("ЭКСПОРТ МОДЕЛИ В ONNX")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Загрузка checkpoint
    print(f"\n1. Загрузка модели: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    vocab_data = checkpoint['vocab']
    model_state = checkpoint['model_state_dict']
    
    # Извлекаем параметры модели из state_dict
    vocab_size = model_state['embedding.weight'].shape[0]
    embed_dim = model_state['embedding.weight'].shape[1]
    num_tags = model_state['hidden2tag.bias'].shape[0]
    num_chars = model_state['char_cnn.embedding.weight'].shape[0]
    char_dim = model_state['char_cnn.embedding.weight'].shape[1]
    hidden_dim = model_state['lstm.weight_hh_l0'].shape[1]
    
    print(f"   Vocab size: {vocab_size}")
    print(f"   Embed dim: {embed_dim}")
    print(f"   Num tags: {num_tags}")
    print(f"   Num chars: {num_chars}")
    print(f"   Char dim: {char_dim}")
    print(f"   Hidden dim: {hidden_dim}")
    
    # Определяем количество слоёв LSTM
    num_layers = 1
    for key in model_state.keys():
        if 'lstm.weight_hh_l' in key:
            layer_num = int(key.split('_l')[1].split('_')[0])
            num_layers = max(num_layers, layer_num + 1)
    # num_layers = num_layers // 2  # bidirectional
    print(f"   LSTM layers: {num_layers}")
    
    # Пересоздаём модель
    print("\n2. Создание модели для экспорта...")
    
    # Импортируем класс модели из train скрипта
    from train_simplified import BiLSTM_CRF
    
    model = BiLSTM_CRF(
        vocab_size=vocab_size,
        num_tags=num_tags,
        num_chars=num_chars,
        embed_dim=embed_dim,
        char_dim=char_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=0.0  # Отключаем dropout для инференса
    )
    
    model.load_state_dict(model_state)
    model.eval()
    
    # Создаём модель для экспорта (без CRF)
    export_model = BiLSTMForExport(model)
    export_model.eval()
    
    # Создаём dummy inputs
    print("\n3. Создание тестовых входов...")
    batch_size = 1
    seq_len = 32
    max_char_len = 20
    
    dummy_tokens = torch.randint(0, vocab_size, (batch_size, seq_len))
    dummy_chars = torch.randint(0, num_chars, (batch_size, seq_len, max_char_len))
    dummy_caps = torch.rand(batch_size, seq_len, 5)
    
    # Экспорт в ONNX
    print("\n4. Экспорт в ONNX...")
    onnx_path = os.path.join(output_dir, "ner_bilstm.onnx")
    
    torch.onnx.export(
        export_model,
        (dummy_tokens, dummy_chars, dummy_caps),
        onnx_path,
        input_names=['tokens', 'char_ids', 'cap_features'],
        output_names=['emissions'],
        dynamic_axes={
            'tokens': {0: 'batch', 1: 'seq_len'},
            'char_ids': {0: 'batch', 1: 'seq_len'},
            'cap_features': {0: 'batch', 1: 'seq_len'},
            'emissions': {0: 'batch', 1: 'seq_len'}
        },
        opset_version=14,
        do_constant_folding=True
    )
    print(f"   ✓ Сохранено: {onnx_path}")
    
    # Сохраняем словари
    print("\n5. Сохранение словарей...")
    vocab_path = os.path.join(output_dir, "vocabulary.json")
    
    vocabulary = {
        'token2idx': vocab_data['token2idx'],
        'idx2token': {str(k): v for k, v in vocab_data['idx2token'].items()},
        'tag2idx': vocab_data['tag2idx'],
        'idx2tag': {str(k): v for k, v in vocab_data['idx2tag'].items()},
        'char2idx': vocab_data['char2idx'],
        'idx2char': {str(k): v for k, v in vocab_data['idx2char'].items()},
    }
    
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocabulary, f, ensure_ascii=False, indent=2)
    print(f"   ✓ Сохранено: {vocab_path}")
    
    # Сохраняем CRF transitions
    print("\n6. Сохранение CRF transitions...")
    crf_path = os.path.join(output_dir, "crf_transitions.json")
    
    transitions = model.crf.transitions.detach().cpu().numpy().tolist()
    
    crf_data = {
        'num_tags': num_tags,
        'transitions': transitions,
        'tag2idx': vocab_data['tag2idx'],
        'idx2tag': {str(k): v for k, v in vocab_data['idx2tag'].items()},
    }
    
    with open(crf_path, 'w', encoding='utf-8') as f:
        json.dump(crf_data, f, ensure_ascii=False, indent=2)
    print(f"   ✓ Сохранено: {crf_path}")
    
    # Верификация
    print("\n7. Верификация ONNX модели...")
    import onnx
    import onnxruntime as ort
    
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("   ✓ ONNX модель валидна")
    
    # Тест инференса
    session = ort.InferenceSession(onnx_path)
    
    test_tokens = np.random.randint(0, vocab_size, (1, 10)).astype(np.int64)
    test_chars = np.random.randint(0, num_chars, (1, 10, 20)).astype(np.int64)
    test_caps = np.random.rand(1, 10, 5).astype(np.float32)
    
    outputs = session.run(None, {
        'tokens': test_tokens,
        'char_ids': test_chars,
        'cap_features': test_caps
    })
    
    print(f"   ✓ Тестовый инференс успешен")
    print(f"   Форма выхода: {outputs[0].shape}")
    
    # Итоговая информация
    print("\n" + "=" * 60)
    print("ЭКСПОРТ ЗАВЕРШЁН")
    print("=" * 60)
    print(f"\nФайлы в {output_dir}:")
    
    for filename in os.listdir(output_dir):
        filepath = os.path.join(output_dir, filename)
        size = os.path.getsize(filepath)
        if size > 1024 * 1024:
            size_str = f"{size / (1024 * 1024):.2f} MB"
        else:
            size_str = f"{size / 1024:.2f} KB"
        print(f"  • {filename}: {size_str}")
    
    print("\nТеги модели:")
    for idx, tag in vocab_data['idx2tag'].items():
        print(f"  {idx}: {tag}")


def export_standalone(model_path: str, output_dir: str):
    """
    Standalone экспорт без импорта train скрипта.
    Воссоздаёт архитектуру модели вручную.
    """
    print("=" * 60)
    print("ЭКСПОРТ МОДЕЛИ В ONNX (STANDALONE)")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Загрузка checkpoint
    print(f"\n1. Загрузка модели: {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu')
    
    vocab_data = checkpoint['vocab']
    model_state = checkpoint['model_state_dict']
    
    # Извлекаем параметры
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
    
    print(f"   Vocab: {vocab_size}, Embed: {embed_dim}, Tags: {num_tags}")
    print(f"   Chars: {num_chars}, CharDim: {char_dim}, Hidden: {hidden_dim}")
    print(f"   LSTM layers: {num_layers}")
    
    # Создаём модель вручную
    print("\n2. Создание модели...")
    
    class CharCNN(nn.Module):
        def __init__(self, num_chars, char_dim, num_filters=100):
            super().__init__()
            self.embedding = nn.Embedding(num_chars, char_dim, padding_idx=0)
            self.convs = nn.ModuleList([
                nn.Conv1d(char_dim, num_filters, k) for k in [3, 4, 5]
            ])
            self.output_dim = num_filters * 3
    
    class BiLSTMEmissions(nn.Module):
        def __init__(self, vocab_size, num_tags, num_chars, embed_dim, char_dim, hidden_dim, num_layers):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.char_cnn = CharCNN(num_chars, char_dim)
            
            input_dim = embed_dim + self.char_cnn.output_dim + 5
            
            self.lstm = nn.LSTM(
                input_dim, hidden_dim,
                num_layers=num_layers,
                bidirectional=True,
                batch_first=True,
                dropout=0
            )
            
            self.hidden2tag = nn.Linear(hidden_dim * 2, num_tags)
        
        def forward(self, token_ids, char_ids, cap_features):
            word_emb = self.embedding(token_ids)
            
            batch_size, seq_len, max_char_len = char_ids.shape
            char_ids_flat = char_ids.view(-1, max_char_len)
            char_emb = self.char_cnn.embedding(char_ids_flat)
            char_emb = char_emb.transpose(1, 2)
            
            conv_outputs = []
            for conv in self.char_cnn.convs:
                conv_out = torch.relu(conv(char_emb))
                pooled = torch.max(conv_out, dim=2)[0]
                conv_outputs.append(pooled)
            
            char_features = torch.cat(conv_outputs, dim=1)
            char_features = char_features.view(batch_size, seq_len, -1)
            
            x = torch.cat([word_emb, char_features, cap_features], dim=2)
            lstm_out, _ = self.lstm(x)
            emissions = self.hidden2tag(lstm_out)
            
            return emissions
    
    model = BiLSTMEmissions(vocab_size, num_tags, num_chars, embed_dim, char_dim, hidden_dim, num_layers)
    
    # Загружаем веса (без CRF)
    filtered_state = {k: v for k, v in model_state.items() if not k.startswith('crf.')}
    model.load_state_dict(filtered_state, strict=False)
    model.eval()
    
    # Экспорт в ONNX
    print("\n3. Экспорт в ONNX...")
    onnx_path = os.path.join(output_dir, "ner_bilstm.onnx")
    
    dummy_tokens = torch.randint(0, vocab_size, (1, 32))
    dummy_chars = torch.randint(0, num_chars, (1, 32, 20))
    dummy_caps = torch.rand(1, 32, 5)
    
    torch.onnx.export(
        model,
        (dummy_tokens, dummy_chars, dummy_caps),
        onnx_path,
        input_names=['tokens', 'char_ids', 'cap_features'],
        output_names=['emissions'],
        dynamic_axes={
            'tokens': {0: 'batch', 1: 'seq_len'},
            'char_ids': {0: 'batch', 1: 'seq_len'},
            'cap_features': {0: 'batch', 1: 'seq_len'},
            'emissions': {0: 'batch', 1: 'seq_len'}
        },
        opset_version=14,
        do_constant_folding=True
    )
    print(f"   ✓ ONNX: {onnx_path}")
    
    # Сохраняем словари
    print("\n4. Сохранение словарей...")
    vocab_path = os.path.join(output_dir, "vocabulary.json")
    
    vocabulary = {
        'token2idx': vocab_data['token2idx'],
        'idx2token': {str(k): v for k, v in vocab_data['idx2token'].items()},
        'tag2idx': vocab_data['tag2idx'],
        'idx2tag': {str(k): v for k, v in vocab_data['idx2tag'].items()},
        'char2idx': vocab_data['char2idx'],
        'idx2char': {str(k): v for k, v in vocab_data['idx2char'].items()},
    }
    
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocabulary, f, ensure_ascii=False, indent=2)
    print(f"   ✓ Vocabulary: {vocab_path}")
    
    # CRF transitions
    print("\n5. Сохранение CRF...")
    crf_path = os.path.join(output_dir, "crf_transitions.json")
    
    transitions = model_state['crf.transitions'].numpy().tolist()
    
    crf_data = {
        'num_tags': num_tags,
        'transitions': transitions,
        'tag2idx': vocab_data['tag2idx'],
        'idx2tag': {str(k): v for k, v in vocab_data['idx2tag'].items()},
    }
    
    with open(crf_path, 'w', encoding='utf-8') as f:
        json.dump(crf_data, f, ensure_ascii=False, indent=2)
    print(f"   ✓ CRF: {crf_path}")
    
    # Верификация
    print("\n6. Верификация...")
    import onnxruntime as ort
    
    session = ort.InferenceSession(onnx_path)
    test_out = session.run(None, {
        'tokens': np.ones((1, 5), dtype=np.int64),
        'char_ids': np.ones((1, 5, 20), dtype=np.int64),
        'cap_features': np.zeros((1, 5, 5), dtype=np.float32)
    })
    print(f"   ✓ Инференс OK, shape: {test_out[0].shape}")
    
    print("\n" + "=" * 60)
    print("ГОТОВО!")
    print(f"Файлы в: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Экспорт NER модели в ONNX")
    parser.add_argument('--model', default='best_model_simplified.pt', help='Путь к .pt файлу')
    parser.add_argument('--output', default='./onnx_export', help='Директория для экспорта')
    parser.add_argument('--standalone', action='store_true', help='Standalone режим (без импорта train)')
    
    args = parser.parse_args()
    
    if args.standalone:
        export_standalone(args.model, args.output)
    else:
        try:
            export_model(args.model, args.output)
        except ImportError:
            print("Не удалось импортировать train скрипт, переключаемся на standalone режим...")
            export_standalone(args.model, args.output)
