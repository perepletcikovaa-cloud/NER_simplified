#!/usr/bin/env python3
"""
Скрипт переразметки NEREL: схлопываем 58 классов в 5.

Исходные классы:
- PERSON → PERSON
- ORGANIZATION, ORG → ORG  
- Все остальные (PROFESSION, EVENT, DATE, COUNTRY, CITY, ...) → O

Результат:
- O (не сущность)
- B-PERSON (начало имени)
- I-PERSON (продолжение имени)
- B-ORG (начало организации)
- I-ORG (продолжение организации)
"""

import json
import os
from collections import Counter
from typing import List, Tuple, Dict


# Маппинг оригинальных классов NEREL в упрощённые
# PERSON остаётся PERSON
# ORGANIZATION остаётся ORG
# Всё остальное удаляется (становится O)
ENTITY_MAPPING = {
    # Сохраняем
    'PERSON': 'PERSON',
    'ORGANIZATION': 'ORG',
    'ORG': 'ORG',
    
    # Всё остальное игнорируем (станет O)
    # PROFESSION, EVENT, DATE, TIME, NUMBER, AGE, PERCENT,
    # COUNTRY, CITY, STATE_OR_PROVINCE, LOCATION, FACILITY,
    # PRODUCT, LANGUAGE, NATIONALITY, IDEOLOGY, RELIGION,
    # DISEASE, PENALTY, AWARD, MONEY, и т.д.
}


def remap_tag(tag: str) -> str:
    """Преобразует тег в упрощённый формат."""
    if tag == 'O':
        return 'O'
    
    # Парсим BIO формат
    if tag.startswith('B-') or tag.startswith('I-'):
        prefix = tag[:2]  # B- или I-
        entity_type = tag[2:]
        
        # Проверяем маппинг
        if entity_type in ENTITY_MAPPING:
            new_type = ENTITY_MAPPING[entity_type]
            return f"{prefix}{new_type}"
        else:
            # Неизвестный тип → O
            return 'O'
    
    return 'O'


def fix_bio_sequence(tags: List[str]) -> List[str]:
    """
    Исправляет BIO последовательность после переразметки.
    Например, если после удаления тегов получилось I-ORG без B-ORG,
    нужно заменить I-ORG на B-ORG.
    """
    fixed = []
    prev_type = None
    
    for tag in tags:
        if tag == 'O':
            fixed.append('O')
            prev_type = None
        elif tag.startswith('B-'):
            fixed.append(tag)
            prev_type = tag[2:]
        elif tag.startswith('I-'):
            current_type = tag[2:]
            if prev_type == current_type:
                # Продолжение той же сущности
                fixed.append(tag)
            else:
                # I без B - меняем на B
                fixed.append(f'B-{current_type}')
                prev_type = current_type
        else:
            fixed.append('O')
            prev_type = None
    
    return fixed


def process_file(input_path: str, output_path: str) -> Dict[str, int]:
    """
    Обрабатывает файл NEREL и сохраняет с упрощённой разметкой.
    Возвращает статистику.
    """
    stats = {
        'total_lines': 0,
        'processed_lines': 0,
        'original_entities': Counter(),
        'new_entities': Counter(),
        'removed_entities': 0,
        'kept_entities': 0,
    }
    
    with open(input_path, 'r', encoding='utf-8') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            stats['total_lines'] += 1
            line = line.strip()
            if not line:
                continue
            
            try:
                item = json.loads(line)
                text = item.get('text', '')
                entities = item.get('entities', [])
                
                # Фильтруем сущности
                new_entities = []
                for entity_str in entities:
                    try:
                        parts = entity_str.split('\t')
                        if len(parts) >= 3:
                            entity_id = parts[0]
                            type_and_pos = parts[1].split(maxsplit=1)
                            if len(type_and_pos) >= 2:
                                entity_type = type_and_pos[0]
                                positions = type_and_pos[1]
                                entity_text = parts[2] if len(parts) > 2 else ''
                                
                                stats['original_entities'][entity_type] += 1
                                
                                # Проверяем, нужно ли сохранить
                                if entity_type in ENTITY_MAPPING:
                                    new_type = ENTITY_MAPPING[entity_type]
                                    new_entity_str = f"{entity_id}\t{new_type} {positions}\t{entity_text}"
                                    new_entities.append(new_entity_str)
                                    stats['new_entities'][new_type] += 1
                                    stats['kept_entities'] += 1
                                else:
                                    stats['removed_entities'] += 1
                    except (ValueError, IndexError):
                        continue
                
                # Сохраняем упрощённую версию
                new_item = {
                    'id': item.get('id'),
                    'text': text,
                    'entities': new_entities,
                    # Удаляем relations и links - они больше не нужны
                }
                
                f_out.write(json.dumps(new_item, ensure_ascii=False) + '\n')
                stats['processed_lines'] += 1
                
            except json.JSONDecodeError:
                continue
    
    return stats


def main():
    print("=" * 60)
    print("ПЕРЕРАЗМЕТКА NEREL: 58 классов → 5 классов")
    print("=" * 60)
    print()
    print("Целевые классы:")
    print("  • O - не сущность")
    print("  • B-PERSON / I-PERSON - имена людей")
    print("  • B-ORG / I-ORG - организации")
    print()
    
    # Пути к файлам
    input_dir = "./nerel_data"
    output_dir = "./nerel_simplified"
    
    os.makedirs(output_dir, exist_ok=True)
    
    files = ['train.jsonl', 'dev.jsonl', 'test.jsonl']
    
    total_stats = {
        'original_entities': Counter(),
        'new_entities': Counter(),
        'removed': 0,
        'kept': 0,
    }
    
    for filename in files:
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        if not os.path.exists(input_path):
            print(f"⚠ Файл не найден: {input_path}")
            continue
        
        print(f"Обработка {filename}...")
        stats = process_file(input_path, output_path)
        
        print(f"  ✓ Строк: {stats['processed_lines']}/{stats['total_lines']}")
        print(f"  ✓ Сохранено сущностей: {stats['kept_entities']}")
        print(f"  ✓ Удалено сущностей: {stats['removed_entities']}")
        
        total_stats['original_entities'] += stats['original_entities']
        total_stats['new_entities'] += stats['new_entities']
        total_stats['removed'] += stats['removed_entities']
        total_stats['kept'] += stats['kept_entities']
        print()
    
    # Итоговая статистика
    print("=" * 60)
    print("ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 60)
    
    print("\nОригинальные классы (топ-20):")
    for entity_type, count in total_stats['original_entities'].most_common(20):
        status = "✓" if entity_type in ENTITY_MAPPING else "✗"
        print(f"  {status} {entity_type}: {count:,}")
    
    print(f"\nВсего оригинальных классов: {len(total_stats['original_entities'])}")
    
    print("\nНовые классы:")
    for entity_type, count in total_stats['new_entities'].most_common():
        print(f"  • {entity_type}: {count:,}")
    
    print(f"\nИтого:")
    print(f"  Сохранено: {total_stats['kept']:,} сущностей")
    print(f"  Удалено: {total_stats['removed']:,} сущностей")
    print(f"  Процент сохранённых: {100 * total_stats['kept'] / (total_stats['kept'] + total_stats['removed']):.1f}%")
    
    print(f"\nРезультат сохранён в: {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
