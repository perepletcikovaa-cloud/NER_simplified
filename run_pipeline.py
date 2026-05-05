#!/usr/bin/env python3
"""
ПОЛНЫЙ ПАЙПЛАЙН ОБУЧЕНИЯ NER МОДЕЛИ

Запуск:
    python run_pipeline.py

Этапы:
1. Переразметка NEREL (58 классов → 5)
2. Обучение BiLSTM-CRF на NEREL
3. Fine-tuning на технической документации
4. Экспорт в ONNX
5. Тестирование качества

Требования:
    pip install torch onnx onnxruntime scikit-learn tqdm
"""

import subprocess
import sys
import os


def run_step(step_num: int, total_steps: int, name: str, script: str, args: list = None):
    """Запуск одного шага пайплайна"""
    print()
    print("=" * 70)
    print(f"ШАГ {step_num}/{total_steps}: {name}")
    print("=" * 70)
    
    cmd = [sys.executable, script]
    if args:
        cmd.extend(args)
    
    result = subprocess.run(cmd)
    
    if result.returncode != 0:
        print(f"\n❌ ОШИБКА на шаге {step_num}")
        sys.exit(1)
    
    print(f"\n✓ Шаг {step_num} завершён успешно")


def main():
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " ПОЛНЫЙ ПАЙПЛАЙН ОБУЧЕНИЯ NER МОДЕЛИ ".center(68) + "║")
    print("║" + " NEREL + Fine-tuning на техдокументации ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    # Проверка скриптов
    scripts = [
        ("01_simplify_nerel.py", "Переразметка NEREL"),
        ("train_simplified.py", "Обучение модели"),
        ("05_finetune.py", "Fine-tuning"),
        ("03_export_onnx.py", "Экспорт ONNX"),
        ("04_test_quality.py", "Тестирование"),
    ]
    
    missing = [s[0] for s in scripts if not os.path.exists(s[0])]
    if missing:
        print(f"\n❌ Не найдены скрипты: {missing}")
        print("Убедитесь, что все скрипты находятся в текущей директории.")
        sys.exit(1)
    
    # Проверка данных NEREL
    data_dir = "./nerel_data"
    if not os.path.exists(data_dir):
        print(f"\n❌ Не найдена директория с данными: {data_dir}")
        print("Создайте директорию и поместите туда файлы train.jsonl, dev.jsonl, test.jsonl")
        sys.exit(1)
    
    required_files = ["train.jsonl", "dev.jsonl", "test.jsonl"]
    missing_data = [f for f in required_files if not os.path.exists(os.path.join(data_dir, f))]
    if missing_data:
        print(f"\n❌ Не найдены файлы данных NEREL: {missing_data}")
        sys.exit(1)
    
    # Проверка датасета для fine-tuning
    finetune_dataset = "./nerel_data/tech_docs_ner_dataset.jsonl"
    if not os.path.exists(finetune_dataset):
        print(f"\n❌ Не найден датасет для fine-tuning: {finetune_dataset}")
        sys.exit(1)
    
    print("\n✓ Все файлы найдены")
    
    print("\nПайплайн:")
    print("  1. Переразметка NEREL → ./nerel_simplified/")
    print("  2. Обучение BiLSTM-CRF → best_model_simplified.pt")
    print("  3. Fine-tuning на техдоках → best_model_finetuned.pt")
    print("  4. Экспорт в ONNX → ./onnx_export/")
    print("  5. Тестирование качества")
    
    input("\nНажмите Enter для начала...")
    
    total_steps = 5
    
    # ШАГ 1: Переразметка NEREL
    run_step(1, total_steps, "ПЕРЕРАЗМЕТКА NEREL (58 → 5 классов)", "01_simplify_nerel.py")
    
    # ШАГ 2: Обучение на NEREL
    run_step(2, total_steps, "ОБУЧЕНИЕ НА NEREL", "train_simplified.py")
    
    # ШАГ 3: Fine-tuning на техдокументации
    run_step(3, total_steps, "FINE-TUNING НА ТЕХДОКУМЕНТАЦИИ", "05_finetune.py", [
        "--base-model", "best_model_simplified.pt",
        "--dataset", finetune_dataset,
        "--epochs", "15",
        "--lr", "0.0003"
    ])
    
    # ШАГ 4: Экспорт в ONNX (используем fine-tuned модель!)
    run_step(4, total_steps, "ЭКСПОРТ В ONNX", "03_export_onnx.py", [
        "--model", "best_model_finetuned.pt",
        "--output", "./onnx_export"
    ])
    
    # ШАГ 5: Тестирование качества
    run_step(5, total_steps, "ТЕСТИРОВАНИЕ КАЧЕСТВА", "04_test_quality.py", [
        "--model", "best_model_finetuned.pt"
    ])
    
    # Итог
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " ПАЙПЛАЙН ЗАВЕРШЁН УСПЕШНО! ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    print("\nСозданные файлы:")
    print("  • ./nerel_simplified/          — упрощённые данные NEREL (5 классов)")
    print("  • best_model_simplified.pt     — модель после обучения на NEREL")
    print("  • best_model_finetuned.pt      — модель после fine-tuning ★")
    print("  • ./onnx_export/ner_bilstm.onnx    — ONNX модель для C#")
    print("  • ./onnx_export/vocabulary.json    — словари")
    print("  • ./onnx_export/crf_transitions.json — CRF матрица")
    
    print("\n" + "─" * 70)
    print("Для использования в C# скопируйте файлы из ./onnx_export/ в проект:")
    print("  DocumentProcessing.NER.Onnx/Models/")
    print("─" * 70)


if __name__ == "__main__":
    main()
