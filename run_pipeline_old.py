#!/usr/bin/env python3
"""
ПОЛНЫЙ ПАЙПЛАЙН ПЕРЕОБУЧЕНИЯ NER МОДЕЛИ

Запуск:
    python run_pipeline.py

Этапы:
1. Переразметка NEREL (58 классов → 5)
2. Обучение BiLSTM-CRF
3. Экспорт в ONNX
4. Тестирование качества

Требования:
    pip install torch onnx onnxruntime scikit-learn tqdm
"""

import subprocess
import sys
import os


def run_step(step_num: int, name: str, script: str, args: list = None):
    """Запуск одного шага пайплайна"""
    print()
    print("=" * 70)
    print(f"ШАГ {step_num}: {name}")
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
    print("║" + " ПОЛНЫЙ ПАЙПЛАЙН ПЕРЕОБУЧЕНИЯ NER МОДЕЛИ ".center(68) + "║")
    print("║" + " (NEREL 58 классов → 5 классов) ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    # Проверка файлов
    scripts = [
        "01_simplify_nerel.py",
        "train_simplified.py",
        "03_export_onnx.py",
        "04_test_quality.py"
    ]
    
    missing = [s for s in scripts if not os.path.exists(s)]
    if missing:
        print(f"\n❌ Не найдены скрипты: {missing}")
        print("Убедитесь, что все скрипты находятся в текущей директории.")
        sys.exit(1)
    
    # Проверка данных
    data_dir = "./nerel_data"
    if not os.path.exists(data_dir):
        print(f"\n❌ Не найдена директория с данными: {data_dir}")
        print("Создайте директорию и поместите туда файлы train.jsonl, dev.jsonl, test.jsonl")
        sys.exit(1)
    
    required_files = ["train.jsonl", "dev.jsonl", "test.jsonl"]
    missing_data = [f for f in required_files if not os.path.exists(os.path.join(data_dir, f))]
    if missing_data:
        print(f"\n❌ Не найдены файлы данных: {missing_data}")
        sys.exit(1)
    
    print("\n✓ Все файлы найдены")
    print("\nПайплайн:")
    print("  1. Переразметка NEREL → ./nerel_simplified/")
    print("  2. Обучение BiLSTM-CRF → best_model_simplified.pt")
    print("  3. Экспорт в ONNX → ./onnx_export/")
    print("  4. Тестирование качества")
    
    input("\nНажмите Enter для начала...")
    
    # ШАГ 1: Переразметка
    run_step(1, "ПЕРЕРАЗМЕТКА NEREL", "01_simplify_nerel.py")
    
    # ШАГ 2: Обучение
    run_step(2, "ОБУЧЕНИЕ МОДЕЛИ", "train_simplified.py")
    
    # ШАГ 3: Экспорт
    run_step(3, "ЭКСПОРТ В ONNX", "03_export_onnx.py", 
             ["--model", "best_model_simplified.pt", "--output", "./onnx_export"])
    
    # ШАГ 4: Тестирование
    run_step(4, "ТЕСТИРОВАНИЕ КАЧЕСТВА", "04_test_quality.py",
             ["--model", "best_model_simplified.pt"])
    
    # Итог
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " ПАЙПЛАЙН ЗАВЕРШЁН УСПЕШНО! ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    print("\nСозданные файлы:")
    print("  • ./nerel_simplified/ — упрощённые данные (5 классов)")
    print("  • best_model_simplified.pt — обученная PyTorch модель")
    print("  • vocabulary_simplified.json — словари")
    print("  • ./onnx_export/ner_bilstm.onnx — ONNX модель")
    print("  • ./onnx_export/vocabulary.json — словари для C#")
    print("  • ./onnx_export/crf_transitions.json — CRF матрица для C#")
    
    print("\nДля использования в C# скопируйте файлы из ./onnx_export/ в проект.")


if __name__ == "__main__":
    main()
