"""
Natural Language Processing: From Basics to Advanced

Main entry point for running all NLP examples.
"""

import sys
import os


def print_menu():
    """Display the main menu."""
    print("\n")
    print("=" * 80)
    print(" " * 15 + "NATURAL LANGUAGE PROCESSING: LEARNING PATH")
    print("=" * 80)

    print("""
Select a module to run:

1. Basics - Text fundamentals and tokenization
2. Preprocessing - Cleaning and normalization
3. Traditional Methods - BoW, TF-IDF, N-grams, sentiment analysis
4. Word Embeddings - Word2Vec, GloVe, FastText
5. Neural Methods - RNNs, LSTMs, GRUs, Seq2Seq
6. Transformers - BERT, GPT, attention mechanism
7. Advanced Topics - NER, QA, summarization, best practices

0. Run all modules sequentially
q. Quit

Note: Running all modules may take several minutes and requires internet
      connection for downloading models on first run.
    """)


def run_module(module_number):
    """Run a specific module."""
    modules = {
        1: ("01_basics", "Basics"),
        2: ("02_preprocessing", "Preprocessing"),
        3: ("03_traditional_methods", "Traditional Methods"),
        4: ("04_word_embeddings", "Word Embeddings"),
        5: ("05_neural_methods", "Neural Methods"),
        6: ("06_transformers", "Transformers"),
        7: ("07_advanced_topics", "Advanced Topics"),
    }

    if module_number not in modules:
        print("Invalid module number!")
        return

    folder, name = modules[module_number]

    print(f"\n{'=' * 80}")
    print(f"Running Module {module_number}: {name}")
    print(f"{'=' * 80}\n")

    try:
        # Import and run the module's examples
        sys.path.insert(0, folder)
        examples_module = __import__('examples')
        examples_module.main()
    except Exception as e:
        print(f"\nError running module: {e}")
        import traceback
        traceback.print_exc()
    finally:
        sys.path.pop(0)

    print(f"\n{'=' * 80}")
    print(f"Module {module_number}: {name} - COMPLETED")
    print(f"{'=' * 80}")


def run_all_modules():
    """Run all modules sequentially."""
    print("\n" + "=" * 80)
    print(" " * 25 + "RUNNING ALL MODULES")
    print("=" * 80)
    print("\nThis will take several minutes...")
    print("Press Ctrl+C to stop at any time.\n")

    input("Press Enter to continue...")

    for i in range(1, 8):
        run_module(i)
        print("\n\n")

    print("\n" + "=" * 80)
    print(" " * 20 + "ALL MODULES COMPLETED!")
    print("=" * 80)
    print("\nCongratulations! You've completed the entire NLP learning path.")
    print("Check NLP_CHALLENGES.md for common NLP challenges and solutions.")


def main():
    """Main entry point."""
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                                                                            ║
║              NATURAL LANGUAGE PROCESSING: FROM BASICS TO ADVANCED          ║
║                                                                            ║
║                    A Comprehensive Learning Repository                     ║
║                                                                            ║
╚════════════════════════════════════════════════════════════════════════════╝
    """)

    while True:
        print_menu()

        choice = input("\nEnter your choice: ").strip().lower()

        if choice == 'q':
            print("\nThank you for learning NLP! Keep practicing and exploring!")
            break
        elif choice == '0':
            run_all_modules()
        elif choice.isdigit():
            module_num = int(choice)
            if 1 <= module_num <= 7:
                run_module(module_num)
            else:
                print("Invalid choice! Please enter a number between 0-7 or 'q'.")
        else:
            print("Invalid choice! Please enter a number between 0-7 or 'q'.")

        input("\nPress Enter to continue...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye!")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        import traceback
        traceback.print_exc()
