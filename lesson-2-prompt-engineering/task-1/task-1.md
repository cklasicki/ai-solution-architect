Zadanie 1: Prompty jako wersjonowana konfiguracja (ok. 1 h)

Wynieś prompty z kodu do plików, np. prompts/regulamin/v1.md … v5.md.

Funkcja load_prompt(name: str, version: int) -> str
Skrypt run.py --prompt regulamin --version 3 uruchamia zestaw pytań i zapisuje każdy wynik jako linię JSONL w results/
Każdy rekord zawiera: wersję promptu, model, pytanie, odpowiedź, tokeny wejściowe i wyjściowe, czas odpowiedzi w ms oraz timestamp
