# Totek AI

Eksperyment edukacyjny z TensorFlow/Keras analizujący historyczne wyniki
losowań. Sieć otrzymuje zakodowane sekwencje poprzednich wyników, a następnie
jest trenowana i oceniana na zapisanych wcześniej tablicach NumPy.

Model **nie przewiduje wiarygodnie losowań** i nie powinien być używany do
podejmowania decyzji finansowych.

## Dane i działanie

- `data.txt` zawiera historyczne wyniki w sześciu kolumnach.
- `main.py` wczytuje cztery tablice: `train_data.npy`, `train_labels.npy`,
  `test_data.npy` i `test_labels.npy`. Następnie trenuje sieć przez 20 epok,
  ocenia ją i wykonuje przykładową predykcję.
- Kod tworzenia tablic znajduje się w zakomentowanym bloku `main.py`; nie
  jest wykonywany automatycznie.
- Tablice są ignorowane przez Git. Sam `train_data.npy` przekracza limit
  pojedynczego pliku GitHuba, dlatego po sklonowaniu trzeba dostarczyć dane
  osobno albo dostosować i uruchomić blok ich tworzenia.
- Model ma bardzo duże warstwy; trening może wymagać znacznych zasobów RAM
  lub pamięci GPU oraz dużo czasu.

## Uruchomienie

Potrzebne są Python 3, odpowiednie tablice danych i biblioteki `pandas`,
`numpy` oraz `tensorflow`. Z katalogu projektu w PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pandas numpy tensorflow
python main.py
```

Projekt nie ma przypiętych wersji zależności; zgodność z konkretnymi wersjami
Pythona i TensorFlow należy sprawdzić w swoim środowisku.

## Pliki

| Plik | Rola |
| --- | --- |
| `main.py` | Przygotowanie modelu, trening, ocena i predykcja. |
| `data.txt` | Dane historyczne w formacie CSV. |
| `totek.xlsx` | Dołączony arkusz danych. |
| `*.npy` | Lokalne tablice treningowe i testowe, pomijane przez Git. |
