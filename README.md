# Počítačové vidění

## Přednášky

| #  | datum      | přednáška                                                       | obsah                                                               |
|----|------------|-----------------------------------------------------------------|---------------------------------------------------------------------|
| 1. | 24.9.2026  | [Úvod](slides/pvi-01-intro.pdf)                                 | podmínky, úvod, pořízení obrazu, barevné prostory                   |
| 2. | 1.10.2026  | [Lokální zájmové body a oblasti I](slides/pvi-02-keypoints.pdf) | Harris, LoG, DoG                                                    |
| 3. | 8.10.2026  | [Lokální zájmové body a oblasti II](slides/pvi-03-features.pdf) | SIFT, approx. NN, SURF, MSER, ORB a další                           |
| 4. | 15.10.2026 | [Zarovnání obrazů](slides/pvi-04-registration.pdf)              | geometrické transformace a odhad, RANSAC, Hough, detekce, panorama  |
| 5. | 29.10.2026 | [Kalibrace kamery, stereo](slides/pvi-05-stereo.pdf)            | lin. model, kalibrace, stereo, epipolární geometrie, triangulace    |
| 6. | 19.11.2026 | [Úvod do strojového učení a klasifikace](slides/pvi-07-ml.pdf)  | lin. klasifikace, gradient descent, zpětná propagace, MLP           |
| 7. | 26.11.2026 | [Konvoluční sítě](slides/pvi-08-convnets.pdf)                   | konvoluce, konv. sítě, transfer learning, regularizace, trénování   |
| 8. | 10.12.2026 | [Detekce objektů](slides/pvi-09-detection.pdf)                  | lokalizace, detekce, one/two-stage detekce, Faster R-CNN, YOLO, mAP |
| 9. | 17.12.2026 | [Segmentace](slides/pvi-11-segmentation.pdf)                    | sémantická/objektová/panoptická segmentace, U-Net, Mask R-CNN, SAM  |


## Cvičení

- Odevzdání úlohy po termínu bude penalizováno odečtením 50 % bodů.
- Další podmínky a známkování jsou v přednášce [Úvod](slides/ans-00-intro.pdf).

| #  | úloha                                                      | body    | deadline   |
|----|------------------------------------------------------------|---------|------------|
| 1. | [colors](assignments/colors.ipynb)                         | 17      | 28.10.2026 |
| 2. | [sunflowers](assignments/sunflowers.ipynb)                 | 21 (+9) | 9.11.2026  |
| 3. | [id_recognition](assignments/id_recognition.ipynb)         | 19 (+4) | 16.11.2026 |
| 4. | [digit_recognition](assignments/digit_recognition.ipynb)   | 15 (+5) | 7.12.2026  |
| 5. | [children_vs_adults](assignments/children_vs_adults.ipynb) | 15 (+8) | 4.1.2027   |
| 6. | [strawberries](assignments/strawberries.ipynb)             | 12 (+7) | 11.1.2027  |


## Nastavení

### 1. Balíčkovací manažer
- Předmět využívá [uv](https://docs.astral.sh/uv/) jako manažer balíčků.
- Lze jej nainstalovat příkazy v následující tabulce.

| Platforma                           | Příkaz                                                                                |
|-------------------------------------|---------------------------------------------------------------------------------------|
| Windows (PowerShell)                | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| Windows (winget)                    | `winget install --id=astral-sh.uv -e`                                                 |
| Ubuntu                              | `sudo snap install astral-uv`                                                         |
| macOS (brew)                        | `brew install uv`                                                                     |
| Ostatní Linuxové distribuce a macOS | `wget -qO- https://astral.sh/uv/install.sh \| sh`                                     |

### 2. Virtuální prostředí a instalace potřebných balíků
- Potřebné balíčky a knihovny jsou uvedeny v souborech `pyproject.toml` a `uv.lock`.
- Vytvořte nový adresář, vložte do něj oba výše uvedené soubory, spusťte v něm příkazový řadek a zadejte  
  ```
  uv sync
  ```
- Příkaz vytvoří virtuální prostředí v pod-adresáři `./.venv` a do něj nainstaluje všechny potřebné balíčky.
- Všechny skripty se ve vytvořeném virtuáním prostředí spustí jako  
  ```
  uv run nazev_skriptu.py
  ```

### 3. Obsah předmětu
- Úlohy jsou ve formě [Jupyter notebooks](https://jupyter.org/).
- Doporučený nástroj na práci s kódy je [Visual Studio Code](https://code.visualstudio.com/) s rozšířeními [Python](https://marketplace.visualstudio.com/items?itemName=ms-python.python) a [Jupyter](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter).
