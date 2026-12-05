# Frelixon JamMate — Instalacja z pendrive'a i automatyczne aktualizacje

Prosta instrukcja krok po kroku: jak przekazać aplikację **Frelixon JamMate** koledze na pendrive (od razu z modelem AI `mrt2_base`), a potem jednym kliknięciem wysyłać mu poprawki przez przycisk **Update** w aplikacji.

---

## 1. Wymagania (u Ciebie i u kolegi)

- **Mac z Apple Silicon** (`M1`, `M2`, `M3` lub `M4`) oraz **macOS 14 Sonoma lub nowszy**.
- **Pendrive min. 8 GB** sformatowany jako **`exFAT`** (lub `APFS`).
  > **Ważne:** Nie używaj `FAT32`, bo ma limit 4 GB na jeden plik — instalator z pełnym modelem waży ok. 4 GB i nie skopiuje się na FAT32.
- Na Twoim Macu muszą być już pobrane wagi `mrt2_base` (w `~/Documents/Magenta/magenta-rt-v2`). Jeśli nie jesteś pewien, sprawdź komendą:
  ```bash
  uv run jammate --check-models --model-size mrt2_base
  ```

---

## 2. Jak przygotować pendrive dla kolegi (robisz to u siebie raz)

W terminalu w folderze projektu wpisz:

```bash
make installer
```

Co zrobi ta komenda?
1. Zbuduje samodzielną aplikację `dist/Frelixon JamMate.app` (ma w sobie własnego Pythona, Qt i biblioteki MLX — kolega **nie musi** niczego doinstalowywać).
2. Zbuduje jeden plik instalatora **`dist/Frelixon-JamMate-Full-Installer.pkg`** (~4 GB), który zawiera zarówno aplikację, jak i pełny model AI `mrt2_base`.

Skopiuj ten jeden plik **`Frelixon-JamMate-Full-Installer.pkg`** na pendrive.

*(Jeśli kiedyś będziesz chciał lekki instalator bez 3,6 GB wag modelu — np. tylko pod tryb Groove Synth — użyj `uv run python scripts/build_macos_installer.py --without-models`.)*

---

## 3. Jak kolega instaluje Frelixon JamMate z pendrive'a

1. Podłącza pendrive do swojego Maca.
2. Klika na plik `Frelixon-JamMate-Full-Installer.pkg` **prawym przyciskiem myszy** -> **Otwórz** (zamiast zwykłego dwukliku — to jednorazowy sposób na komunikat macOS o aplikacji spoza App Store).
   - *Na najnowszym macOS Sequoia (15+):* jeśli pojawi się blokada, wystarczy wejść w **Ustawienia systemowe -> Prywatność i ochrona**, zjechać na dół i kliknąć **Otwórz mimo to**.
3. Przechodzi instalator (*Dalej -> Zainstaluj*).

**Co stanie się automatycznie w trakcie instalacji?**
- Aplikacja trafi do **`/Applications/Frelixon JamMate.app`** (właścicielem będzie konto kolegi, więc późniejsze aktualizacje nie będą pytać o hasło administratora).
- Model AI `mrt2_base` (~3,6 GB) zostanie automatycznie skopiowany do **`~/Documents/Magenta/magenta-rt-v2/`**.
- Nagrania kolegi będą trafiać do bezpiecznego folderu **`~/Music/JamMate/Recordings/`** (dzięki czemu żadna aktualizacja ich nie skasuje).
- Przy pierwszym uruchomieniu z Launchpada/Aplikacji i kliknięciu **START JAM** macOS zapyta o dostęp do mikrofonu (wejścia audio USB) — trzeba kliknąć **Pozwól**.

---

## 4. Jak wysyłać koledze poprawki przez przycisk „Update”

Nie musisz już nosić pendrive'a ani niczego ręcznie pakować. Po zmianach w kodzie robisz tylko 3 kroki:

1. **Podbij numer wersji** (np. z `0.1.0` na `0.1.1`):
   ```bash
   make bump VERSION=0.1.1
   ```
2. **Wyślij kod i tag na GitHuba:**
   ```bash
   git add -A
   git commit -m "Poprawki po próbie (v0.1.1)"
   git tag v0.1.1
   git push origin master --tags
   ```
3. **Poczekaj 3–4 minuty**, aż GitHub Actions (`.github/workflows/release.yml`) sam przejdzie testy, zbuduje nową wersję i opublikuje ją w zakładce **Releases** na GitHubie.

### Jak działa „Update” u kolegi?
- Gdy kolega otworzy JamMate (albo kliknie **`Check Update`** w prawym górnym rogu okna), aplikacja sama sprawdzi najnowszy Release na GitHubie.
- Jeśli jest nowa wersja, przycisk zaświeci się na zielono jako **`Update (v0.1.1)`**.
- Kolega klika go:
  - **Gdy zmieniłeś tylko kod aplikacji/UI/DSP** (zwykłe poprawki): aplikacja pobiera tylko **ok. 2 MB** szybkiej łatki, podmienia sam kod w tle, odświeża podpis i **sama się restartuje** w kilka sekund.
  - **Gdy dodałeś/zmieniłeś biblioteki w `uv.lock`**: aplikacja sama wykrywa inny hash `uv.lock`, pobiera pełną paczkę (~350 MB) z paskiem postępu i robi bezpieczny restart.
- **3,6 GB wag modelu `mrt2_base` leży osobno w `~/Documents/Magenta/`**, więc przy aktualizacjach nie jest w ogóle ruszane ani pobierane na nowo.

*(Przycisk Update jest automatycznie blokowany w trakcie grania, żeby nie przerwać sesji audio — przed aktualizacją wystarczy kliknąć `STOP JAM`.)*

---

## 5. Ważna uwaga o GitHubie (Publiczne vs Prywatne repozytorium)

- **Repozytorium publiczne (`mfreliszka/jammate`):** wszystko działa od razu bez żadnych haseł i minutowe limity Apple Silicon w GitHub Actions są darmowe.
- **Jeśli repozytorium ma zostać prywatne:** bez tokena aplikacja kolegi nie dostanie się do prywatnych Releases na GitHubie. Najprościej wtedy utworzyć osobne, puste **publiczne** repozytorium tylko na wydania (np. `mfreliszka/jammate-releases`) i ustawić w aplikacji zmienną `JAMMATE_UPDATE_REPO=mfreliszka/jammate-releases` (albo podać `--repo mfreliszka/jammate-releases` przy budowaniu paczki).
