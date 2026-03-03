## Hand Constellation / Hologram Demo

This is a simple Python program that turns your webcam feed into a hologram-style **hand constellation**, similar to the effect in the screenshot you provided. It tracks your hand in real time and renders only the glowing hand skeleton over a dark starfield background.

### 1. Install Python

Make sure you have **Python 3.9–3.12** installed and available in your PATH.

### 2. Create and activate a virtual environment (optional but recommended)

From the `c:\holo` folder in PowerShell:

```powershell
cd C:\holo
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Run the program

```powershell
python hand_constellation.py
```

- A window named **"Hand Constellation (press ESC to exit)"** will open.
- Move your hand in front of the webcam; you should see a glowing, constellation-style skeleton of your hand on a starry background.
- Press **ESC** to close the window and stop the program.

