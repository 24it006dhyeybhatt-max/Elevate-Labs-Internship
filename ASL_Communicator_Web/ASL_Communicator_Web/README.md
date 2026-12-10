# ASL Communicator — Local Web Version

A local browser-based interface for the trained ASL alphabet and J/Z movement-recognition models.

## 1. Project files

Keep this structure:

```text
ASL_Communicator_Web/
├── app.py
├── requirements.txt
├── run.bat
├── models/
│   ├── hand_landmarker.task
│   ├── sign_language_model_augmented.pkl
│   └── jz_movement_model.pkl
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── app.js
```

Copy the three model files from your existing `Sign_Language_Recognition/models/` folder into this web project's `models/` folder.

## 2. Install packages

Open a terminal in this folder. Activate your existing virtual environment if you want to reuse it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If this web folder is separate from the original project, either copy the original `.venv` is not recommended, or create a new one:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Run locally

```powershell
python app.py
```

Open this address in Chrome:

http://127.0.0.1:5000

Use **Start camera** and allow camera permission. The browser camera works on localhost.

## 4. Controls

- Start camera / Stop camera: turn camera on or off.
- Start sentence: enable sentence composition.
- Enter: accept the current predicted alphabet letter.
- Space: add a word space.
- Backspace: delete the last character.
- C: clear sentence.
- S: speak sentence using browser speech synthesis.
- Q: stop the camera.

Click inside the sentence text box to edit the sentence manually.

## Notes

- The model files are not included in this ZIP because they are specific to your trained project. Copy them from your existing `models` folder.
- This web version uses your trained static model, movement model, and MediaPipe task file.
- Browser speech synthesis is used instead of the desktop `pyttsx3` engine.
- This is a local development server, not a public internet deployment.
- The browser UI sends camera frames to the Python server on your own computer.
