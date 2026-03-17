# Inscribe AI — Desktop App

Train your own AI on your computer. No ML expertise needed.

---

## 🚀 For Users (download the app)

Go to the [Releases page](../../releases) and download:
- **Windows:** `Inscribe-AI-Setup-x.x.x.exe`
- **macOS:** `Inscribe-AI-x.x.x.dmg`

> Requires Python 3.9+ from [python.org](https://python.org)

---

## 🛠 For Developers (build it yourself)

### 1. Prerequisites
- Node.js 18+
- Python 3.9+
- Git

### 2. Clone and install
```bash
git clone https://github.com/YOUR_USERNAME/inscribe-ai-app
cd inscribe-ai-app
npm install
```

### 3. Run in development
```bash
npm start
```

### 4. Build installers locally
```bash
# Windows .exe (run on Windows)
npm run build:win

# macOS .dmg (run on Mac)
npm run build:mac
```

Outputs go to the `dist/` folder.

---

## 🤖 Auto-build with GitHub Actions

Every time you push a version tag, GitHub automatically builds
Windows + Mac installers and creates a Release with download links.

```bash
git tag v1.0.0
git push origin v1.0.0
```

Then go to: `https://github.com/YOUR_USERNAME/inscribe-ai-app/releases`

Your `.exe` and `.dmg` will be there with public download links.

---

## 📁 Project structure

```
inscribe-ai-app/
├── main.js              # Electron main process
├── preload.js           # Electron preload bridge
├── splash.html          # Loading screen
├── package.json         # App config + build settings
├── python/
│   ├── app.py           # Flask backend (Inscribe AI server)
│   ├── index.html       # Inscribe AI web UI
│   └── requirements.txt # Python dependencies
├── build/
│   ├── icon.ico         # Windows icon (256x256)
│   ├── icon.icns        # macOS icon
│   └── icon.png         # Linux / tray icon (512x512)
└── .github/
    └── workflows/
        └── build.yml    # Auto-build CI/CD
```

---

## 🖼 Adding your app icon

Place your icon files in `build/`:
- `icon.png` — 512×512 PNG (used for Linux + tray)
- `icon.ico` — Windows icon (use [convertico.com](https://convertico.com))
- `icon.icns` — macOS icon (use [iconverticons.com](https://iconverticons.com))
