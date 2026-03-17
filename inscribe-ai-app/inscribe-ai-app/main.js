const { app, BrowserWindow, shell, ipcMain, dialog, Tray, Menu, nativeImage } = require('electron');
const path  = require('path');
const http  = require('http');
const { spawn, execFile } = require('child_process');
const fs    = require('fs');
const os    = require('os');

// ── Config ────────────────────────────────────────────────────
const PORT        = 5050;
const SERVER_URL  = `http://localhost:${PORT}`;
const BOOT_TIMEOUT = 120; // seconds to wait for Python to start

let mainWindow   = null;
let splashWindow = null;
let pythonProc   = null;
let tray         = null;
let serverReady  = false;

// ── Find Python ───────────────────────────────────────────────
function findPython() {
  // 1. Bundled python inside app resources (future: PyInstaller)
  const resourcesPath = process.resourcesPath || path.join(__dirname, 'python');
  const bundledWin = path.join(resourcesPath, 'python', 'python.exe');
  const bundledMac = path.join(resourcesPath, 'python', 'bin', 'python3');
  if (process.platform === 'win32' && fs.existsSync(bundledWin)) return bundledWin;
  if (process.platform !== 'win32' && fs.existsSync(bundledMac)) return bundledMac;

  // 2. System Python
  const candidates = process.platform === 'win32'
    ? ['python', 'python3', 'py']
    : ['python3', 'python'];
  return candidates[0]; // let the OS resolve it; if missing we'll catch the error
}

// ── Find app.py ────────────────────────────────────────────────
function findAppPy() {
  const candidates = [
    path.join(process.resourcesPath || '', 'python', 'app.py'),
    path.join(__dirname, 'src', 'app.py'),
    path.join(__dirname, 'app.py'),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return null;
}

// ── Poll until Flask is up ────────────────────────────────────
function waitForServer(maxSecs) {
  return new Promise((resolve, reject) => {
    let elapsed = 0;
    const check = () => {
      http.get(SERVER_URL + '/api/health', res => {
        if (res.statusCode === 200) { serverReady = true; resolve(); }
        else retry();
      }).on('error', retry);
    };
    const retry = () => {
      elapsed++;
      if (elapsed >= maxSecs) return reject(new Error(`Server did not start within ${maxSecs}s`));
      setTimeout(check, 1000);
    };
    check();
  });
}

// ── Install Python deps ────────────────────────────────────────
function installDeps(python, appPy) {
  return new Promise((resolve) => {
    const requirementsPath = path.join(path.dirname(appPy), 'requirements.txt');
    const args = requirementsPath && fs.existsSync(requirementsPath)
      ? ['-m', 'pip', 'install', '-r', requirementsPath, '--quiet', '--disable-pip-version-check']
      : ['-m', 'pip', 'install',
          'flask', 'requests', 'beautifulsoup4', 'lxml',
          'youtube-transcript-api', 'yt-dlp',
          'transformers', 'peft', 'torch', 'datasets', 'accelerate', 'sentencepiece',
          '--quiet', '--disable-pip-version-check'];

    splashMsg('Installing packages… (first run only, may take a few minutes)');
    const pip = spawn(python, args, { stdio: 'pipe' });
    pip.on('close', () => resolve()); // resolve regardless — missing pkg shows later
  });
}

// ── Start Flask backend ───────────────────────────────────────
function startPython() {
  const python = findPython();
  const appPy  = findAppPy();

  if (!appPy) {
    showFatalError('Could not find app.py.\n\nMake sure you installed Inscribe AI correctly.');
    return;
  }

  splashMsg('Checking Python environment…');

  // Check Python exists
  const check = spawn(python, ['--version'], { stdio: 'pipe' });
  check.on('error', () => {
    showFatalError(
      'Python is not installed.\n\n' +
      'Please install Python 3.9+ from https://python.org\n' +
      'then restart Inscribe AI.'
    );
  });

  check.on('close', async () => {
    // First run? Install deps
    const flagFile = path.join(app.getPath('userData'), '.deps_installed');
    if (!fs.existsSync(flagFile)) {
      await installDeps(python, appPy);
      fs.writeFileSync(flagFile, '1');
    }

    splashMsg('Starting Inscribe AI…');

    // Start Flask
    const env = { ...process.env, PYTHONUNBUFFERED: '1' };
    pythonProc = spawn(python, [appPy], {
      cwd: path.dirname(appPy),
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
    });

    pythonProc.stdout.on('data', d => console.log('[py]', d.toString().trim()));
    pythonProc.stderr.on('data', d => console.error('[py err]', d.toString().trim()));
    pythonProc.on('exit', (code) => {
      if (code !== 0 && !app.isQuitting) {
        showFatalError(`Python process exited unexpectedly (code ${code}).\n\nCheck that all packages are installed:\n\npip install flask transformers peft torch datasets accelerate`);
      }
    });

    // Wait for Flask to be ready
    try {
      await waitForServer(BOOT_TIMEOUT);
      showMainWindow();
    } catch (e) {
      showFatalError('Inscribe AI failed to start within 2 minutes.\n\nMake sure Python packages are installed:\n\npip install flask transformers peft torch datasets accelerate');
    }
  });
}

// ── Splash window ─────────────────────────────────────────────
function createSplash() {
  splashWindow = new BrowserWindow({
    width: 480,
    height: 300,
    frame: false,
    transparent: false,
    resizable: false,
    center: true,
    show: false,
    webPreferences: { nodeIntegration: false, contextIsolation: true },
  });
  splashWindow.loadFile('splash.html');
  splashWindow.once('ready-to-show', () => splashWindow.show());
}

function splashMsg(msg) {
  if (splashWindow && !splashWindow.isDestroyed()) {
    splashWindow.webContents.executeJavaScript(
      `document.getElementById('status') && (document.getElementById('status').textContent = ${JSON.stringify(msg)})`
    ).catch(() => {});
  }
}

// ── Main window ───────────────────────────────────────────────
function showMainWindow() {
  mainWindow = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 900,
    minHeight: 600,
    show: false,
    title: 'Inscribe AI',
    icon: path.join(__dirname, 'build', process.platform === 'win32' ? 'icon.ico' : 'icon.png'),
    titleBarStyle: process.platform === 'darwin' ? 'hiddenInset' : 'default',
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      preload: path.join(__dirname, 'preload.js'),
    },
  });

  mainWindow.loadURL(SERVER_URL);

  mainWindow.once('ready-to-show', () => {
    if (splashWindow && !splashWindow.isDestroyed()) {
      splashWindow.close();
      splashWindow = null;
    }
    mainWindow.show();
    mainWindow.focus();
  });

  // Open external links in browser, not in the app
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (!url.startsWith(SERVER_URL)) shell.openExternal(url);
    return { action: 'deny' };
  });

  mainWindow.on('closed', () => { mainWindow = null; });

  buildMenu();
  buildTray();
}

// ── App menu ──────────────────────────────────────────────────
function buildMenu() {
  const template = [
    ...(process.platform === 'darwin' ? [{
      label: 'Inscribe AI',
      submenu: [
        { role: 'about' },
        { type: 'separator' },
        { role: 'services' },
        { type: 'separator' },
        { role: 'hide' },
        { role: 'hideOthers' },
        { type: 'separator' },
        { role: 'quit' },
      ],
    }] : []),
    {
      label: 'Edit',
      submenu: [
        { role: 'undo' }, { role: 'redo' },
        { type: 'separator' },
        { role: 'cut' }, { role: 'copy' }, { role: 'paste' },
        { role: 'selectAll' },
      ],
    },
    {
      label: 'View',
      submenu: [
        { role: 'reload' },
        { role: 'forceReload' },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
        {
          label: 'Developer Tools',
          accelerator: process.platform === 'darwin' ? 'Alt+Command+I' : 'Ctrl+Shift+I',
          click: () => mainWindow?.webContents.toggleDevTools(),
        },
      ],
    },
    {
      label: 'Window',
      submenu: [
        { role: 'minimize' },
        { role: 'zoom' },
        ...(process.platform === 'darwin' ? [{ type: 'separator' }, { role: 'front' }] : []),
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

// ── Tray icon ─────────────────────────────────────────────────
function buildTray() {
  const iconPath = path.join(__dirname, 'build',
    process.platform === 'win32' ? 'icon.ico' : 'icon.png');
  if (!fs.existsSync(iconPath)) return;

  tray = new Tray(nativeImage.createFromPath(iconPath).resize({ width: 16, height: 16 }));
  tray.setToolTip('Inscribe AI');
  tray.setContextMenu(Menu.buildFromTemplate([
    { label: 'Open Inscribe AI', click: () => mainWindow?.show() || showMainWindow() },
    { type: 'separator' },
    { label: 'Quit', click: () => { app.isQuitting = true; app.quit(); } },
  ]));
  tray.on('double-click', () => mainWindow?.show());
}

// ── Error dialog ──────────────────────────────────────────────
function showFatalError(msg) {
  if (splashWindow && !splashWindow.isDestroyed()) { splashWindow.close(); splashWindow = null; }
  dialog.showErrorBox('Inscribe AI — Error', msg);
  app.quit();
}

// ── IPC ───────────────────────────────────────────────────────
ipcMain.on('open-external', (_, url) => shell.openExternal(url));
ipcMain.handle('get-version', () => app.getVersion());

// ── App lifecycle ─────────────────────────────────────────────
app.whenReady().then(() => {
  createSplash();
  startPython();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) showMainWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

app.on('before-quit', () => {
  app.isQuitting = true;
  if (pythonProc) {
    pythonProc.kill();
    pythonProc = null;
  }
});
