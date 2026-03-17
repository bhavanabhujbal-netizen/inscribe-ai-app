const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electronAPI', {
  openExternal: (url) => ipcRenderer.send('open-external', url),
  getVersion:   ()    => ipcRenderer.invoke('get-version'),
  platform:     process.platform,
});
