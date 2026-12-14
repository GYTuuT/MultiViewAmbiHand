export async function request(path, method = 'GET', data) {
  const response = await fetch(path, {
    method,
    headers: data === undefined ? {} : { 'Content-Type': 'application/json' },
    body: data === undefined ? undefined : JSON.stringify(data),
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    const error = new Error(
      typeof problem.detail === 'string'
        ? problem.detail
        : `${response.status} ${response.statusText}`,
    );
    error.status = response.status;
    throw error;
  }
  return response.json();
}

export async function connectTab() {
  const storageKey = 'studio-web-tab';
  let sid = sessionStorage.getItem(storageKey);
  // A duplicated tab inherits sessionStorage. Only the original document owns its lock.
  function claim(id) {
    return new Promise((resolve, reject) => {
      navigator.locks
        .request(`studio-web-${id}`, { ifAvailable: true }, (lock) => {
          resolve(Boolean(lock));
          if (lock)
            return new Promise((release) => addEventListener('pagehide', release, { once: true }));
        })
        .catch(reject);
    });
  }
  if (sid && (await claim(sid))) {
    try {
      return await request(`/api/sessions/${sid}`);
    } catch (error) {
      if (error.status !== 404) throw error;
    }
  }
  ({ sid } = await request('/api/sessions', 'POST'));
  await claim(sid);
  sessionStorage.setItem(storageKey, sid);
  return request(`/api/sessions/${sid}`);
}

export function upload(path, form, progress, signal, received) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', path);
    xhr.responseType = 'json';
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) progress(Math.floor((e.loaded / e.total) * 100));
    };
    xhr.upload.onload = received;
    const cancel = () => xhr.abort();
    signal.addEventListener('abort', cancel, { once: true });
    xhr.onloadend = () => signal.removeEventListener('abort', cancel);
    xhr.onabort = () => reject(new DOMException('Upload canceled', 'AbortError'));
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve();
        return;
      }
      const detail = xhr.response?.detail;
      const error = new Error(typeof detail === 'string' ? detail : `HTTP ${xhr.status}`);
      error.detail = detail;
      reject(error);
    };
    xhr.onerror = () => reject(new Error('Upload connection failed'));
    xhr.send(form);
  });
}
