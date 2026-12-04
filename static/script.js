const token = () => localStorage.getItem('token');

function authHeaders() {
  return {
    'Content-Type': 'application/json',
    'Authorization': `Bearer ${token()}`,
  };
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: { ...authHeaders(), ...(opts.headers || {}) },
  });
  if (res.status === 401) {
    localStorage.removeItem('token');
    location.href = '/';
    return;
  }
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

// ---------- Auth ----------
function showTab(tab, e) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  e.target.classList.add('active');
  document.getElementById('login-form').style.display = tab === 'login' ? 'flex' : 'none';
  document.getElementById('register-form').style.display = tab === 'register' ? 'flex' : 'none';
}

async function handleLogin(e) {
  e.preventDefault();
  const email = document.getElementById('login-email').value;
  const password = document.getElementById('login-password').value;
  try {
    const data = await api('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
    localStorage.setItem('token', data.access_token);
    location.href = '/chat';
  } catch (err) {
    document.getElementById('auth-error').textContent = 'Login failed: ' + err.message;
  }
}

async function handleRegister(e) {
  e.preventDefault();
  const email = document.getElementById('reg-email').value;
  const password = document.getElementById('reg-password').value;
  const department_id = parseInt(document.getElementById('reg-department').value);
  try {
    const data = await api('/auth/register', {
      method: 'POST',
      body: JSON.stringify({ email, password, department_id }),
    });
    localStorage.setItem('token', data.access_token);
    location.href = '/chat';
  } catch (err) {
    document.getElementById('auth-error').textContent = 'Register failed: ' + err.message;
  }
}

function logout() {
  localStorage.removeItem('token');
  location.href = '/';
}

async function initLogin() {
  const res = await fetch('/departments');
  const { departments } = await res.json();
  const sel = document.getElementById('reg-department');
  if (sel) sel.innerHTML = departments.map(d => `<option value="${d.id}">${d.name}</option>`).join('');
}

// ---------- Chat ----------
let sessionId = null;

async function initChat() {
  if (!token()) return location.href = '/';
  try {
    const me = await api('/auth/me');
    document.getElementById('user-email').textContent = me.email;
    document.getElementById('user-dept').textContent =
      me.department_name || (me.role === 'admin' ? 'Admin' : '');
    if (me.role === 'admin') document.getElementById('admin-link').style.display = 'inline';
  } catch { return; }
}

async function sendMessage() {
  const input = document.getElementById('question');
  const q = input.value.trim();
  if (!q) return;
  input.value = '';
  addMessage(q, 'user');
  const loading = addMessage('…', 'assistant');
  try {
    const data = await api('/chat', {
      method: 'POST',
      body: JSON.stringify({ question: q, session_id: sessionId }),
    });
    sessionId = data.session_id;
    loading.textContent = data.answer;
    if (data.sources?.length) {
      loading.textContent += '\n\n📎 ' + data.sources
        .map(s => `${s.source} (${(s.similarity * 100).toFixed(0)}%)`)
        .join(', ');
    }
  } catch (err) {
    loading.textContent = 'Error: ' + err.message;
  }
}

function addMessage(text, role) {
  const div = document.createElement('div');
  div.className = `message ${role}`;
  div.textContent = text;
  const container = document.getElementById('messages');
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
  return div;
}

// ---------- Admin ----------
async function initAdmin() {
  if (!token()) return location.href = '/';
  try {
    const me = await api('/auth/me');
    if (me.role !== 'admin') return location.href = '/chat';
  } catch { return; }
  await Promise.all([loadStats(), loadDepartments(), loadDocuments(), loadUsers()]);
}

async function loadStats() {
  const s = await api('/admin/stats');
  document.getElementById('stats').innerHTML =
    `<div class="row"><span>Documents</span><strong>${s.document_count}</strong></div>
     <div class="row"><span>Embeddings</span><strong>${s.embedding_count}</strong></div>`;
}

async function loadDepartments() {
  const { departments } = await api('/admin/departments');
  document.getElementById('departments').innerHTML = departments.map(d =>
    `<div class="row"><span>${d.name} — <em style="color:#888">${d.description || ''}</em></span></div>`
  ).join('');
  const sel = document.getElementById('upload-department');
  sel.innerHTML = departments.map(d => `<option value="${d.id}">${d.name}</option>`).join('');
}

async function createDepartment() {
  const name = document.getElementById('new-dept-name').value.trim();
  const description = document.getElementById('new-dept-desc').value.trim();
  if (!name) return;
  await api('/admin/departments', { method: 'POST', body: JSON.stringify({ name, description }) });
  document.getElementById('new-dept-name').value = '';
  document.getElementById('new-dept-desc').value = '';
  await loadDepartments();
}

async function loadDocuments() {
  const { documents } = await api('/documents');
  document.getElementById('documents').innerHTML = documents.map(d =>
    `<div class="row"><span>${d.source} <em style="color:#888">(${d.department || '—'})</em><br>
     <small style="color:#666">${d.content}…</small></span>
     <button onclick="deleteDoc(${d.id})">Delete</button></div>`
  ).join('') || '<p style="color:#888">No documents yet.</p>';
}

async function deleteDoc(id) {
  if (!confirm('Delete this document?')) return;
  await api(`/documents/${id}`, { method: 'DELETE' });
  await loadDocuments();
  await loadStats();
}

async function uploadDoc() {
  const content = document.getElementById('doc-content').value;
  const source = document.getElementById('doc-source').value || 'manual';
  const department_id = parseInt(document.getElementById('upload-department').value);
  
  if (!content.trim()) return alert('Enter content');
  
  const fd = new FormData();
  fd.append('content', content);
  fd.append('source', source);
  fd.append('department_id', department_id);

  try {
    const res = await fetch('/documents/upload', {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${token()}` },
      body: fd,
    });
    
    if (!res.ok) throw new Error(await res.text());
    
    const r = await res.json();
    
    // बैकग्राउंड प्रोसेसिंग का मैसेज दिखाएं
    alert("✅ Upload started!\n\nYour document is processing in the background. Please wait 30-60 seconds before asking questions about it.");
    
    document.getElementById('doc-content').value = '';
    document.getElementById('doc-source').value = '';
    
    // 30 सेकंड बाद डॉक्यूमेंट लिस्ट रिफ्रेश करें ताकि नया डॉक्यूमेंट दिखने लगे
    setTimeout(async () => {
      await loadDocuments();
      await loadStats();
    }, 30000);

  } catch (err) {
    alert('Upload failed: ' + err.message);
  }
}

async function loadUsers() {
  const { users } = await api('/admin/users');
  document.getElementById('users').innerHTML = users.map(u =>
    `<div class="row"><span>${u.email} <em style="color:#888">(${u.role}${u.department ? ' · ' + u.department : ''})</em></span>
     ${u.role !== 'admin' ? `<button onclick="deleteUser(${u.id})">Delete</button>` : ''}</div>`
  ).join('');
}

async function deleteUser(id) {
  if (!confirm('Delete this user?')) return;
  await api(`/admin/users/${id}`, { method: 'DELETE' });
  await loadUsers();
}

if (location.pathname === '/' && document.getElementById('reg-department')) {
  initLogin();
}