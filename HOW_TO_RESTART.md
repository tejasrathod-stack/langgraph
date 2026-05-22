# 🚀 How to Restart the Langraph Project (LangGraph Learning Hub)

Use this guide every time you restart your system and want to bring the LangGraph Learning Hub back online.

---

## 📍 Project Location

```
/home/lenovo/Videos/SmartFactory/Langraph_project/
```

| Item | Path |
|------|------|
| **Backend (FastAPI)** | `web-ui/backend/main.py` |
| **Frontend (React/Vite)** | `web-ui/frontend/` |
| **Python venv** | `venv/` |
| **Environment file** | `.env` |
| **Final Project script** | `final_project/ai_research_assistant.py` |

---

## 🔌 Port Reference

| Service | Port | Notes |
|---------|------|-------|
| **FastAPI Backend** | **8003** | Changed from 8001 (busy with another app) |
| **React Frontend (Vite)** | **5175** | Auto-increments if busy |
| Port 8001 | ⚠️ RESERVED | Used by another running app — do NOT use |
| Port 5173 | ⚠️ RESERVED | Used by another running app — do NOT use |
| Port 3000 | ⚠️ RESERVED | Used by Langfuse/Node — do NOT use |

---

## ▶️ Steps to Restart

You need **two separate terminals** — one for the backend, one for the frontend.

---

### 🖥️ Terminal 1 — Start the Backend (FastAPI)

```bash
cd /home/lenovo/Videos/SmartFactory/Langraph_project/web-ui/backend && \
/home/lenovo/Videos/SmartFactory/Langraph_project/venv/bin/python main.py
```

Wait for this output:
```
INFO:     Uvicorn running on http://0.0.0.0:8003 (Press CTRL+C to quit)
INFO:     Application startup complete.
```

---

### 🖥️ Terminal 2 — Start the Frontend (React)

```bash
cd /home/lenovo/Videos/SmartFactory/Langraph_project/web-ui/frontend && \
npm run dev
```

Wait for this output:
```
  VITE v5.x.x  ready in xxx ms
  ➜  Local:   http://localhost:5175/
```

---

### 🌐 Step 3 — Open in Browser

```
http://localhost:5175
```

- **Frontend UI** → http://localhost:5175
- **Backend API Docs** → http://localhost:8003/docs
- **Backend Health Check** → http://localhost:8003/health

---

## 🔑 Required API Keys (.env file)

```
/home/lenovo/Videos/SmartFactory/Langraph_project/.env
```

Contents:
```env
GROQ_API_KEY=<your Groq API key>
SMARTLLMOPS_HTTP_ENDPOINT=http://localhost:8000/ingest
```

---

## ⚡ Quick Commands (Bookmark These)

**Backend:**
```bash
cd /home/lenovo/Videos/SmartFactory/Langraph_project/web-ui/backend && /home/lenovo/Videos/SmartFactory/Langraph_project/venv/bin/python main.py
```

**Frontend:**
```bash
cd /home/lenovo/Videos/SmartFactory/Langraph_project/web-ui/frontend && npm run dev
```

---

## 🛑 How to Stop

In each terminal, press `Ctrl + C`.

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| `Address already in use` on 8003 | Another app took 8003. Edit `web-ui/backend/main.py` last line: change `port=8003` to `port=8004` |
| Frontend can't reach backend | Make sure backend terminal is running first, then restart frontend |
| `ModuleNotFoundError` | Use the full venv path: `/home/lenovo/Videos/SmartFactory/Langraph_project/venv/bin/python` |
| `GROQ_API_KEY not set` | Check `.env` at project root — key may be missing or expired |
| Blank white page on frontend | Check browser console (F12) for errors; make sure backend is running |
| Port 8001/5173 conflict | Those are reserved for another app — this project uses 8003 and 5175 |

---

*Last updated: 2026-05-21*
