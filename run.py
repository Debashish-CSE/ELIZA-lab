"""Dev backend launcher:  python run.py   (the desktop app starts the backend itself)."""
import uvicorn
if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8765, reload=False)
