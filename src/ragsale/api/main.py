"""Run with: uv run uvicorn ragsale.api.main:app --reload (or scripts/start-ragsale.sh for the team)."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from .health import router
from .search import router as search_router
from .documents import router as documents_router
from ..rag.ingest_queue import start_worker
from ..rag import trash


@asynccontextmanager
async def lifespan(app):
    start_worker()  # Indexes queued uploads in the background, resuming after a restart.
    trash.purge()  # Removed files older than 30 days are deleted for good (also whenever the trash is listed).
    yield


app = FastAPI(title="RagSale API", version="0.1.0", lifespan=lifespan)
app.include_router(router, prefix="/api")

app.include_router(documents_router, prefix="/api")

app.include_router(search_router, prefix="/api")

from .chat import router as chat_router
app.include_router(chat_router, prefix="/api")

from .scope import router as scope_router
app.include_router(scope_router, prefix="/api")

from .projects import router as projects_router
app.include_router(projects_router, prefix="/api")

from .feedback import router as feedback_router
app.include_router(feedback_router, prefix="/api")

from .admin import router as admin_router
app.include_router(admin_router, prefix="/api")

# The built website (pnpm --dir frontend build) is served from the same process and port, so
# the team opens one address (http://<this PC>:8000) and no Vite server is needed. Mounted
# last: every /api route above wins. In development, Vite serves the website instead.
from pathlib import Path
from fastapi.staticfiles import StaticFiles

WEBSITE = Path(__file__).resolve().parents[3] / 'frontend' / 'dist'


class Website(StaticFiles):
    """The page itself (index.html) is never cached, or browsers keep showing the previous
    release after an update (seen 2026-10-26). Its code files are named by their content
    ("index-C8iFVh12.js"), so a new release has new names and they may be cached."""
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if response.headers.get('content-type', '').startswith('text/html'):
            response.headers['Cache-Control'] = 'no-cache'
        return response


if WEBSITE.is_dir():
    from fastapi.responses import FileResponse

    @app.get('/admin', include_in_schema=False)
    async def admin_page():
        # The admin page is the same website (App.jsx picks the page by its address).
        return FileResponse(WEBSITE / 'index.html', headers={'Cache-Control': 'no-cache'})

    app.mount('/', Website(directory=WEBSITE, html=True), name='website')
