@echo off
setlocal

for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
cd /d "%ROOT%"

echo Starting Kortex local stack in Windows Terminal...

wt -w kortex new-tab --title "Redis" -d "%ROOT%" powershell -NoExit -ExecutionPolicy Bypass -File "%ROOT%\scripts\dev\redis.ps1" ; new-tab --title "Postgres" -d "%ROOT%" cmd /k "corepack pnpm exec pglite-server --db=.data/pglite --host=127.0.0.1 --port=55432"

echo Waiting for PGlite to start...
timeout /t 4 /nobreak >nul

echo Running Prisma migrations...
set "PRISMA_HIDE_UPDATE_MESSAGE=1"
call corepack pnpm --filter @kortex/bff db:migrate
if errorlevel 1 (
  echo Migration failed. Check the Postgres tab and try again.
  pause
  exit /b 1
)

wt -w kortex new-tab --title "ML Worker" -d "%ROOT%\apps\ml" cmd /k "uv run --env-file ../../.env python -m workers.main" ; new-tab --title "ML API :8000" -d "%ROOT%\apps\ml" cmd /k "uv run --env-file ../../.env python -m uvicorn api.main:app --port 8000" ; new-tab --title "BFF :4000" -d "%ROOT%" cmd /k "corepack pnpm --filter @kortex/bff dev" ; new-tab --title "Web :3000" -d "%ROOT%" cmd /k "corepack pnpm --filter @kortex/web dev"

timeout /t 4 /nobreak >nul
start "" "http://localhost:3000"

echo All services launched in Windows Terminal (window "kortex").
endlocal
