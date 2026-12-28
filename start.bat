@echo off
setlocal
cd /d "%~dp0demos\gesture-mouse" || exit /b 1
title GhostDesk
echo GhostDesk : la demo s'ouvre dans quelques secondes.
echo.
echo   Dans la demo : W ou le bouton "Sur mon PC" pour piloter Windows.
echo   Deux mains ouvertes : passer de la souris aux signes, et inversement.
echo   Echap : quitter.
echo.
if not exist ".venv\Scripts\python.exe" (
  echo Lancez d'abord Preparer.ps1.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -u mouse_demo.py --camera 0 2>nul
if errorlevel 1 (
  echo Erreur : la camera est peut-etre utilisee par une autre application.
  pause
)
