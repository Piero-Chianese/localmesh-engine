@echo off
title PiChi Studio — LocalMesh 3D Workbench
cd /d "%~dp0"
if not defined LOCALMESH_ROOT (
    if exist "F:\LocalMesh\models" set "LOCALMESH_ROOT=F:\LocalMesh"
)
echo Avvio PiChi Studio...
"%~dp0.venv\Scripts\python.exe" -m localmesh_engine.gui %*
if errorlevel 1 pause
