@echo off
setlocal
rem Build xvhv.exe and makevbi-razor.exe from src\ (needs the Visual Studio C++ x64 tools).
set "ROOT=%~dp0"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VCVARS="
if exist "%VSWHERE%" (
    for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if not defined VCVARS (
    echo Could not find the Visual Studio C++ x64 build tools ^(vcvars64.bat^).
    exit /b 1
)
call "%VCVARS%" >nul || exit /b 1
cl /nologo /std:c++20 /O2 /W4 /WX /EHsc /D_CRT_SECURE_NO_WARNINGS "%ROOT%src\xvhv.cpp" /Fe:"%ROOT%xvhv.exe" /Fo:"%TEMP%\xvhv.obj" /link WinHvPlatform.lib || exit /b 1
cl /nologo /std:c++20 /O2 /W4 /WX /EHsc "%ROOT%src\makevbi-razor.cpp" /Fe:"%ROOT%makevbi-razor.exe" /Fo:"%TEMP%\makevbi-razor.obj" || exit /b 1
echo Built xvhv.exe and makevbi-razor.exe
