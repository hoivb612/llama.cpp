@echo off
setlocal
rem Boot Razor.xvd with the Razor 6.18 VBI (full systemd). Login: root / razor. Exit: Ctrl+] or poweroff -ff.
set "D=%~dp0"
for %%F in ("%D%xvhv.exe" "%D%vbi\gamecore-6.18-xvd.vbi" "%D%xvd\Razor.xvd" "%D%xvd\root-password-razor.ovl") do (
  if not exist %%F ( echo Missing %%F & exit /b 1 )
)
"%D%xvhv.exe" --vbi "%D%vbi\gamecore-6.18-xvd.vbi" --disk "%D%xvd\Razor.xvd" --xvd-overlay "%D%xvd\root-password-razor.ovl" --cpus 6 --mem 2048 --strict-xci %*
