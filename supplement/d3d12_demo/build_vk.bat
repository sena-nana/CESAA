@echo off
setlocal
rem Run in an x64 Native Tools prompt. Arguments: capture, Vulkan include, standalone dxc.exe.
set "OUT=%~1\spv"
python -B "%~dp0compile_vk.py" "%~1" "%~3" || exit /b 1
rem Use only exported Vulkan loader entry points, without requiring an SDK import library.
echo LIBRARY vulkan-1.dll>"%OUT%\vulkan.def"
echo EXPORTS>>"%OUT%\vulkan.def"
for /f "tokens=4" %%s in ('dumpbin /exports "%SystemRoot%\System32\vulkan-1.dll" ^| findstr " vk"') do echo %%s>>"%OUT%\vulkan.def"
lib /nologo /machine:x64 /def:"%OUT%\vulkan.def" /out:"%OUT%\vulkan.lib" || exit /b 1
cl /nologo /EHsc /std:c++17 /O2 /W3 /I"%~2" "%~dp0vk_study.cpp" /Fo"%OUT%\vk.obj" /Fe"%OUT%\vk.exe" "%OUT%\vulkan.lib" || exit /b 1
"%OUT%\vk.exe" "%~1"
exit /b %errorlevel%
