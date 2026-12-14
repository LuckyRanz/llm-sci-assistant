@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "GGUF_PATH=%~1"
if "%GGUF_PATH%"=="" set "GGUF_PATH=E:\scigraph-qwen2.5-7b-grpo-q4_k_m.gguf"

echo ================================================================
echo   SciGraph v4.0 · 自训 SciGraph-Qwen2.5-7B-GRPO 本地工作台启动器
echo ================================================================

where llama-server >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    if exist "%GGUF_PATH%" (
        echo [1/2] 检测到 llama-server，正在后台拉起自训 7B GGUF 服务 (端口 8000)...
        start "SciGraph-7B-GGUF-Server" cmd /c "llama-server --model ""%GGUF_PATH%"" --alias scigraph-qwen2.5-7b-grpo --host 127.0.0.1 --port 8000 --ctx-size 8192 --jinja -ngl 99"
        timeout /t 4 >nul
        set "SCI_MODE=vllm"
        set "SCI_API_URL=http://127.0.0.1:8000/v1/chat/completions"
        set "SCI_MODEL_NAME=scigraph-qwen2.5-7b-grpo"
        set "SCI_API_KEY=EMPTY"
        goto :START_WEB
    )
)

where ollama >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    if exist "%GGUF_PATH%" (
        echo [1/2] 检测到 Ollama，正在自动导入并挂载自训 7B 模型 scigraph-7b-grpo...
        ollama list | findstr /i "scigraph-7b-grpo" >nul || ollama create scigraph-7b-grpo -f jetson\Modelfile.ollama
        set "SCI_MODE=vllm"
        set "SCI_API_URL=http://127.0.0.1:11434/v1/chat/completions"
        set "SCI_MODEL_NAME=scigraph-7b-grpo"
        set "SCI_API_KEY=EMPTY"
        goto :START_WEB
    )
)

echo [提示] 未在本机 PATH 中检测到 llama-server 或 ollama（或模型正在 Jetson Orin NX 上运行）。
echo        网页启动后点击右上角状态胶囊 -> 切到「本地」即可一键连接本机或 Jetson 局域网 IP！

:START_WEB
echo [2/2] 正在启动 SciGraph v4.0 科研工作台 http://127.0.0.1:6006/ ...
start "" "http://127.0.0.1:6006/"
python scripts\web_server.py
pause
