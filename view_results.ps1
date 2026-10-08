$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
& ".\.venv-real\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1
