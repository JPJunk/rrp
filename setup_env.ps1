python -m venv venv311
.\venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Write-Host "Environment ready! Run 'python RRN_V1.py' to start." -ForegroundColor Green